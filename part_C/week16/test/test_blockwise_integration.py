"""CPU-only tests; no Qwen download, no Thunderbird files required."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

WEEK15 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK15))
from blockwise_attention import (
    blockwise_observed_kv_scores, attach_attention_to_lines,
    project_qwen_query, QueryCapture, reduce_layer_scores,
)
from data_bridge import compress_dynamic_cache, cache_statistics
from ablation_core import policies, select_policy


def reference_causal_scores(q, k, query_limit=0):
    b,h,n,d = q.shape
    groups = h // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    logits = q.float() @ k.float().transpose(2, 3) * d ** -0.5
    pos = torch.arange(n)
    logits.masked_fill_(pos[None,None,None,:] > pos[None,None,:,None], -torch.inf)
    probs = torch.softmax(logits, dim=-1)
    if query_limit:
        start = max(0, n - query_limit)
        probs = probs[:,:,start:,:]
        valid = n - torch.maximum(pos, torch.tensor(start))
    else:
        valid = n - pos
    avg = probs.sum(dim=2) / valid[None,None,:]
    return avg.reshape(b,k.shape[1]//groups,groups,n).mean(2)


@pytest.mark.parametrize('block', [1, 2, 4, 16])
@pytest.mark.parametrize('limit', [0, 3])
def test_blockwise_scores_match_full_causal_math(block, limit):
    torch.manual_seed(21)
    q = torch.randn(1, 4, 13, 8)
    k = torch.randn(1, 2, 13, 8)
    actual = blockwise_observed_kv_scores(q, k, block_size=block, query_limit=limit)
    expected = reference_causal_scores(q, k, query_limit=limit)
    torch.testing.assert_close(actual, expected, atol=2e-7,rtol=2e-6)


def test_gqa_invalid_shapes_and_limits():
    q = torch.randn(1,4,5,8)
    k = torch.randn(1,2,4,8)
    with pytest.raises(ValueError):
        blockwise_observed_kv_scores(q,k)
    with pytest.raises(ValueError):
        blockwise_observed_kv_scores(q,k[:,:,:5,:],block_size=0)


def test_line_level_attention_feature_and_no_label_leak():
    p = {
        'total_tokens':6,
        'groups':{10:[0,1,2],11:[3],12:[4,5]},
        'features':{
            10:{'structure':.7,'identifier':.2,'position_front':.5,'anchor_distance':.1,'attention':0},
            11:{'structure':.2,'identifier':.6,'position_front':.1,'anchor_distance':.3,'attention':0},
            12:{'structure':.1,'identifier':.1,'position_front':.9,'anchor_distance':.4,'attention':0},
        },
        'anchors':[11],
        'has_attention':False,
    }
    attach_attention_to_lines(p,torch.tensor([.1,.1,.1,.8,.4,.4]))
    assert p['features'][10]['attention'] == pytest.approx(0)
    assert p['features'][11]['attention'] == pytest.approx(1)
    assert p['features'][12]['attention'] == pytest.approx(3 / 7)
    sels={name:select_policy(p,coeff,keep_ratio=.5) for name,coeff in
          policies(has_attention=True).items() if name.startswith('A')}
    assert 'A4_plus_attention' in sels
    assert all(s.used_tokens <= s.budget_tokens == 3 for s in sels.values())
    assert all(s.kept_token_indices == sorted(s.kept_token_indices) for s in sels.values())


class FakeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=4)
        self.head_dim = 8
        self.q_proj = torch.nn.Linear(32,32,bias=False)
        self.layer_idx = 0
        self.sliding_window = None

    def forward(self, hidden_states=None, position_embeddings=None):
        return hidden_states


def test_qwen_query_projection_and_hook_cpu_offload():
    torch.manual_seed(8)
    layer = FakeAttention()
    a = torch.randn(1,5,32)
    cos = torch.ones((1,5,8)); sin = torch.zeros((1,5,8))
    q = project_qwen_query(layer,a,(cos,sin))
    expected = layer.q_proj(a).view(1,5,4,8).transpose(1,2)
    torch.testing.assert_close(q,expected)
    capture = QueryCapture([layer])
    with torch.inference_mode(), capture:
        layer(hidden_states=a[:,:3], position_embeddings=(cos[:,:3],sin[:,:3]))
        layer(hidden_states=a[:,3:], position_embeddings=(cos[:,3:],sin[:,3:]))
    merged = capture.query(0,5)
    torch.testing.assert_close(merged.float(), q,rtol=2e-3,atol=2e-3)
    assert not capture.handles


def test_query_and_key_cache_layer_reduction():
    torch.manual_seed(11)
    q = torch.randn(1,4,7,8)
    k = torch.randn(1,2,7,8)
    cap = SimpleNamespace(modules=[object(),object()],
                          query=lambda i,n: q.cpu())
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=k),SimpleNamespace(keys=k)])
    scores = reduce_layer_scores(cap,cache,block_size=3)
    expected = blockwise_observed_kv_scores(q,k,block_size=3).mean((0,1))
    torch.testing.assert_close(scores,expected)


class FakeLayer:
    def __init__(self):
        self.keys = torch.arange(24,dtype=torch.float32).view(1,2,6,2)
        self.values = self.keys+100

class FakeCache:
    def __init__(self):
        self.layers=[FakeLayer(),FakeLayer()]


def test_physical_kv_gather_and_token_count():
    cache=FakeCache()
    before,shapes=cache_statistics(cache)
    original=cache.layers[0].keys.clone()
    b,a=compress_dynamic_cache(cache,[0,2,5],expected_length=6)
    assert (b,a)==(before,before//2)
    torch.testing.assert_close(cache.layers[0].keys,original[:,:,[0,2,5],:])
    assert all(ly.keys.shape[2]==3 for ly in cache.layers)


def test_trailing_query_cpu_ring_correct_absolute_causal_positions():
    torch.manual_seed(19)
    q=torch.randn(1,4,17,8)
    k=torch.randn(1,2,17,8)
    actual=blockwise_observed_kv_scores(q[:,:,-5:,:], k,block_size=2,query_limit=5)
    expected=reference_causal_scores(q,k,query_limit=5)
    torch.testing.assert_close(actual,expected,atol=2e-7,rtol=2e-6)
    layer=FakeAttention()
    raw=torch.randn(1,17,32)
    cos=torch.ones((1,17,8)); sin=torch.zeros_like(cos)
    cap=QueryCapture([layer],query_limit=5)
    with torch.inference_mode(), cap:
        for s,e in [(0,4),(4,10),(10,17)]:
            layer(hidden_states=raw[:,s:e,:], position_embeddings=(cos[:,s:e,:],sin[:,s:e,:]))
    assert cap.query(0,17).shape==(1,4,5,8)
