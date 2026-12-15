"""Local-only Part D retention experiment v2. Qwen2.5, all queries, shared prefill.
FP32 QK/softmax; grouped matmul without expanded K; per-step fail-fast checks.
No kvpress import, no changes to tracked code. Computes surviving token indices;
no physical compression or decode benchmark. Existing Week11 evaluator is used.
"""
from __future__ import annotations
import argparse
import csv
import math
import json
import hashlib
import sys
import time
from pathlib import Path
import torch


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def project_q(module, hidden, position):
    b, t, _ = hidden.shape
    h, d = module.config.num_attention_heads, module.head_dim
    q = module.q_proj(hidden).view(b, t, h, d).transpose(1, 2)
    cos, sin = position
    return q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)


def accumulate(q, keys, acc, start, block):
    """FP32 causal QK and softmax, grouped by KV head (no repeated K)."""
    b, h, t, d = q.shape
    _, kvh, n, kd = keys.shape
    assert b == 1 and d == kd and h % kvh == 0 and n == start + t
    g = h // kvh
    # B=1. bmm over KV heads instead of materializing H copies of K.
    k = keys[0].to(torch.float32)
    scale = 1 / math.sqrt(d)
    kp = torch.arange(n, device=q.device).view(1, 1, 1, n)
    for s in range(0, t, block):
        e = min(s + block, t)
        # Keys later than the final query of this block cannot contribute.
        end = start + e
        qb = q[0, :, s:e, :].to(torch.float32).reshape(kvh, g*(e-s), d)
        logits = torch.bmm(qb * scale, k[:, :end, :].transpose(1,2))
        logits = logits.reshape(1,h,e-s,end)
        qp = torch.arange(start+s, end, device=q.device).view(1, 1, -1, 1)
        logits.masked_fill_(kp[..., :end] > qp, -torch.inf)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        acc[:, :, :end].add_(probs.sum(dim=2))
        del qb, logits, probs


def check_mass(acc, seen):
    # Softmax gives one unit of mass per query per head. NaN/Inf also
    # propagates into these sums. Copy only small head-level totals to CPU.
    mass = torch.stack([x[:, :, :seen].sum(dim=-1) for x in acc]).cpu()
    bad = ~torch.isfinite(mass) | ((mass - seen).abs() > (0.1 + 2e-4*seen))
    if bad.any():
        layer, batch, head = bad.nonzero()[0].tolist()
        raise RuntimeError(f'Invalid attention accumulation at tokens={seen}, layer={layer}, query_head={head}, mass={mass[layer,batch,head].item()} (expected {seen}). Stopping early; no retention reported.')


def select(acc, kvh, n_kept, dtype):
    b, h, n = acc.shape
    assert b == 1 and 2 <= n_kept <= n and h % kvh == 0
    denom = torch.arange(n, 0, -1, device=acc.device, dtype=acc.dtype)
    observed = (acc / denom).reshape(b, kvh, h // kvh, n).mean(2).to(dtype)
    obs = observed.topk(n_kept, dim=-1).indices
    hh = acc.reshape(b, kvh, h // kvh, n).sum(2).squeeze(0)
    heavy = n_kept // 2
    recent = n_kept - heavy
    old = hh[:, :n-recent].topk(heavy, dim=-1).indices.sort().values
    tail = torch.arange(n-recent, n, device=acc.device).expand(kvh, -1)
    h2o = torch.cat((old, tail), dim=-1).unsqueeze(0)
    return obs.cpu(), h2o.cpu()


def self_test():
    torch.manual_seed(13)
    q = torch.randn(1, 4, 19, 8)
    k = torch.randn(1, 2, 19, 8)
    dense = (q @ k.repeat_interleave(2, dim=1).transpose(2, 3)) / math.sqrt(8)
    dense.masked_fill_(torch.ones(19, 19, dtype=torch.bool).triu(1), -torch.inf)
    reference = dense.softmax(-1).sum(2)
    acc = torch.zeros_like(reference)
    for s in range(0, 19, 5):
        e = min(s+5, 19)
        accumulate(q[:, :, s:e], k[:, :, :e], acc, s, 3)
    torch.testing.assert_close(acc, reference, atol=2e-6, rtol=2e-6)
    for budget in (9, 5, 2):
        for a, b in zip(select(acc, 2, budget, q.dtype), select(reference, 2, budget, q.dtype)):
            assert torch.equal(a, b)
    # Deliberate FP16 overflow: 8*300*300 exceeds 65504 before scaling.
    q_big = torch.full((1,4,19,8), 300., dtype=torch.float16)
    k_big = torch.full((1,2,19,8), 300., dtype=torch.float16)
    big = torch.zeros(1,4,19)
    for start in range(0,19,5):
        end=min(start+5,19)
        accumulate(q_big[:,:,start:end],k_big[:,:,:end],big,start,3)
        check_mass([big],end)
    expected = torch.tensor([sum(1/j for j in range(i+1,20)) for i in range(19)])
    torch.testing.assert_close(big,expected.view(1,1,-1).expand_as(big),rtol=1e-5,atol=1e-5)
    big[0,0,0] = float('nan')
    try:
        check_mass([big],19)
    except RuntimeError:
        pass
    else:
        raise AssertionError('fail-fast check did not detect NaN')
    print('PASS: dense vs grouped incremental scores, both selection policies, FP16 overflow stress, NaN detection (CPU synthetic).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--repo', type=Path, required=False, help='Original repo, read only (used for exact token mapper)')
    p.add_argument('--input', type=Path)
    p.add_argument('--labels', type=Path)
    p.add_argument('--output', type=Path, default=Path('output/partd_baseline_32k.json'))
    p.add_argument('--prefill-step', type=int, default=128)
    p.add_argument('--block-size', type=int, default=16)
    p.add_argument('--empty-cache-every', type=int, default=1, help='MPS allocator cache release interval in prefill steps; 0 disables')
    p.add_argument('--score-cache', type=Path, help='Save validated scores before evaluating')
    p.add_argument('--reuse-scores', type=Path, help='Evaluate existing validated score cache without model loading')
    p.add_argument('--device', choices=['mps','cuda','cpu'], default='mps')
    p.add_argument('--expected-tokens', type=int, default=32727)
    p.add_argument('--expected-lines', type=int, default=289)
    p.add_argument('--expected-alerts', type=int, default=54)
    p.add_argument('--start-line-id', type=int, default=5589)
    a = p.parse_args()
    if a.self_test:
        self_test(); return
    if not a.repo or not a.input or not a.labels:
        p.error('--repo, --input and --labels required')
    if min(a.prefill_step, a.block_size) <= 0 or a.empty_cache_every < 0:
        p.error('positive block/step required')
    root = Path(__file__).resolve().parent
    if (root / '.git').exists() or root == a.repo.resolve():
        raise RuntimeError('Run in the isolated experiment folder, not original Git repository')
    for dest in (a.output, a.score_cache):
        if dest is not None and dest.resolve().is_relative_to(a.repo.resolve()):
            raise RuntimeError('Output must be outside original repo')
    # No bytecode writes into original repo, no edits. Import token map only.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(a.repo.resolve() / 'part_C/week14'))
    from data_bridge import build_token_map
    from Part_A.week11.common.line_mapping import build_token_line_mapping
    from Part_A.week11.common.evaluator import evaluate_line_retention
    from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
    text = a.input.read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    assert len(lines) == a.expected_lines
    global_ids = list(range(a.start_line_id, a.start_line_id+len(lines)))
    with a.labels.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(lines)
    labels = {int(r['line_id']): int(r['is_alert']) for r in rows}
    assert set(labels) == set(global_ids) and set(labels.values()) <= {0,1}
    gt = {lid-a.start_line_id for lid, label in labels.items() if label}
    assert len(gt) == a.expected_alerts
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    ids, mapping = build_token_map(text, global_ids, tok)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors='pt', truncation=False)
    assert enc['input_ids'][0].tolist() == ids and len(ids) == a.expected_tokens
    _, line_to_tokens = build_token_line_mapping(lines, enc['offset_mapping'])
    # Validate original evaluator sees exactly the same token grouping as LogPress.
    expected = {i: [] for i in range(len(lines))}
    for m in mapping: expected[m['line_id']-a.start_line_id].append(m['token_idx'])
    for i, tokens in expected.items():
        assert sorted(map(int, line_to_tokens[i])) == tokens, f'token mapping mismatch at line {i}'
    print(f'Input verified: {len(ids)} tokens, {len(lines)} lines, {len(gt)} Alerts', flush=True)
    dev = a.device
    if not a.reuse_scores and dev == 'mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    dtype = torch.float32 if dev == 'cpu' else torch.float16
    n = len(ids)
    identity = {'version':2,'model':a.model,'input_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest(),
                'tokens':n,'start_line_id':a.start_line_id,'query_mode':'all_queries','qk_dtype':'float32'}
    began = time.monotonic()
    if a.reuse_scores:
        saved = torch.load(a.reuse_scores,map_location='cpu',weights_only=True)
        score_meta = saved['meta']
        if any(score_meta.get(k)!=v for k,v in identity.items()):
            raise RuntimeError('Score cache input/model/version mismatch')
        acc = saved['acc']
        h,kvh=score_meta['h'],score_meta['kvh']
        dtype = {'torch.float16':torch.float16,'torch.float32':torch.float32}[score_meta['dtype']]
        if not acc or any(tuple(x.shape)!=(1,h,n) for x in acc):
            raise RuntimeError('Score cache shape mismatch')
        check_mass(acc,n)
        print('Reusing validated scores:',a.reuse_scores,flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation='sdpa', low_cpu_mem_usage=True).to(dev).eval()
        assert model.config.model_type == 'qwen2'
        mods = [layer.self_attn for layer in model.model.layers]
        n, h, kvh = len(ids), model.config.num_attention_heads, model.config.num_key_value_heads
        cache = DynamicCache(config=model.config)
        acc = [torch.zeros(1,h,n, device=dev, dtype=torch.float32) for _ in mods]
        seen = [0 for _ in mods]
        handles = []
        for i, mod in enumerate(mods):
            if getattr(mod, 'sliding_window', None) is not None or hasattr(mod, 'q_norm'):
                raise RuntimeError('Only full causal Qwen2 attention supported')
            def hook(module, args, kwargs, output, index=i):
                hidden = kwargs.get('hidden_states')
                if hidden is None: hidden = args[0]
                q = project_q(module, hidden, kwargs['position_embeddings'])
                keys = cache.layers[index].keys
                accumulate(q, keys, acc[index], seen[index], a.block_size)
                seen[index] += q.shape[2]
            handles.append(mod.register_forward_hook(hook, with_kwargs=True))
        input_ids = torch.tensor(ids, device=dev, dtype=torch.long)[None, :]
        try:
            with torch.inference_mode():
                for s in range(0,n,a.prefill_step):
                    e = min(s+a.prefill_step,n)
                    out = model(input_ids=input_ids[:,s:e], attention_mask=torch.ones(1,e,device=dev,dtype=torch.long), cache_position=torch.arange(s,e,device=dev), past_key_values=cache, use_cache=True, output_attentions=False, logits_to_keep=1)
                    del out
                    if dev=='mps': torch.mps.synchronize()
                    if dev=='cuda': torch.cuda.synchronize()
                    if seen != [e]*len(mods):
                        raise RuntimeError(f'Hook token counts differ at {e}: {seen}')
                    check_mass(acc,e)
                    if dev=='mps' and a.empty_cache_every and (s//a.prefill_step+1)%a.empty_cache_every==0:
                        torch.mps.empty_cache()
                    if s==0 or e==n or (s//a.prefill_step+1)%8==0:
                        mem = f'; MPS allocated={torch.mps.current_allocated_memory()/2**20:.1f} MiB; driver={torch.mps.driver_allocated_memory()/2**20:.1f} MiB' if dev=='mps' else ''
                        print(f'All-query scores: {e}/{n}{mem}; elapsed {time.monotonic()-began:.1f}s', flush=True)
                assert seen == [n]*len(mods)
                assert all(l.keys.shape[2]==n for l in cache.layers)
                # Every query head contributes one probability mass per query.
                for layer_acc in acc:
                    assert torch.isfinite(layer_acc).all().item()
                    torch.testing.assert_close(layer_acc.sum(2).cpu(), torch.full((1,h),float(n)), rtol=2e-4, atol=0.1)
                acc = [x.cpu() for x in acc]
        finally:
            for handle in handles: handle.remove()
        del cache, model, mods, mod, handles, input_ids, layer_acc
        if dev=='mps':
            torch.mps.synchronize()
            torch.mps.empty_cache()
        score_meta = dict(identity, h=h, kvh=kvh, dtype=str(dtype), scoring_device=dev,
                          prefill_step=a.prefill_step, block_size=a.block_size)
        score_path = a.score_cache or a.output.with_suffix('.scores.pt')
        score_path.parent.mkdir(parents=True,exist_ok=True)
        tmp = score_path.with_suffix(score_path.suffix + '.tmp')
        torch.save({'meta':score_meta,'acc':acc},tmp)
        tmp.replace(score_path)
        print('Validated scores saved:',score_path,flush=True)
    result = {'model':a.model,'device':score_meta['scoring_device'],'tokens':n,'lines':len(lines),'alerts':len(gt),'prefill_step':score_meta['prefill_step'],'block_size':score_meta['block_size'],'qk_dtype':'float32','selection_device':'cpu','reused_scores':bool(a.reuse_scores),'query_mode':'all_queries','evaluation':'Week11 legacy top-k line projection (not actual whole-line KV retention)','physical_compression_tested':False,'results':[]}
    for compression in (0.5,0.7,0.9):
        budget = int(n*(1-compression))
        tracks = {'ObservedAttention':{},'H2O':{}}
        for i, layer_acc in enumerate(acc):
            obs,h2o = select(layer_acc,kvh,budget,dtype)
            for name,indices in [('ObservedAttention',obs),('H2O',h2o)]:
                assert tuple(indices.shape)==(1,kvh,budget)
                assert int(indices.min())>=0 and int(indices.max())<n
                assert all(torch.unique(head).numel()==budget for head in indices[0])
                tracks[name][i]=indices
        for name, layers in tracks.items():
            _, top, kept, recall = evaluate_line_retention(layers,line_to_tokens,gt,1-compression)
            top_ids = sorted(int(x) for x in top)
            retained = sorted(set(top_ids)&gt)
            assert set(retained)==set(map(int,kept)) and abs(float(recall)-len(retained)/len(gt))<1e-8
            row={'baseline':name,'compression':compression,'per_head_kept_tokens':budget,'selected_line_count':len(top_ids),'selected_global_ids':[i+a.start_line_id for i in top_ids],'retained_alerts':len(retained),'alert_recall':float(recall)}
            result['results'].append(row)
            print(f'{name} | {compression:.0%} | {budget} tokens/head | {len(top_ids)} lines | {len(retained)}/{len(gt)} = {recall:.2%}',flush=True)
        del tracks
    result['elapsed_seconds_including_scoring_and_eval']=time.monotonic()-began
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',a.output,flush=True)



if __name__=='__main__': main()
