"""Query-blockwise causal attention scoring on REAL Qwen Q and cached K.

Based on the accumulation in Part D week15_blockwise/ObservedAttention_blockwise.py.
Unlike the original hook, Q is captured during memory-efficient SDPA prefill,
offloaded to CPU, and scored later against the completed uncompressed K cache.
The output is a common per-token score averaged over Qwen layers and KV heads;
this is NOT an original per-layer/head ObservedAttention retention policy.
"""
from __future__ import annotations

from typing import Sequence
import math
import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def project_qwen_query(module, hidden_states: torch.Tensor, position_embeddings) -> torch.Tensor:
    """Reconstruct exact Qwen2 4.57.6 RoPE query projection from attention inputs."""
    if hidden_states.ndim != 3:
        raise ValueError('Qwen attention hidden_states must be [B,T,hidden]')
    config = module.config
    heads = config.num_attention_heads
    dim = module.head_dim
    b, t, _ = hidden_states.shape
    q = module.q_proj(hidden_states).view(b, t, heads, dim).transpose(1, 2)
    if hasattr(module, 'q_norm'):
        raise RuntimeError('This implementation targets Qwen2.5/Qwen2 without q_norm; review Qwen3 separately.')
    cos, sin = position_embeddings
    if cos.ndim != 3 or sin.ndim != 3 or tuple(cos.shape) != (b, t, dim):
        raise ValueError('Qwen position_embeddings shapes do not match the prefill block')
    return q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)


class QueryCapture:
    """Store one real RoPE Q per prefill step/layer, on CPU, not GPU.

    For 8K Qwen2.5-3B this uses roughly 1.1GiB of CPU/unified memory.
    Capturing all Q makes the subsequent causal average comparable to a
    full-prefill attention computation. No full [head,N,N] matrix is stored.
    """
    def __init__(self, attention_modules: Sequence, *, query_limit: int = 0):
        if query_limit < 0:
            raise ValueError('query_limit must be >= 0')
        self.modules = list(attention_modules)
        self.query_limit = query_limit
        self.chunks: list[list[torch.Tensor]] = [[] for _ in self.modules]
        self.seen = [0 for _ in self.modules]
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError('Capture hooks already registered')
        for i, module in enumerate(self.modules):
            if getattr(module, 'sliding_window', None) is not None:
                raise RuntimeError('Sliding-window Qwen attention is not supported by this full-causal scorer')

            def hook(mod, inputs, kwargs, index=i):
                hidden = kwargs.get('hidden_states')
                if hidden is None:
                    hidden = inputs[0] if inputs else None
                pos = kwargs.get('position_embeddings')
                if hidden is None or pos is None:
                    raise RuntimeError('Could not access Qwen attention hidden_states / RoPE embeddings')
                q = project_qwen_query(mod, hidden, pos)
                part = q.detach().to('cpu', dtype=torch.float16).contiguous()
                self.seen[index] += part.shape[2]
                self.chunks[index].append(part)
                if self.query_limit:
                    # Bounded CPU query ring: keep the last N positions only.
                    total = sum(t.shape[2] for t in self.chunks[index])
                    while total > self.query_limit and self.chunks[index]:
                        excess = total - self.query_limit
                        first = self.chunks[index][0]
                        if first.shape[2] <= excess:
                            total -= first.shape[2]
                            self.chunks[index].pop(0)
                        else:
                            self.chunks[index][0] = first[:, :, excess:, :].contiguous()
                            total -= excess
            self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def query(self, i: int, expected_tokens: int) -> torch.Tensor:
        if not self.chunks[i]:
            raise RuntimeError(f'Missing prefill query for layer {i}')
        q = torch.cat(self.chunks[i], dim=2)
        expected = min(self.query_limit, expected_tokens) if self.query_limit else expected_tokens
        if q.shape[0] != 1 or self.seen[i] != expected_tokens or q.shape[2] != expected:
            raise ValueError(f'Layer {i} query shape mismatch {tuple(q.shape)}, seen={self.seen[i]}')
        self.chunks[i].clear()
        return q


def blockwise_observed_kv_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    *,
    block_size: int = 128,
    query_limit: int = 0,
) -> torch.Tensor:
    """Return [1,KV_heads,N] ObservedAttention-style causal average scores.

    Full query mode (query_limit=0, queries length==K length) is the exact
    math of causal attention averaged over eligible queries, grouped by KV
    heads (up to FP rounding). A shorter Q tensor is understood to contain
    ONLY the trailing queries; this is an explicitly approximate mode.
    This recomputes attention PROBABILITIES but never the full N-by-N matrix.
    The score matrix for ONE query block has size [B,Q_heads,BLOCK,N].
    """
    if queries.ndim != 4 or keys.ndim != 4:
        raise ValueError('Q and K must be [B,H,T,D]')
    b, h, q_len, d = queries.shape
    bk, kvh, n, dk = keys.shape
    if b != bk or b != 1 or q_len > n or d != dk or h % kvh:
        raise ValueError(f'Q/K shape mismatch: {tuple(queries.shape)}, {tuple(keys.shape)}')
    if block_size < 1 or query_limit < 0:
        raise ValueError('block_size must be positive and query_limit nonnegative')
    # This scorer supports CPU-offloaded query buffers and a GPU-resident cache.
    device = keys.device
    group = h // kvh
    # q is either ALL original queries or a trailing window, never reindexed.
    q_offset = n - q_len
    start = max(q_offset, n - query_limit) if query_limit else q_offset
    k = keys.detach().to(torch.float32).repeat_interleave(group, dim=1)
    k_t = k.transpose(2, 3)
    acc = torch.zeros((b, h, n), device=device, dtype=torch.float32)
    key_idx = torch.arange(n, device=device).view(1, 1, 1, n)
    with torch.inference_mode():
        for s in range(start, n, block_size):
            e = min(s + block_size, n)
            qb = queries[:, :, s-q_offset:e-q_offset, :].to(device=device, dtype=torch.float32)
            logits = torch.matmul(qb, k_t) * (1 / math.sqrt(d))
            q_idx = torch.arange(s, e, device=device).view(1, 1, e - s, 1)
            logits.masked_fill_(key_idx > q_idx, -torch.inf)
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            acc.add_(probs.sum(dim=2))
            del logits, probs, qb
    # Number of QUERIES in the selected range that can legally see each key.
    idx = torch.arange(n, device=device)
    valid = (n - torch.maximum(idx, torch.tensor(start, device=device))).clamp(min=1)
    acc.div_(valid.view(1, 1, n))
    per_kv = acc.reshape(b, kvh, group, n).mean(dim=2)
    return per_kv


def reduce_layer_scores(capture: QueryCapture, cache, *, block_size: int,
                        query_limit: int = 0, progress=None) -> torch.Tensor:
    """Layer/KV-head mean of true attention scores; return CPU float32 [N]."""
    layers = cache.layers
    if len(layers) != len(capture.modules):
        raise ValueError('Q capture layer count and cache layer count differ')
    n = int(layers[0].keys.shape[2])
    score_sum = torch.zeros(n, dtype=torch.float32, device='cpu')
    for i, layer in enumerate(layers):
        if layer.keys is None or layer.keys.shape[2] != n:
            raise ValueError(f'KV cache mismatch at layer {i}')
        q = capture.query(i, n)
        scores = blockwise_observed_kv_scores(q, layer.keys, block_size=block_size,
                                             query_limit=query_limit)
        score_sum += scores.mean(dim=(0, 1)).to(device='cpu', dtype=torch.float32)
        del q, scores
        if progress is not None:
            progress(i + 1, len(layers))
    return score_sum / len(layers)


def attach_attention_to_lines(prepared: dict, token_scores: torch.Tensor) -> dict:
    """Mean token score per log line -> minmax normalized feature for A4.

    No alert labels enter this function. Keeps Part C's full-line budget selector.
    """
    if token_scores.ndim != 1 or len(token_scores) != prepared['total_tokens']:
        raise ValueError('Token score count does not match tokenizer input')
    if not bool(torch.isfinite(token_scores).all()):
        raise ValueError('Attention scores contain NaN/Inf')
    groups = prepared['groups']
    means = {}
    for lid, indices in groups.items():
        means[lid] = float(token_scores[indices].mean())
    lo, hi = min(means.values()), max(means.values())
    for lid, features in prepared['features'].items():
        features['attention_raw'] = means[lid]
        features['attention'] = (means[lid] - lo) / (hi - lo) if hi > lo else 0.0
    prepared['has_attention'] = True
    prepared['attention_definition'] = 'blockwise real Q/K; mean over layers+KV heads; line mean; minmax'
    return prepared
