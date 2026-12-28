import math,torch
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


