# KV Cache experiment metrics (JSON-derived)

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Source: `Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt`
- Physical compression policy: `A4_plus_attention`
- Original / selected tokens: **32,727 / 3,245**
- Token compression: **90.08%** (keep: 9.92%)
- Original / selected lines: **289 / 23** (line selection: 7.96%; NOT RCA retention)
- Physical K/V bytes: **1789.8 → 177.5 MiB** (reduction: 90.08%)
- One-token decode: **True**
- Attention mode: `last_queries_approximation`
- Alert retention (proxy): **11/54 = 20.37%**
- RCA cause/evidence retention (official KPI): **NOT MEASURED (no RCA cause/evidence labels)**
- A3/A4 identical selected line IDs: **True**
- A4-only IDs: `[]`; A3-only IDs: `[]`

## Ablation selection

| Policy | Selected tokens | Selected lines | Alert retention (proxy) |
|---|---:|---:|---:|
| A1_plus_identifier | 3,245 | 23 | 11/54 (20.37%) |
| A2_plus_position | 3,242 | 23 | 12/54 (22.22%) |
| A3_plus_anchor_distance | 3,245 | 23 | 11/54 (20.37%) |
| A4_plus_attention | 3,245 | 23 | 11/54 (20.37%) |

> Alert is only a proxy; not equivalent to RCA ground-truth cause/evidence retention.
> The original run did not serialize MPS memory or performance peaks; consult REAL_KV_32K_PROGRESS.md for terminal-log checkpoints.
