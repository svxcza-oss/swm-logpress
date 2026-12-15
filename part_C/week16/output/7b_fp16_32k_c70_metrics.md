# KV Cache experiment metrics (JSON-derived)

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Source: `Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt`
- Physical compression policy: `A4_plus_attention`
- Original / selected tokens: **32,727 / 9,803**
- Token compression: **70.05%** (keep: 29.95%)
- Original / selected lines: **289 / 69** (line selection: 23.88%; NOT RCA retention)
- Physical K/V bytes: **1789.8 → 536.1 MiB** (reduction: 70.05%)
- One-token decode: **True**
- Attention mode: `last_queries_approximation`
- Alert retention (proxy): **30/54 = 55.56%**
- RCA cause/evidence retention (official KPI): **NOT MEASURED (no RCA cause/evidence labels)**
- A3/A4 identical selected line IDs: **True**
- A4-only IDs: `[]`; A3-only IDs: `[]`

## Ablation selection

| Policy | Selected tokens | Selected lines | Alert retention (proxy) |
|---|---:|---:|---:|
| A1_plus_identifier | 9,817 | 68 | 31/54 (57.41%) |
| A2_plus_position | 9,812 | 69 | 30/54 (55.56%) |
| A3_plus_anchor_distance | 9,803 | 69 | 30/54 (55.56%) |
| A4_plus_attention | 9,803 | 69 | 30/54 (55.56%) |

> Alert is only a proxy; not equivalent to RCA ground-truth cause/evidence retention.
> The original run did not serialize MPS memory or performance peaks; consult REAL_KV_32K_PROGRESS.md for terminal-log checkpoints.
