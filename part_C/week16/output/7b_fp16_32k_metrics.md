# KV Cache experiment metrics (JSON-derived)

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Source: `Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt`
- Physical compression policy: `A4_plus_attention`
- Original / selected tokens: **32,727 / 16,357**
- Token compression: **50.02%** (keep: 49.98%)
- Original / selected lines: **289 / 115** (line selection: 39.79%; NOT RCA retention)
- Physical K/V bytes: **1789.8 → 894.5 MiB** (reduction: 50.02%)
- One-token decode: **True**
- Attention mode: `last_queries_approximation`
- Alert retention (proxy): **54/54 = 100.00%**
- RCA cause/evidence retention (official KPI): **NOT MEASURED (no RCA cause/evidence labels)**
- A3/A4 identical selected line IDs: **True**
- A4-only IDs: `[]`; A3-only IDs: `[]`

## Ablation selection

| Policy | Selected tokens | Selected lines | Alert retention (proxy) |
|---|---:|---:|---:|
| A1_plus_identifier | 16,342 | 115 | 53/54 (98.15%) |
| A2_plus_position | 16,342 | 115 | 53/54 (98.15%) |
| A3_plus_anchor_distance | 16,357 | 115 | 54/54 (100.00%) |
| A4_plus_attention | 16,357 | 115 | 54/54 (100.00%) |

> Alert is only a proxy; not equivalent to RCA ground-truth cause/evidence retention.
> The original run did not serialize MPS memory or performance peaks; consult REAL_KV_32K_PROGRESS.md for terminal-log checkpoints.
