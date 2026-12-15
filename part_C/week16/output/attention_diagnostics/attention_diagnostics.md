# Week14 attention diagnostics

- Lines / tokens / Alert: 289 / 32727 / 54
- A3 coefficients: `{'structure': 0.5, 'identifier': 0.5, 'position_front': 0.2, 'anchor_distance': 0.2}`; original A4 gain: 0.2
- Rank changed at original gain: 138/289 (including deterministic tie-break)
- Alert is a proxy, not RCA cause/evidence ground truth. Sweep is offline, not a physical KV/forward test.

## Historical replay checks

- 7b_fp16_32k.json A3_plus_anchor_distance: MATCH
- 7b_fp16_32k.json A4_plus_attention: MATCH
- 7b_fp16_32k_c70.json A3_plus_anchor_distance: MATCH
- 7b_fp16_32k_c70.json A4_plus_attention: MATCH
- 7b_fp16_32k_c90.json A3_plus_anchor_distance: MATCH
- 7b_fp16_32k_c90.json A4_plus_attention: MATCH

## Score distributions

| Feature | Min | Median | P90 | P99 | Max | Mean |
|---|---:|---:|---:|---:|---:|---:|
| attention_raw | 1.53528e-06 | 7.42727e-06 | 3.04467e-05 | 0.00199216 | 0.0102616 | 8.30646e-05 |
| attention_normalized | 0 | 0.000574266 | 0.00281786 | 0.194017 | 1 | 0.00794629 |
| weighted_structure | 0 | 0.3125 | 0.338087 | 0.429643 | 0.4375 | 0.203102 |
| weighted_identifier | 0 | 0 | 0.195997 | 0.205883 | 0.25 | 0.0744498 |
| weighted_position_front | 0 | 0.0414048 | 0.0839926 | 0.1 | 0.1 | 0.0411752 |
| weighted_anchor_distance | 0 | 0.0127952 | 0.0554712 | 0.177823 | 0.2 | 0.0254941 |
| weighted_attention | 0 | 0.000114853 | 0.000563572 | 0.0388034 | 0.2 | 0.00158926 |
| A3_score | 0 | 0.408014 | 0.609806 | 0.707179 | 0.820082 | 0.344221 |
| A4_score | 0.0052815 | 0.408306 | 0.609879 | 0.709504 | 0.821597 | 0.34581 |

## Same selector, different Attention gains

| Target compression | Gain | Tokens | Lines | Alert recall | Jaccard vs A3 | Added / removed lines | Added / removed Alerts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% | 0.0 | 16357 | 115 | 54/54 (100.00%) | 100.00% | 0/0 | 0/0 |
| 50% | 0.2 | 16357 | 115 | 54/54 (100.00%) | 100.00% | 0/0 | 0/0 |
| 50% | 0.5 | 16360 | 116 | 54/54 (100.00%) | 97.44% | 2/1 | 0/0 |
| 50% | 1.0 | 16360 | 116 | 54/54 (100.00%) | 97.44% | 2/1 | 0/0 |
| 50% | 2.0 | 16320 | 116 | 54/54 (100.00%) | 95.76% | 3/2 | 0/0 |
| 50% | 5.0 | 16348 | 117 | 54/54 (100.00%) | 93.33% | 5/3 | 0/0 |
| 50% | 10.0 | 16348 | 117 | 54/54 (100.00%) | 91.74% | 6/4 | 0/0 |
| 50% | attention_only | 16354 | 165 | 16/54 (29.63%) | 16.18% | 126/76 | 0/38 |
| 70% | 0.0 | 9803 | 69 | 30/54 (55.56%) | 100.00% | 0/0 | 0/0 |
| 70% | 0.2 | 9803 | 69 | 30/54 (55.56%) | 100.00% | 0/0 | 0/0 |
| 70% | 0.5 | 9817 | 69 | 30/54 (55.56%) | 97.14% | 1/1 | 0/0 |
| 70% | 1.0 | 9817 | 69 | 30/54 (55.56%) | 97.14% | 1/1 | 0/0 |
| 70% | 2.0 | 9811 | 70 | 30/54 (55.56%) | 95.77% | 2/1 | 0/0 |
| 70% | 5.0 | 9793 | 72 | 28/54 (51.85%) | 83.12% | 8/5 | 1/3 |
| 70% | 10.0 | 9790 | 72 | 29/54 (53.70%) | 78.48% | 10/7 | 2/3 |
| 70% | attention_only | 9813 | 102 | 10/54 (18.52%) | 9.62% | 87/54 | 4/24 |
| 90% | 0.0 | 3245 | 23 | 11/54 (20.37%) | 100.00% | 0/0 | 0/0 |
| 90% | 0.2 | 3245 | 23 | 11/54 (20.37%) | 100.00% | 0/0 | 0/0 |
| 90% | 0.5 | 3245 | 23 | 11/54 (20.37%) | 100.00% | 0/0 | 0/0 |
| 90% | 1.0 | 3256 | 23 | 11/54 (20.37%) | 91.67% | 1/1 | 0/0 |
| 90% | 2.0 | 3242 | 24 | 10/54 (18.52%) | 88.00% | 2/1 | 0/1 |
| 90% | 5.0 | 3251 | 26 | 9/54 (16.67%) | 68.97% | 6/3 | 0/2 |
| 90% | 10.0 | 3251 | 26 | 9/54 (16.67%) | 63.33% | 7/4 | 1/3 |
| 90% | attention_only | 3220 | 32 | 5/54 (9.26%) | 14.58% | 25/16 | 2/8 |

Do not select a final gain using this one chunk. Test fixed candidates on independent chunks/datasets.
