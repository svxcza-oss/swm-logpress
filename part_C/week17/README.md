# Thunderbird · 전체 Query가 LogPress의 선택을 바꿨는가?

Qwen2.5-7B-Instruct · FP16 · MPS　|　Window 314927 / Chunk 13　|　32,727토큰 · 289줄 · Alert 54개

[보존율 및 ID](results/retention.csv) · [선택 변화](results/changes.csv) · [라인 점수](results/line_scores.csv) · [실행 설정](results/run.json)

## 압축률별 Alert 보존율

| 압축률 | A3 | A4-512 | A4-Full | Full − 512 |
|---|---:|---:|---:|---:|
| 50% | 54/54 (100.00%) | 54/54 (100.00%) | 54/54 (100.00%) | +0.00%p |
| 70% | 30/54 (55.56%) | 30/54 (55.56%) | 30/54 (55.56%) | +0.00%p |
| 90% | 11/54 (20.37%) | 11/54 (20.37%) | 10/54 (18.52%) | -1.85%p |

세 압축률 중 **2개**에서 A4-512와 A4-Full의 전체 선택 ID가 일치했다. A3에서 A4-Full로 바꿨을 때 전체 289줄 중 **182줄**의 점수 순위가 이동했다.

## A4-512와 A4-Full의 라인 차이

### 압축률 50%

전체 선택 라인 115 → 115개 · Jaccard 1.0000 · Alert ID 일치

- 새로 보존한 Alert　없음
- 제외된 Alert　없음

<details><summary>전체 라인 ID 차이와 Full의 보존 Alert 보기</summary>

- 추가　없음
- 제외　없음
- Full 보존 Alert　5589, 5593, 5594, 5600, 5601, 5612, 5613, 5614, 5619, 5620, 5621, 5625, 5636, 5637, 5642, 5643, 5644, 5655, 5670, 5675, 5676, 5677, 5688, 5689, 5709, 5714, 5715, 5727, 5728, 5729, 5743, 5751, 5752, 5765, 5766, 5767, 5782, 5783, 5789, 5790, 5799, 5800, 5816, 5817, 5822, 5823, 5832, 5833, 5848, 5853, 5854, 5869, 5870, 5871

</details>

### 압축률 70%

전체 선택 라인 69 → 69개 · Jaccard 1.0000 · Alert ID 일치

- 새로 보존한 Alert　없음
- 제외된 Alert　없음

<details><summary>전체 라인 ID 차이와 Full의 보존 Alert 보기</summary>

- 추가　없음
- 제외　없음
- Full 보존 Alert　5589, 5593, 5594, 5600, 5601, 5612, 5613, 5614, 5619, 5620, 5621, 5625, 5636, 5637, 5670, 5675, 5709, 5714, 5727, 5743, 5751, 5752, 5765, 5766, 5782, 5816, 5848, 5853, 5869, 5870

</details>

### 압축률 90%

전체 선택 라인 23 → 23개 · Jaccard 0.9167 · Alert ID 변경

- 새로 보존한 Alert　없음
- 제외된 Alert　5614

<details><summary>전체 라인 ID 차이와 Full의 보존 Alert 보기</summary>

- 추가　5851
- 제외　5614
- Full 보존 Alert　5589, 5593, 5594, 5600, 5601, 5612, 5613, 5848, 5869, 5870

</details>

## 계산과 해석

1. A3는 구조와 식별자 각 0.5, 위치와 앵커 거리 각 0.2를 더한다. A4는 여기에 정규화한 Attention 점수의 0.2배를 더한다.
2. 512는 마지막 512개 Query, Full은 전체 Query에서 각 Key가 받은 확률을 집계한다. Full은 누적합을 해당 Key를 볼 수 있는 Query 수로 나눈 뒤 Head·Layer와 라인별로 평균을 내고 Min-Max 정규화한다.
3. 토큰 예산 안에서 점수가 높은 줄부터 통째로 선택한다. 선택 후 Alert 54개 중 남은 비율을 계산한다. Jaccard는 두 선택 ID 집합의 교집합 크기를 합집합 크기로 나눈 값이다.

Full은 저장된 점수로 라인을 선택한 오프라인 평가다. Full의 물리적 KV 압축이나 디코딩을 검증하지 않았다. 계산 블록 크기도 512는 32, Full은 16으로 달라 반올림 영향이 가능하다. 단일 청크에서 얻은 결과이며 실제 RCA 정확도는 측정하지 않았다.

## 재현

저장소 루트에서 기존 Week16 가상환경, 원본 Chunk13과 metadata, 위치 CSV, Week14 또는 Week16의 세 압축률별 JSON 및 모델 토크나이저가 필요하다. [A4_full.py](scripts/A4_full.py)가 Part C 선택기와 기존 참조 결과를 사용한다. [512 계산 코드](scripts/reference/blockwise_attention.py)와 [기존 실행부](scripts/reference/run_real_kv_blockwise.py)는 검토용 사본이다. Full 재계산에 필요한 Part D V2 누적 함수는 A4_full.py에 포함돼 있다.

```bash
python part_C/week17/scripts/summarize.py  # 저장된 데이터로 표만 다시 작성
python part_C/week17/scripts/A4_full.py --cache-only  # 기존 V2 캐시가 있을 때
```

캐시가 없다면 --cache-only를 빼고 실행한다. 이 경우 로컬에 저장된 Qwen 7B 모델을 MPS에 로드할 수 있다. 모델 가중치와 .pt 캐시는 배포하지 않는다.
