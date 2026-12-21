# LogPress Week16 — 32K 압축 성능 및 Baseline 예비 비교

- 작성일: 2026-12-15
- 범위: 시험기간 이후(12/14~12/15) 수행한 실험 및 기존 11/23 50% 실험의 재평가
- 담당: Part C 통합 실험 / Part A·D Baseline 예비 검증
- 상태: 32K 실제 KV 압축 검증 완료, 네 Baseline 예비 비교 완료, 공식 1차 GO 판정 및 Nezha 2차 평가는 미완료

## 1. 목적 및 복귀 점검

기존 7B FP16·32K 50% 압축 실험을 70%, 90%로 확장하고 Thunderbird Alert 보존율을 측정한다. Attention 추가가 실제 선택 결과를 변화시키는지 점검하고, Part D Blockwise Baseline을 활용해 동일 입력에서 예비 비교한다.

복귀 시 원격 main은 `8dbdafb`였으며, fetch 이후 새 커밋이 확인되지 않았다. Week14 실행 코드가 `ablation_core.py`에 의존하지만 해당 파일 등이 Git에 누락되어 있어 다섯 파일을 추가했다. `python -m pytest part_C/week14/test/ -q` 결과 **27 passed (0.75s)**. 커밋 `a657683` (`fix: add missing week14 ablation dependencies`)의 main push를 확인했다. 다른 팀원의 신규 clone 재현성 검증은 별도로 필요하다.

## 2. 공통 실험 조건

| 항목 | 설정 |
|---|---|
| 모델 | Qwen/Qwen2.5-7B-Instruct |
| 환경 | MacBook Apple Silicon, 24 GiB 통합 메모리, MPS |
| 라이브러리 | PyTorch 2.15.0, Transformers 4.57.6 (기존 `.venv`) |
| 모델 및 KV 정밀도 | FP16 |
| 입력 | Thunderbird window 314927, chunk13 (`Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt`) |
| 입력 크기 | 32,727 tokens / 289 lines / 54 Alerts |
| 원본 Line ID | 5589~5877 |
| Prefill | SDPA, 128 tokens/step |
| LogPress 점수 | Block size 32, 최근 512개 Query, FP32 QK 재계산 |
| Baseline V2 점수 | Block size 16, 전체 Query, FP32 QK 및 Softmax |
| 목표 압축률 | 50%, 70%, 90% |

Alert 라벨은 원본 metadata CSV의 `alerts`에서 추출하여 모든 289개 라인에 대해 `line_id,is_alert`를 기록했다. 정답 54개는 평가에만 사용했다. 157개의 keyword anchor는 Alert 정답과 동일한 개념이 아니다.

**평가 지표:** Alert recall = (선택된 Alert 라인 수) / (전체 Alert 라인 수). 이는 Thunderbird의 대리 지표이며, 연구 공식 KPI인 RCA 원인·증거 라인 보존율과 동일하지 않다.

## 3. LogPress: 실제 KV 압축과 Alert 보존율

A4를 물리적으로 적용했다. A1~A3는 동일 후보·토큰 예산의 오프라인 선택 결과다. 50% 실행은 11/23에 확보한 결과를 재평가했고, 70/90%는 12/14에 실행했다.

| 항목 | 50% | 70% | 90% |
|---|---:|---:|---:|
| 목표 keep ratio | 0.5 | 0.3 | 0.1 |
| 보존 토큰 예산 | 16,363 | 9,818 | 3,272 |
| 실제 보존 토큰 | 16,357 | 9,803 | 3,245 |
| 실제 압축률 | 50.02% | 70.05% | 90.08% |
| 선택 로그 | 115 | 69 | 23 |
| 보존 Alert | 54/54 | 30/54 | 11/54 |
| Alert recall | **100.00%** | **55.56%** | **20.37%** |
| 압축 전 KV (MiB) | 1,789.8 | 1,789.8 | 1,789.8 |
| 압축 후 KV (MiB) | 894.5 | 536.1 | 177.5 |
| 1-token Forward | 성공 | 성공 | 성공 |

Prefill 종료 MPS 텐서 할당량은 세 조건 모두 16,560.9 MiB (약 16.17 GiB). 이것은 전체 시스템 사용량 또는 피크 메모리 측정값이 아니다. LogPress는 전체 KV를 생성한 후 압축하므로 압축률을 높인다고 Prefill 피크가 자동으로 감소하지 않는다. 원래 RoPE 위치를 유지한 K/V를 실제로 `index_select`하고 압축 후 1-token Forward를 검증했으나, 다중 토큰 생성/RCA 품질은 검증하지 않았다.

### Ablation

| 정책 | 50% | 70% | 90% |
|---|---:|---:|---:|
| A1 Structure + Identifier | 53/54 (98.15%) | 31/54 (57.41%) | 11/54 (20.37%) |
| A2 + Position | 53/54 (98.15%) | 30/54 (55.56%) | 12/54 (22.22%) |
| A3 + Anchor Distance | 54/54 (100%) | 30/54 (55.56%) | 11/54 (20.37%) |
| A4 + Attention | 54/54 (100%) | 30/54 (55.56%) | 11/54 (20.37%) |

A3 = 0.5 × Structure + 0.5 × Identifier + 0.2 × Position_front + 0.2 × Anchor_Distance. A4 = A3 + 0.2 × Attention. A3/A4 선택 라인 ID 집합은 세 압축률 모두 동일(Jaccard 100%). Position·Distance의 효과는 압축률에 따라 달랐으며 단일 Chunk에서 일반화할 수 없다.

## 4. Attention 가중치 진단 (12/14)

`diagnose_attention.py capture`로 한 번의 7B 실행에서 로그별 토큰 매핑과 특징 점수를 저장하고, `analyze`에서 3개 압축률 × 8개 점수 조건을 오프라인 평가했다. 기존 결과 6건(A3/A4 × 3개 압축률)은 모두 MATCH. 원래 gain 0.2에서 138/289개 라인의 순위가 바뀌었지만(결정론적 동점 처리 포함), 세 토큰 예산에서 최종 선택 집합은 동일했다.

| 점수 | 중앙값 | P90 | P99 | 최댓값 | 평균 |
|---|---:|---:|---:|---:|---:|
| Attention raw | 7.42727e-6 | 3.04467e-5 | 0.00199216 | 0.0102616 | 8.30646e-5 |
| Attention Min-Max | 0.000574266 | 0.00281786 | 0.194017 | 1 | 0.00794629 |
| Weighted Attention | 0.000114853 | 0.000563572 | 0.0388034 | 0.2 | 0.00158926 |

가중치 적용 후 평균 기여량: Structure 0.203102, Identifier 0.0744498, Position_front 0.0411752, Anchor Distance 0.0254941, Attention 0.00158926. Attention 평균 추가량은 A3 평균 0.344221의 약 0.46%였다. 극단값에 민감한 Min-Max 스케일이 영향력을 약화시켰을 가능성이 있으나, 이것만으로 원인을 확정하지 않는다.

| Attention gain | 50% recall | 70% recall | 90% recall |
|---:|---:|---:|---:|
| 0.0 (A3) | 100% | 55.56% | 20.37% |
| 0.2 (A4) | 100% | 55.56% | 20.37% |
| 0.5 | 100% | 55.56% | 20.37% |
| 1.0 | 100% | 55.56% | 20.37% |
| 2.0 | 100% | 55.56% | 18.52% |
| 5.0 | 100% | 51.85% | 16.67% |
| 10.0 | 100% | 53.70% | 16.67% |
| Attention Only | 29.63% | 18.52% | 9.26% |

가중치를 높이면 선택 라인은 변화했으나 보존율은 향상되지 않았다. gain 10에서 A3 대비 Jaccard는 50/70/90% 압축에서 91.74%, 78.48%, 63.33%. Attention Only는 각각 16/54, 10/54, 5/54를 보존했다. 이는 동일한 특징과 선택기를 사용한 오프라인 평가로, 각 gain에서 물리적 KV 압축이나 Forward를 재실행한 것은 아니다.

**결정:** Thunderbird Alert에 과적합하지 않기 위해 현재 가중치 및 A4 구조를 잠정 동결한다. 실제 RCA에서는 Attention이 다른 기여를 할 수 있으므로 삭제하거나 최종 가중치를 정하지 않는다. 정규화, Query 범위, Head/Layer 집계 개선은 독립 데이터 평가 후 검토한다.

## 5. Part D Baseline 예비 비교 (12/15)

기존 Git 코드를 수정하지 않기 위해 `~/projects/logpress-baseline-mps.MAN2Uf`에 `git archive`로 Part A Week11과 Part D Week15 Blockwise를 복사했다. 기존 Part D의 ObservedAttention/H2O 점수 및 선택 규칙을 이용하는 별도 스크립트를 작성했다. KVPress를 설치하지 않고 기존 `.venv`를 재사용했다.

두 방법 모두 한 번의 SDPA 분할 Prefill에서 전체 Query의 causal attention probability 합을 누적한다. ObservedAttention은 해당 Key를 볼 수 있는 Query 수로 나누고 GQA 그룹 평균을 낸 후 Top-K를 선택한다. H2O는 그룹 합산 후 Heavy Hitter와 Recent에 예산을 나눈다. 이는 Part D의 prefill 기준 H2O 재현이며 원 논문의 전체 online autoregressive 정책을 검증한 것은 아니다. V2는 CPU에서 per-head Top-K를 선택한다.

### V1 실패 및 V2 수정

| 항목 | V1 | V2 |
|---|---|---|
| QK 연산 | FP16 | FP32 |
| Block size | 32 | 16 |
| GQA | Key 반복 확장 | 그룹별 matmul, 반복 확장 제거 |
| 유효성 확인 | 최종 finite 확인 | 매 Prefill의 Query head별 확률 질량 확인 + 최종 finite 확인 |
| 메모리 | 캐시 해제 없음 | 매 Prefill 단계 MPS empty_cache, driver allocation 기록 |
| 점수 저장 | 정상 결과 미확보 | 검증된 `.scores.pt` 저장 후 평가 |
| 마지막 기록 elapsed | 2,800.3s | 250.0s |
| 마지막 MPS allocated | 16,659.1 MiB | 16,658.9 MiB |
| 마지막 driver allocated | 미측정 | 19,528.7 MiB |
| 결과 | 전체 Query 처리 후 `isfinite` AssertionError | 유효성 검사 및 보존율 평가 성공 |

V1 25.6K→26.6K 구간이 371.1초로 급격히 느려졌고, 별도 터미널에서 Swap 사용량 약 10.22 GiB(10,469.94 MiB)를 관측했다. 메모리 압박이 지연에 기여했을 가능성이 높지만 실시간 I/O를 검증하지 않았고 NaN/Inf의 최초 발생 위치·원인도 확정되지 않았다. FP16 QK overflow가 원인 후보였다.

V2는 재부팅, FP32, 블록 크기, GQA 방식, 캐시 관리 등을 동시에 변경했다. 로그에 기록된 elapsed는 약 91.1% 감소했지만 단일 변경의 인과 효과가 아니며, LogPress 대비 공식 latency benchmark도 아니다. V2의 250초는 모델 로딩을 포함한 스크립트 시계의 마지막 Prefill/점수 집계 시점 기록이며 평가 완료 전체 시간과 구분한다. 실제 MPS에서 V2의 전체 Query 점수 검증과 보존율 측정에 성공했다.

### 예비 결과

| 압축기 | 50% | 70% | 90% |
|---|---:|---:|---:|
| ObservedAttention | 17/54 (31.48%) | 11/54 (20.37%) | 5/54 (9.26%) |
| H2O | 18/54 (33.33%) | 11/54 (20.37%) | 5/54 (9.26%) |
| StreamingLLM | 25/54 (46.30%) | 16/54 (29.63%) | 6/54 (11.11%) |
| SnapKV | 8/54 (14.81%) | 5/54 (9.26%) | 2/54 (3.70%) |
| LogPress A3 | 54/54 (100%) | 30/54 (55.56%) | 11/54 (20.37%) |
| LogPress A4 | 54/54 (100%) | 30/54 (55.56%) | 11/54 (20.37%) |

| 항목 | 50% | 70% | 90% |
|---|---:|---:|---:|
| Baseline 보존 토큰 수 (각 Layer·KV head) | 16,363 | 9,818 | 3,272 |
| Baseline 선택 라인 수 (측정한 방법 공통) | 144 | 86 | 28 |
| LogPress A4 실제 보존 토큰 수 (공통 선택) | 16,357 | 9,803 | 3,245 |
| LogPress A4 선택 라인 수 | 115 | 69 | 23 |
| LogPress / 최고 Baseline recall 비율 | 2.16배 | 1.88배 | 1.83배 |
| 최고 Baseline 대비 차이 | +53.70%p | +25.93%p | +9.26%p |

같은 입력 토큰과 로그 매핑, Alert 집합을 검증했다. 다만 Baseline은 per-layer/head token survival을 Week11 LineScore 기반 Top-K 라인으로 투영했으며, LogPress는 실제 토큰 예산 내 전체 라인을 보존한다. Baseline Top-K 라인이 실제로 완전한 KV 형태로 남았음을 뜻하지 않는다. V2는 실제 모델 점수로 생존 인덱스를 산출했으나 물리적 압축 및 압축 후 Forward는 수행하지 않았다. 이 결과는 공통 판정 기준 확정 전 단일 Chunk 예비 비교이며 공식 우위 판정이 아니다.

<!-- extra16 -->
### 추가 측정 방법과 Alert 라인 ID

StreamingLLM은 처음 4개 토큰과 나머지 예산만큼의 마지막 토큰을 유지한다. Week 11 평가기가 레이어와 KV 헤드별 토큰 생존 비율을 라인별로 평균 내고 상위 144, 86, 28줄을 선택한다. 동점이면 앞 라인이 우선이다.

SnapKV는 Qwen2.5-7B-Instruct FP16으로 128토큰씩 SDPA Prefill을 수행했다. 마지막 64개 Query의 causal 확률을 FP32로 16개씩 재계산하고 이전 Key에 대한 평균에 폭 5의 평균 풀링과 GQA 평균을 적용했다. 마지막 64개 토큰은 유지했다. 두 추가 방식 모두 선택 인덱스 기준으로 평가했다.

[결과와 선택 ID](output/week16_extra.json) / [재현 코드](baseline/Week16_finish.py)

저장소 루트에서 `.venv/bin/python part_C/week16/baseline/Week16_finish.py` 실행. 기존 manifest는 최초 배포 시점의 기록이다.

<details>
<summary>StreamingLLM 압축률별 Alert ID</summary>

- **50%**  5729, 5743, 5751, 5752, 5765, 5766, 5767, 5782, 5783, 5789, 5790, 5799, 5800, 5816, 5817, 5822, 5823, 5832, 5833, 5848, 5853, 5854, 5869, 5870, 5871
- **70%**  5789, 5790, 5799, 5800, 5816, 5817, 5822, 5823, 5832, 5833, 5848, 5853, 5854, 5869, 5870, 5871
- **90%**  5848, 5853, 5854, 5869, 5870, 5871

</details>

<details>
<summary>SnapKV 압축률별 Alert ID</summary>

- **50%**  5589, 5833, 5848, 5853, 5854, 5869, 5870, 5871
- **70%**  5589, 5854, 5869, 5870, 5871
- **90%**  5589, 5871

</details>

## 6. 결론 및 남은 작업

- 7B FP16·32K에서 LogPress 실제 KV 압축 및 1-token Forward를 세 압축률에서 검증했다.
- Thunderbird Chunk13에서 베이스라인별 Alert 보존율을 비교했다.
- 독립 Chunk 검증, 동일한 보존 판정 기준과 팀 GO/NO-GO 기준의 적용이 남아 있다.
- 기존 Baseline 공식 검증은 팀장님 담당. Part C는 현재 설정을 잠정 고정하고 Nezha 정제 및 실제 RCA 원인·증거 Ground Truth 설계로 이동한다.
- Nezha 라벨이 서비스 단위인지 로그 라인 단위인지 확인하기 전에는 임의의 ERROR/WARN을 RCA 정답으로 간주하지 않는다.

## 7. 스냅샷 구조와 재현 방법

이 폴더는 기존 `part_C/week14` 및 `part_D(select,review)/week15_blockwise`를 수정하지 않고, 실제 실행한 로컬 파일을 복사한 기록이다. `manifest.json`은 원본 경로/파일 해시/복사 결과 및 제외한 데이터·점수 캐시 정보를 기록한다. 기존 `part_C/src`, `Part_A/week11/common` 등 추적된 의존성은 저장소에서 재사용한다. 모델과 원본 Thunderbird 데이터, 대용량 score cache는 Git에 추가하지 않는다.

- `run_real_kv_blockwise.py`, `blockwise_attention.py`, `data_bridge.py`, `ablation_core.py`, `summarize_32k_result.py`, `run_ablation.py`, `test/`: Week14 실행·평가 코드 스냅샷
- `diagnose_attention.py`: 점수 capture/analyze
- `baseline/run_partd_baselines_mps.py`: V1 실패 기록용 (재실행 비권장)
- `baseline/run_partd_baselines_mps_v2.py`: 검증 성공 버전
- `output/`: 실제 JSON, metrics MD, label CSV, feature snapshot, Attention 진단 파일, Baseline 결과 JSON
- `REPRODUCE.md`: 실행 및 평가 재현 명령

**근거:** 사용자 제공 12/14 압축 및 진단 터미널 출력, 12/15 Baseline V1/V2 출력, Week14 Git 및 테스트 결과. 원시 결과 파일은 수집 스크립트가 실제 맥북에서 복사하고 정합성을 검사한다. 최초 기록 이후 추가한 측정 방법은 5절에 기재했다.
