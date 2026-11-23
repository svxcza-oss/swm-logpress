# Week14 | Qwen2.5-7B FP16 · 32K 실제 KV Cache 압축 진행 기록

> 실험일: 2026-11-23 · 프로젝트: LogPress · 상태: **실제 모델 Prefill → Blockwise Attention → KV 물리 압축 → 1-token Forward 성공**  
> 실행 파일 원본: `part_C/week15_integration/run_real_kv_blockwise.py` → Week14에 실행 당시 파일 복제 보존.  
> **연구 목적:** 32K 로그에서 실제 Qwen KV Cache를 압축할 수 있는지 확인. 양자화는 이번 성공에 필요하지 않았음.

## 1. 실행 환경과 고정 조건

| 구분 | 값 |
|---|---|
| 기기 | MacBook Pro (Apple Silicon, 통합 메모리 24 GB) |
| 모델 | `Qwen/Qwen2.5-7B-Instruct` |
| 가중치 및 KV dtype | **FP16 / FP16**, 가중치 양자화 **미사용** |
| 디바이스 / Attention 구현 | Apple MPS / PyTorch SDPA |
| 실행 환경 | 기존 `.venv` (Metal 양자화용 `.venv-metal`과 분리) |
| 입력 | `Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt` |
| 입력 규모 | **32,727 tokens / 289 log lines** |
| Keyword Anchor | **157** (선택기 특징; 정답 Alert/원인 라벨과 구별) |
| 적용 정책 | `A4_plus_attention` |
| 설정 | `--keep-ratio 0.5 --prefill-step 128 --block-size 32 --query-limit 512 --max-tokens 32768` |
| 위치 정보 | 원본 1시간 윈도우의 노드별 상대 위치 CSV, 실행 시 `data_bridge.py`로 매핑 |
| 출력 | `part_C/week15_integration/output/7b_fp16_32k.json` (원본 실행 결과) |

> 실제 사용한 Transformers/PyTorch의 정확한 패치 버전은 실행 JSON에 저장되지 않았으므로, 재현 시 `.venv`에서 버전 확인 후 추가 기록한다. 다른 환경으로 재실행한 결과와 직접 합치지 않는다.

## 2. 실험 결과: 압축률, 보존 상태, 메모리

| 측정 항목 | 실측 값 | 주의 사항 |
|---|---:|---|
| 입력 토큰 | **32,727** | 원본 청크를 실제 토크나이저로 변환 |
| 선택·보존 토큰 (A4) | **16,357** | 선택된 *전체 로그 라인*에 해당하는 토큰 수 |
| 토큰 보존 비율 | **49.98%** | `16,357 / 32,727` |
| **토큰 압축률** | **50.02%** | `1 - 보존 토큰 / 입력 토큰` |
| 전체 로그 라인 | **289** | 로그 라인의 수, 토큰 수가 아님 |
| 선택된 로그 라인 | **115** | 라인 전체 선택 |
| 전체 라인 선택 비율 | **39.79%** | `115 / 289`; 원인·증거 보존율이 **아님** |
| 압축 전 KV 텐서 | **1,789.8 MiB** | 실제 모든 레이어 K+V 텐서 바이트의 합 |
| 압축 후 KV 텐서 | **894.5 MiB** | 동일 dtype, 실제 `index_select` 후 텐서 바이트 |
| **KV 텐서 용량 절감** | **895.3 MiB (약 50.02%)** | 로그 출력 소수점 1자리 기준 |
| MPS allocated: Prefill 128토큰 시점 | **14,775.9 MiB** | PyTorch 현재 할당량, 시스템 전체 사용량이 아님 |
| **MPS allocated: Prefill 종료 시점** | **16,560.9 MiB (약 16.17 GiB)** | 시점별 할당량, 실행 중 **최대 피크**라고 볼 수 없음 |
| 압축된 KV로 1-token Forward | **성공** | `decode_ok=True`; 긴 생성/RCA 정답성은 미검증 |
| **원인·증거 로그 보존율 (정식 KPI)** | **미측정** | 이번 실행은 `--alert-labels` 없이 수행, RCA ground-truth 라벨 없음 |
| Alert 라인 보존율 (대리 지표) | **미측정** | 평가용 라벨 CSV가 제공되지 않음 |

**지표 구분:** 프로젝트의 정식 보존율 정의는 `압축 후 보존된 원인·증거 로그 라인 수 / 압축 전 원인·증거 로그 라인 수`이다. 정식 RCA 라벨이 없으면 계산할 수 없다. `Alert` 라벨로 계산하는 보존율은 **대리 지표**이며 정식 KPI와 혼동하지 않는다. **157개 Keyword Anchor는 평가 정답 레이블이 아니다.** 라벨이 준비되면 `summarize_32k_result.py --labels ...`로 별도 산출한다.

**메모리 해석:** `16,560.9 MiB`는 Prefill 종료 시 `torch.mps.current_allocated_memory()`에서 관측된 수치다. 시스템 24GB 중 실사용 최대치/메모리 피크, 물리 캐시 압축 직후의 전체 메모리 절감량을 뜻하지 않는다. `1,789.8 → 894.5 MiB`는 **KV 텐서 크기**를 직접 잰 수치다. `index_select` 과정에서는 원본/압축 텐서가 순간적으로 공존할 수 있다.

### 같은 입력에서 정책별 선택 결과 (오프라인 Ablation)

| 정책 | 보존 토큰 | 선택 라인 |
|---|---:|---:|
| A1: 구조 + 식별자 | 16,342 | 115 |
| A2: + 위치 | 16,342 | 115 |
| A3: + Anchor 거리 | 16,357 | 115 |
| **A4: + Blockwise Attention** | **16,357** | **115** |

A1~A4는 동일한 원본 Forward/캐시를 토대로 **선택 후보**를 계산했다. **물리 K/V 압축 및 1토큰 디코딩을 수행한 것은 A4 한 정책뿐**이다. A3/A4의 선택 라인 *개수*나 보존 토큰 수가 같더라도 실제 `selected_line_ids`가 같다고 단정할 수 없다. 결과 JSON에서 비교해야 한다.

### Attention 진단

- 원점수 범위: `0.00000154 ~ 0.01026158`
- 라인 점수 min-max 정규화 범위: `0.0 ~ 1.0`, 정규화 평균 `0.0079`
- 서로 다른 점수 개수: **289** (원본 289개 라인에 대한 값)
- **주의:** 이번 Attention은 **마지막 Query 512개**로 계산한 근사 신호다. 전체 32K Query 기반 ObservedAttention과 동등하다고 표현하지 않는다.

## 3. 코드의 실제 실행 과정

1. **라인·토큰 정합성 확보**: 부모 1시간 Chunk의 `line_id`, 원본 문자열, 위치 CSV를 검증한 뒤 Fast Tokenizer로 `token ↔ log line` 매핑을 작성한다. 토큰 경계가 라인 경계를 넘거나 원본 정합성이 맞지 않으면 실패하도록 한다.
2. **진짜 Qwen KV Prefill**: `Qwen2.5-7B-Instruct`를 FP16/MPS/SDPA로 로드한다. 128토큰씩 Forward해 `DynamicCache`의 실제 K/V를 생성한다. 동시에 레이어별 RoPE 적용 Query를 CPU/통합 메모리 쪽에 포착한다.
3. **Blockwise Attention**: 마지막 512개 Query를 32개 단위의 블록으로 나눠 실제 K와 곱하고 causal masking/softmax 후 Key별 확률을 누적한다. **전체 32K×32K Attention 행렬을 한 번에 만들지 않는다.** Layer, KV head, token을 평균/집계하고 라인 점수로 정규화한다.
4. **로그 단위 후보 선택**: 구조/식별자(A1), 위치(A2), Anchor 거리(A3), Attention(A4)을 순차적으로 결합한다. 라인 전체를 선택하는 greedy 방식이며 **토큰 예산**을 넘기지 않도록 한다. 중요도 가중치는 이번 단일 청크에 맞춰 조정한 최적값이 아니다.
5. **실제 K/V 물리 압축**: 선택된 **토큰 인덱스**로 모든 28개 레이어의 Key와 Value를 `index_select(dim=2)`하여 캐시 길이를 줄인다. 7B는 4 KV heads를 사용한다. 이는 각 레이어/헤드별 독립 Top-K 방식과 **다른 공통 라인 선택 정책**이다.
6. **디코딩 스모크 테스트**: 압축 후 Cache를 이용해 다음 1토큰 Forward가 가능하고 Logits가 유한하며 Cache 길이가 1 늘었는지 검사했다. 보존된 K의 RoPE 원래 위치와 새 토큰의 물리 Cache 위치를 분리해 다루므로 **연속 다중 토큰 생성**은 별도 검증이 필요하다.

## 4. 재현 실행 방법

프로젝트 최상위 디렉터리에서 아래 명령을 실행한다. 원본 Thunderbird Chunk, `window_314927_metadata.csv`, 위치 CSV 및 Week14의 `ablation_core.py`, Part C 의존 모듈이 필요하다.

```bash
source .venv/bin/activate
python part_C/week14/run_real_kv_blockwise.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --subchunk-path Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt \
  --max-tokens 32768 \
  --policy A4_plus_attention \
  --keep-ratio 0.5 \
  --prefill-step 128 \
  --block-size 32 \
  --query-limit 512 \
  --output part_C/week14/output/7b_fp16_32k.json
```

- 기존 **실제 성공 실행**의 결과 파일: `part_C/week15_integration/output/7b_fp16_32k.json`
- Week14 스냅샷으로 **재실행 시 생성할 파일**: `part_C/week14/output/7b_fp16_32k.json`
- 기존 결과 JSON을 복사하면 재연산 없이 보고서를 산출할 수 있다.

```bash
python part_C/week14/summarize_32k_result.py \
  --result part_C/week14/output/7b_fp16_32k.json
```

라벨 CSV가 존재하면 (`line_id,is_alert` 열 필요) 다음과 같이 **Alert 대리 보존율**을 추가 측정한다.

```bash
python part_C/week14/summarize_32k_result.py \
  --result part_C/week14/output/7b_fp16_32k.json \
  --labels part_C/src/output/week6_314927/window_314927_alert_labels.csv \
  --output-md part_C/week14/output/7b_fp16_32k_measured_metrics.md
```

평가 CSV를 사용해도 선택 결과 자체는 바꾸지 않는다. 라벨 파일이 없거나 원본 289개 라인에 대해 라벨 범위가 불완전하면, 실측 보존율로 제출하지 않는다.

## 5. 다음 진행 계획 (압축률 확장 필수)

가중치 양자화는 **32K 목표 달성에 필요하지 않았으므로 일단 보류**한다. 동일 모델/입력/선택기 설정을 유지하고 압축률만 바꿔 검증한다.

| 압축 목표 | `--keep-ratio` | 토큰 예산(이론상) | 상태 |
|---|---:|---:|---|
| 50% 압축 | `0.5` | 약 16,363토큰 | **성공** (실제 16,357토큰 보존) |
| **70% 압축** | **`0.3`** | 약 9,818토큰 | **미실험 · 다음 진행** |
| **90% 압축** | **`0.1`** | 약 3,272토큰 | **미실험 · 다음 진행** |

라인 전체를 보존하는 정책이므로 정확히 30%/10% 토큰을 채우지 않을 수 있다. **실제 압축률은 JSON의 `physical_cache_reduction`으로 검증**한다. 매 실험마다 `--output` 파일명을 다르게 저장한다.

### 권장 추가 실험

1. **원인·증거 보존율 평가**: 가능하면 RCA ground-truth 라벨을 연결해 정식 보존율(원인·증거 로그)을 계산. 그전까지 Alert 보존율은 *proxy*로만 표기. 50/70/90% 압축 모두 비교.
2. **A3 vs A4 기여 검증**: `selected_line_ids`의 실제 차이와 Attention-only 순위/선택 효과 비교. A3/A4 카운트가 같다는 이유로 Attention 효과가 없거나 있다고 결론 내리지 않기.
3. **압축 후 연속 생성 검증**: 16~32토큰 이상 반복 디코딩, Cache 길이/position과 NaN 확인. 같은 질문에 대한 원본 KV vs 압축 KV 답변 비교; 1-token 테스트만으로 생성 품질을 증명하지 않기.
4. **다른 로그/윈도우 일반화**: Thunderbird Chunk12 등 시간적 위치 패턴이 반대인 데이터와 Nezha 등의 독립 데이터셋으로 검증. 단일 Chunk13 결과에 맞춘 가중치 튜닝 금지.
5. **동일 예산 Baseline 비교**: SnapKV, H2O, ObservedAttention 및 구조/키워드 필터링을 **동일한 입력·실제 토큰 예산·라벨 지표**로 비교. KV-head별 선택 방식과 공통 로그 라인 선택 방식의 차이도 명시.
6. **Attention 근사 민감도**: `--query-limit 512`를 1024/2048로 바꾸고 로그 선택·보존율 비교. 전체 Query(`0`)는 메모리/시간 부담이 있으므로 작은 입력에서 먼저 비교.
7. **메모리/속도 피크 계측**: Prefill·Blockwise scoring·압축 중 피크 할당량 및 실행 시간 구간별 기록. `KV tensor bytes`와 `MPS allocated`, 전체 시스템 메모리 구분.

## 6. 현재 단계의 결론과 한계

- **증명한 것**: FP16 Qwen2.5-7B에서 32,727개 토큰에 대해 실제 K/V 생성, Blockwise 중요도 계산, 약 50% 물리 KV 압축, 압축 후 1토큰 Forward 성공.
- **증명하지 않은 것**: 원인·증거 로그 보존율, Alert 라인 보존율, 70%/90% 압축 성공, 지속적인 생성 정확성, RCA 답변 성능, 다른 데이터셋으로의 일반화, 원래 per-head ObservedAttention 구현과의 동치성.

> 참고: 이 문서의 실측 수치는 **2026-11-23 사용자가 실행한 FP16 7B/32K 터미널 로그** 기준이다. 실제 환경의 결과 JSON 파일을 Week14로 복사해 커밋해야 선택 라인 ID 등 재검증이 가능하다.
