# Week14 — Part C × Part D 통합 Ablation 실험

> **한 줄 요약:** Part C의 다중 Anchor 기반 **구조·식별자·Anchor 거리** 점수에 Part D의 **원본 윈도우 위치값**을 하나씩 추가해, **같은 32K Chunk / 같은 50% 토큰 예산 / 같은 라인 선택 규칙**에서 Alert 보존율이 어떻게 변하는지 비교한다.

## 1. 왜 만들었나?

- **기존 Part C(2026-11-20):** 여러 WARN/ERROR 키워드 로그를 Anchor로 사용하고, 구조·식별자·Anchor 거리를 계산하는 32K Chunk 선택기가 있다. 하지만 Chunk13의 Alert 54개가 모두 Anchor 후보에 포함돼 높은 보존율이 다른 사건에도 유지될지는 아직 모른다.
- **Part D:** 같은 노드·정각 기준 1시간 윈도우 안에서 `P = rank / (N-1)`을 정의하고 위치의 이상 로그 판별력을 AUC로 분석했다.
- **Week13:** `1-P`(앞쪽 우선) 선택으로 Chunk13 Alert **38/54(70.37%)**, `P`(뒤쪽 우선)로 **16/54(29.63%)**를 보존했다. 이는 *위치 단독* 결과였고, 기존 Part C와 동일 선택기로 비교한 결과는 아니었다.

따라서 이번에는 **두 신호를 같은 점수·선택 파이프라인에 넣어 위치 추가 효과를 확인한다.** Week13과 기존 Part C의 과거 결과는 참고값이며, 아래 스크립트 실행 전에는 *새 통합 Ablation의 결과가 아직 없다*.

## 2. 이번 실험의 통제 조건

| 조건 | 적용 내용 |
|---|---|
| 같은 데이터 | 모두 동일 `window_314927_chunk13.txt`(필요 시 Chunk12 추가) |
| 같은 토큰 예산 | `keep_ratio=0.5`; 각 줄을 **통째로** 보존하며 예산 초과 금지 |
| 같은 후보 | Anchor 포함 **모든 로그 라인**, 필수 보호 라인 없음 |
| 같은 선택 | 점수 내림차순 → 동점 `SHA256(seed:line_id)` → 동일 greedy 토큰 예산 적용 |
| 한 신호씩 추가 | 앞 단계의 **계수는 건드리지 않고** 다음 신호만 더함 |
| 하드케이스 | 전체 Alert, 비-WARN/ERROR **키워드 Anchor** Alert, 1시간 윈도우 중간 위치 Alert를 따로 집계 |
| 정답 분리 | Alert 라벨은 **선택이 끝난 뒤** 평가에만 사용. RCA 실제 원인·증거 라벨 아님 |

주의: 여기서 "같은 예산"은 **예산 상한**이 같다는 뜻이다. 완전한 로그 줄만 보존하기 때문에 실제 보존 토큰 수는 방식별로 소폭 차이 날 수 있다.

## 3. 비교하는 방식 (Ablation ladder)

| 이름 | 점수 | 비교 목적 |
|---|---|---|
| `A0_structure` | `0.5 × 구조` | 최초 시작 |
| `A1_plus_identifier` | `A0 + 0.5 × 식별자` | **식별자** 추가 효과 · 기존 Part C 구조/식별자 기준선과 동일 |
| `A2_plus_position` | `A1 + 0.2 × (1-P)` | **Part D 위치** 추가 효과 (핵심) |
| `A3_plus_anchor_distance` | `A2 + 0.2 × Anchor 거리` | **Anchor 거리** 추가 효과 |
| `A4_plus_attention` | `A3 + 0.2 × 실제 Attention` | 실제 Attention 데이터가 주어진 경우에만 실행 |

별도 **참고 실험**: `P0_position_front`(위치 단독 `1-P`), `P1_position_back`(위치 단독 `P`), `D0_keyword_reference`(키워드만). 이 셋은 위의 순차 Ablation과 직접적인 "한 신호 추가" 쌍이 아니다.

여기서 `0.2`는 우선 탐색용 계수이며 **최적 가중치가 아니다**. AUC의 `P = rank/(N-1)`은 원본 그대로 유지하고, `1-P`는 Week13에서 제안한 **앞쪽 우선 선택 정책**이다. AUC 수치 자체를 압축 점수로 사용하지 않는다. 점수는 합산하지만 최종 선택은 **순위**로 하므로 계수의 합을 반드시 1로 맞출 필요는 없다.

> **핵심 비교:** `A1` 대 `A2`가 위치 신호만 추가한 실험이다. `A2` 대 `A3`는 Anchor 거리만 추가한 실험이다. `A0` 대 `A1`는 식별자만 추가한 실험이다.

## 4. 실행 방법 (맥북, 저장소 루트에서)

먼저 `main`에 기존 담당자의 **최신** `part_C/src/chunk_line_selector.py`가 반영되어 있어야 한다. 이전 버전의 `line_kv_compressor.py`만 있다면 이 코드는 실행할 수 없다.

```bash
cd ~/projects/swm-logpress
source .venv/bin/activate

# 기존 Part A week6 자료로 Chunk13 하나 비교
python part_C/week14/run_ablation.py --chunks 13 --keep-ratio 0.5

# Chunk12와 13 비교 (각 Chunk를 독립 입력으로 동일 조건 실행)
python part_C/week14/run_ablation.py --chunks 12 13 --keep-ratio 0.5
```

필요한 입력은 이미 가지고 있는 `Part_A/week6/thunderbird/chunks/window_314927_metadata.csv`와 15개 `window_314927_chunk*.txt`야. `prepare_week6_thunderbird.py`가 전체 원본 윈도우의 위치와 각 Chunk 토큰 맵을 다시 생성하며, 실제 데이터와 메타데이터의 토큰 수 일치도 검사한다. 모델 Tokenizer는 `Qwen/Qwen2.5-3B-Instruct`를 쓴다.

```bash
# 원본 토큰 인덱스까지 별도 JSON에 저장하고 싶다면
python part_C/week14/run_ablation.py --chunks 13 --keep-ratio 0.5 --save-selections

# 기존 Part C + Part D + Week14 회귀 테스트
python -m pytest \
  part_C/src/test/test_chunk_line_selector.py \
  part_C/src/test/test_line_kv_compressor.py \
  part_C/src/test/test_line_kv_compressor_position.py \
  part_C/week14/test/test_ablation.py -q
```

A4 Attention 단계는 **32K의 실제 라인 Attention이 있어야만** 실행돼. 데이터가 없으면 **실험에서 제외**하며 0점 Attention을 만들어 사용하지 않는다. 후에 `{anchor_id: {previous_line_id: attention_value}}` JSON이 준비되면 `--attention-template '.../chunk{chunk}.json'`을 지정할 수 있다. 모든 Anchor에 대한 과거 라인의 Attention이 있어야 한다.

### 결과 파일

- `part_C/week14/output/window314927_ablation.json`: 전체 방법·Chunk 결과 + Macro/Micro 보존율 + 하드케이스 집계
- `part_C/week14/output/prepared/...`: 변환 CSV 및 토큰 맵 (자동 생성, Git 제외)
- `--save-selections`를 넣은 경우 `output/selections/chunk13_A2_plus_position.json` 등: 보존된 원본 토큰 인덱스 (추후 KV 적용용)

## 5. 결과 해석 시 주의점

- `non_keyword_anchor_alert`: **평가상 Alert지만 `detect_level()`에서 WARN/ERROR 키워드 Anchor로 선택되지 않은 라인**. Chunk13에서는 0개일 수 있으니 `N/A`로 표기한다. '비-ERROR' 전체와 완전히 같은 정의는 아니다.
- `middle_original_hour_alert`: Part D 원본 1시간 윈도우·노드별 위치가 **0.25~0.75**인 Alert. **Chunk 내부 중간 25~75%가 아니다.**
- `after_last_anchor_alert`: Chunk의 마지막 Anchor 이후에 위치한 Alert를 따로 집계한다. 없으면 `N/A`.
- `micro_recall`: 여러 Chunk의 보존 Alert 수 / 여러 Chunk의 전체 Alert 수. `macro_recall`: Alert가 있는 Chunk별 보존율의 평균. Alert가 없는 Chunk는 분모에 억지로 포함하지 않는다.
- 현재 결과는 **Thunderbird Alert 보존율(대리지표)**이므로 RCA 원인·증거 보존율 또는 모델 생성 성능이라고 주장하면 안 된다.
- 현재 구현은 **선택할 로그·토큰 인덱스**를 계산한다. 기존 `compress_kv()`를 따로 호출하면 legacy K/V 추출에 사용할 수 있지만, **실제 Qwen 32K 모델의 KV 압축·연속 생성은 아직 실험하지 않았다.**
- 최신 Part C 원본 `source.csv` 대신 Part A의 *라벨이 제거된 Chunk 텍스트*에서 host/component/content를 복원한다. 기존 연구의 파서와 문자열 정규화 방식이 완전히 같은지는 최종 재현 시 함께 확인해야 한다.
- Anchor 키워드와 Alert 정답이 많이 겹치는 데이터셋에서는 결과가 높게 나올 수 있다. 다른 Window와 실제 Nezha 원인 라벨에서 일반화 검증이 필수다.

## 6. 파일 역할

| 파일 | 설명 |
|---|---|
| `ablation_core.py` | Part C 다중 Anchor 특징 + Part D 위치 결합, 공통 선택·하드케이스 평가 |
| `run_ablation.py` | Part A Chunk를 읽고 모든 실험 실행, JSON/표 출력 |
| `test/test_ablation.py` | 공통 후보·동일 예산·Part C 기준선 일치·라벨 분리 등 테스트 |
| 기존 `part_C/src/chunk_line_selector.py` | 다중 Anchor·구조·식별자·거리·Attention 특징 생성 (수정하지 않음) |
| 기존 `part_C/src/line_kv_compressor_position.py` | Part D 원본 윈도우 위치값 계산 (수정하지 않음) |
| 기존 `part_C/src/prepare_week6_thunderbird.py` | Part A Chunk 변환 (수정하지 않음) |

**팀장님과 확인할 핵심 질문:** `A1` 대비 `A2`에서 Alert/하드케이스 보존율이 개선되는가? `A3`까지 추가하면 어떠한가? 현재는 Chunk13만으로 결론을 내리지 않고 다른 사건에서도 검증하자.


## Chunk12 짧은 로그 파싱 수정 (2026-11-23)

기존 `parse_chunk_source()`는 공백으로 분리했을 때 **항상 9개 필드**
(`timestamp date node month day clock source component content`)가 있어야 한다고
가정했다. Chunk12의 local line 116에서 이 가정이 깨져 실험이 중단됐다.

현재 수정안은 다음과 같다.

- 정상적인 9개 이상 필드는 **원래 파싱 결과와 동일하게 유지**한다.
- `component:`까지만 있고 내용이 빈 8개 필드는 `content=""`로 둔다.
- 더 짧은 형식은 `timestamp/date/node`를 유지하고, 불명확한 `component`는
  빈 문자열로 두며 남은 문자열을 `content`에 보존한다. **라인 자체는 삭제하지 않는다.**
- 비표준 로그 수와 global `line_id`를 실행 출력과 결과 JSON의 `manifest`에 기록한다.
- Alert 라벨은 여전히 **선택 결과 평가에만** 사용한다.

이 처리는 **파싱 오류를 복구하기 위한 보수적인 규칙**이지, 실제 원본 데이터의
로그 형식을 완벽하게 해석했다는 보장이 아니다. 비표준 로그가 많이 발견되면
원본 해당 라인을 확인하고 전용 파서를 보강해야 한다. 수정 후에는 동일
Chunk13 결과가 변하지 않는지 먼저 확인한다.
