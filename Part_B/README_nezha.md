# Nezha 로그-원인 데이터셋 (RCA 증거 보존 압축 실험용)

마이크로서비스에 장애를 주입하고, **원인이 그 서비스 로그에 드러나는 사건**만 모아 정제했다.
각 사건마다 ① 장애 구간 전체 로그(모델 입력)와 ② 어느 줄이 원인 증거인지(정답 라벨)를 함께 둔다.

**완료 25건 (OnlineBoutique 10 + TrainTicket 15) · 제외 14건.** (할것 없음 — 전부 처리/판정 끝)

---

## 어떻게 읽나

각 사건 폴더(예: `2022-08-23_144740_productcatalogservice_return/`) 구조:

```
full/<서비스>/input.txt        ← ★ 정제된 전체 로그. 이 txt를 모델 입력으로 읽는다
full/<서비스>/labels.proxy.csv ← 각 줄 정답 라벨 (is_alert=1 = 원인 증거)
full/<서비스>/line_map.csv     ← 줄 ↔ 원본 매핑 / incident.json ← 장애 정보
full/manifest.csv              ← 이 사건 요약 (라인·토큰·후보 수)
chunks32k/02_chunks/<서비스>/chunk_000.txt ...   ← 32K 토큰 단위로 자른 입력
chunks32k/03_labels/<서비스>/chunk_000.proxy.csv ← 32K 각 조각 정답 라벨
선정근거.md                    ← 이 사건을 어떤 기준으로 골랐는지 + 실제 정답 라인 샘플
```

- **모델에 넣는 건 `.txt`뿐.** `.csv`는 정답 라벨·매핑·요약이다.
- 입력 한 줄 형식: `상대시간 서비스 Trace별칭 레벨 메시지`.
- **단일 입력**(`full/.../input.txt`)은 사건 전체를 시간순 한 덩어리로, **32K 입력**(`chunks32k/`)은 32K 토큰 한도로 나눈 조각들. 같은 Trace는 두 조각으로 쪼개지 않는다.

---

## 사건 목록

### OnlineBoutique (2022-08-22 · 23)
| 주입 서비스 | 타입 | 시각 UTC | Trace | 라인 | 토큰 | 32K 청크 | 후보 |
|---|---|---|---:|---:|---:|---:|---:|
| frontend | return | 04:02:07 | 1,509 | 7,289 | 121,480 | 4 | 503 |
| frontend | exception | 04:18:35 | 1,567 | 8,100 | 134,331 | 5 | 38 |
| checkoutservice | exception | 05:01:13 | 58 | 1,378 | 67,135 | 3 | 46 |
| checkoutservice | return | 05:09:50 | 61 | 1,482 | 68,203 | 3 | 25 |
| frontend | return | 12:10:21 | 1,497 | 7,231 | 120,613 | 4 | 489 |
| frontend | exception | 12:27:23 | 1,483 | 7,671 | 126,737 | 4 | 33 |
| checkoutservice | exception | 13:02:09 | 52 | 1,218 | 57,736 | 2 | 36 |
| checkoutservice | return | 13:10:36 | 48 | 1,150 | 55,238 | 2 | 32 |
| productcatalogservice | return | 14:47:40 | 1,416 | 18,486 | 811,766 | 26 | 715 |
| productcatalogservice | exception | 15:04:28 | 1,403 | 16,458 | 725,368 | 24 | 768 |

### TrainTicket (2023-01-29)
| 주입 서비스 | 타입 | 시각 UTC | Trace | 라인 | 토큰 | 32K 청크 | 후보 |
|---|---|---|---:|---:|---:|---:|---:|
| ts-contacts-service | return | 08:43:04 | 24 | 96 | 4,324 | 1 | 19 |
| ts-contacts-service | return | 08:52:06 | 27 | 108 | 4,902 | 1 | 21 |
| ts-contacts-service | return | 08:58:16 | 24 | 96 | 4,356 | 1 | 24 |
| ts-basic-service | return | 09:03:53 | 91 | 1,096 | 176,023 | 6 | 36 |
| ts-basic-service | return | 09:12:56 | 97 | 1,000 | 188,086 | 7 | 54 |
| ts-basic-service | return | 09:21:39 | 110 | 1,064 | 199,406 | 7 | 77 |
| ts-basic-service | exception | 09:25:39 | 96 | 960 | 181,600 | 6 | 8 |
| ts-food-service | return | 09:30:09 | 19 | 69 | 3,450 | 1 | 5 |
| ts-food-service | return | 09:34:19 | 9 | 43 | 1,948 | 1 | 7 |
| ts-verification-code-service | return | 09:42:26 | 10 | 40 | 1,223 | 1 | 5 |
| ts-verification-code-service | return | 09:49:34 | 18 | 72 | 2,258 | 1 | 14 |
| ts-verification-code-service | return | 09:58:04 | 16 | 64 | 2,020 | 1 | 16 |
| ts-travel-service | exception | 10:04:34 | 54 | 539 | 64,048 | 3 | 25 |
| ts-travel-service | exception | 10:12:48 | 69 | 758 | 86,834 | 3 | 47 |
| ts-travel-service | exception | 10:20:10 | 28 | 222 | 31,937 | 1 | 19 |

## 제외 사건 (로그-원인 아님 → 데이터셋에서 뺌)
| 날짜 | 서비스 | 타입 | 시각 | 제외 사유 |
|---|---|---|---|---|
| 2022-08-22 | adservice | return | 07:44:20 | 자기 로그에 원인 신호 없음(정상 INFO만) |
| 2022-08-22 | adservice | exception | 07:53:33 | 자기 로그에 원인 신호 없음(정상 INFO만) |
| 2022-08-23 | adservice | return | 16:13:38 | 자기 로그에 원인 신호 없음(정상 INFO만) |
| 2022-08-23 | adservice | exception | 16:22:53 | 자기 로그에 원인 신호 없음(정상 INFO만) |
| 2023-01-29 | ts-travel2-service | exception | 10:26:20 | 캐스케이드, 자기 로그 신호 불명확 |
| 2023-01-29 | ts-travel2-service | exception | 10:45:10 | 캐스케이드, 자기 로그 신호 불명확 |
| 2023-01-29 | ts-travel2-service | exception | 10:50:16 | 캐스케이드, 자기 로그 신호 불명확 |
| 2023-01-29 | ts-route-service | exception | 10:56:45 | 원인이 INFO 사라짐형 — 보존할 줄 없음 |
| 2023-01-29 | ts-route-service | exception | 11:04:05 | 원인이 INFO 사라짐형 — 보존할 줄 없음 |
| 2023-01-29 | ts-route-service | exception | 11:13:56 | 원인이 INFO 사라짐형 — 보존할 줄 없음 |
| 2023-01-29 | ts-price-service | exception | 11:19:59 | 원인이 INFO 사라짐형 — 보존할 줄 없음 |
| 2023-01-29 | ts-price-service | exception | 11:29:03 | 데이터 공백(로그 6줄, 패턴 미출현) |
| 2023-01-29 | ts-price-service | exception | 11:36:06 | 원인이 INFO 사라짐형 — 보존할 줄 없음 |
| 2023-01-30 | (전체) | metric | - | 전부 cpu·network 고장 → 로그-원인 0 |

- 케스케이드(cascade): 연쇄, 도미노(원인이 한줄로 찍히지 않고, 연쇄로 번져 사라지는 케이스)
---

## 정제 규칙

**대상 선정** — 장애 원인이 **그 서비스 자신의 로그에 드러나는** 사건만 포함한다. adservice·route·price·travel2는 고장이 자기 로그가 아니라 호출한 쪽/트레이스 구조에만 나타나 줄 단위 원인을 정의할 수 없어 제외했다. price 11:29:03은 해당 구간 데이터 공백으로 제외.

**시간** — 주입 pod의 Trace만 보고, 장애 구간에 걸린 Trace의 줄을 복원한다.
- 앵커: OnlineBoutique = `inject_timestamp`(로그와 일치). TrainTicket = `inject_time`(UTC로 해석 — `inject_timestamp`가 로그와 8시간(중국 시차) 어긋나고 일부 값이 중복이라 신뢰 불가).
- 창: 앵커 ±120초.

**정답 라인 (구문→줄 매핑)** — Nezha 공식 `root_cause_*.json`은 "원인 이벤트 쌍 A→B"를 정의한다(줄 라벨이 아님). 이를 줄로 옮기되, 단순 문자열 매칭은 정상 고빈도 로그까지 잡으므로 **전이 깨짐**으로 한정한다:
- 한 Trace 안에 A는 있고 **B가 없으면**(정상 완료 실패) 그 Trace의 A 줄을 원인으로 라벨.
- 전이로 0건인 사건(예외가 명시적 ERROR로 나는 경우, 예: basic exception `BasicServiceImpl#111 catch price exception`)은 창 내 ERROR/WARN 줄로 폴백.
- 토큰: Qwen2.5-7B-Instruct, 특수 토큰 없이.

**라벨 해석** — `is_alert=1`은 원인 증거, `0`은 미선정(정상 판정 아님). 보존율은 사건별 보존 후보 수 ÷ 전체 후보 수이며, 공식 RCA 정확도와 구분한다.

**검증** — 후보↔Trace 정합성(좌표 고유성·trace_id·시각·패턴 일치)과 full=32K청크=후보 수 일치를 코드(`verify_consistency.py`)로 확인했다. 상세는 `claude/` 검증 문서 참조.

---

원본: [IntelligentDDS/Nezha @ d814010](https://github.com/IntelligentDDS/Nezha/tree/d8140101fdb4e7dfb60d3ef9f64706f382b68470). 정답 기준: `construct_data/root_cause_hipster.json`(OB) · `root_cause_ts.json`(TT).
