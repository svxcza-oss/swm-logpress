# Nezha 로그-원인 데이터셋 (RCA 압축 실험용)

마이크로서비스에 장애를 주입하고, 그 **원인이 로그에 드러나는 사건**만 모아 정제한 데이터셋이다.
각 사건마다 ① 장애 구간의 전체 로그(모델 입력)와 ② 어느 줄이 원인 증거인지(정답 라벨)를 함께 둔다.

**총 38건 · 완료 32 · 할것 2 · 보류 3 · 제외 1**
(1/30은 전부 metric(cpu·network) 고장이라 로그-원인 0건 → 제외)

---

## 어떻게 읽나

각 사건 폴더(예: `Part_B/week18_nezha_add/2022-08-23_121021_frontend_return/`)는 이렇게 생겼다:

```
full/<서비스>/input.txt        ← ★ 정제된 전체 로그. 이 txt를 모델 입력으로 읽는다
full/<서비스>/labels.proxy.csv ← 각 줄의 정답 라벨 (is_alert=1 = 원인 증거 후보)
full/<서비스>/line_map.csv     ← 줄 ↔ 원본 로그 매핑
full/<서비스>/incident.json    ← 주입 장애 정보
full/manifest.csv              ← 이 사건 요약 (줄·토큰·후보 수)
chunks32k/02_chunks/<서비스>/chunk_000.txt ...  ← 32K 토큰 단위로 자른 입력 (조각마다 모델 1회)
chunks32k/03_labels/<서비스>/chunk_000.proxy.csv ... ← 32K 각 조각의 정답 라벨
선정근거.md                    ← (TrainTicket) 이 사건을 왜·어떻게 골랐는지
```

- **모델에 넣는 건 `.txt`뿐이다.** `.csv`는 정답 라벨·매핑·요약이다.
- 입력 한 줄 형식: `상대시간 서비스 Trace별칭 레벨 메시지`.
- **단일 입력**(`full/.../input.txt`)은 사건 전체를 시간순으로 한 덩어리로, **32K 입력**(`chunks32k/02_chunks/`)은 32K 토큰 한도로 나눈 조각들. 같은 Trace는 두 조각으로 쪼개지 않는다.

---

## 사건 목록

### 2022-08-22 (OnlineBoutique)
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [frontend](Part_B/week18_nezha_add/2022-08-22_040207_frontend_return) | return | 04:02:07 | 543 | 16,577 | 480,728 | 16 | 31,330 | 464 | 완료 |
| [frontend](Part_B/week17/full/frontend) | exception | 04:18:35 | 537 | 25,972 | 812,128 | 27 | 31,014 | 42 | 완료 |
| [checkoutservice](Part_B/week17/full/checkoutservice) | exception | 05:01:13 | 548 | 26,988 | 837,492 | 27 | 31,680 | 27 | 완료 |
| [checkoutservice](Part_B/week18_nezha_add/2022-08-22_050950_checkoutservice_return) | return | 05:09:50 | 504 | 24,858 | 772,361 | 25 | 31,861 | 12 | 완료 |
| adservice | return | 07:44:20 |  |  |  |  |  |  | 보류 |
| [adservice](Part_B/week17/full/adservice) | exception | 07:53:33 | 499 | 24,206 | 772,385 | 25 | 31,823 | 46 | 완료 |

### 2022-08-23 (OnlineBoutique)
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [frontend](Part_B/week18_nezha_add/2022-08-23_121021_frontend_return) | return | 12:10:21 | 522 | 14,785 | 422,629 | 14 | 31,365 | 486 | 완료 |
| [frontend](Part_B/week18_nezha_add/2022-08-23_122723_frontend_exception) | exception | 12:27:23 | 519 | 24,989 | 773,189 | 25 | 31,939 | 36 | 완료 |
| [checkoutservice](Part_B/week18_nezha_add/2022-08-23_130209_checkoutservice_exception) | exception | 13:02:09 | 505 | 24,678 | 756,398 | 25 | 31,310 | 19 | 완료 |
| [checkoutservice](Part_B/week18_nezha_add/2022-08-23_131036_checkoutservice_return) | return | 13:10:36 | 505 | 25,027 | 767,477 | 25 | 31,927 | 18 | 완료 |
| productcatalogservice | return | 14:47:40 |  |  |  |  |  |  | 할것 |
| productcatalogservice | exception | 15:04:28 |  |  |  |  |  |  | 할것 |
| adservice | return | 16:13:38 |  |  |  |  |  |  | 보류 |
| adservice | exception | 16:22:53 |  |  |  |  |  |  | 보류 |

### 2023-01-29 (TrainTicket)
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [ts-contacts-service](Part_B/week17_trainticket/2023-01-29_084304_contacts_return) | return | 08:43:04 | 24 | 96 | 4,324 | 1 | 4,324 | 29 | 완료 |
| [ts-contacts-service](Part_B/week17_trainticket/2023-01-29_085206_contacts_return) | return | 08:52:06 | 27 | 108 | 4,902 | 1 | 4,902 | 33 | 완료 |
| [ts-contacts-service](Part_B/week17_trainticket/2023-01-29_085816_contacts_return) | return | 08:58:16 | 24 | 96 | 4,356 | 1 | 4,356 | 24 | 완료 |
| [ts-basic-service](Part_B/week17_trainticket/2023-01-29_090353_basic_return) | return | 09:03:53 | 91 | 1,096 | 176,023 | 6 |  | 100 | 완료 |
| [ts-basic-service](Part_B/week17_trainticket/2023-01-29_091256_basic_return) | return | 09:12:56 | 97 | 1,000 | 188,086 | 7 |  | 112 | 완료 |
| [ts-basic-service](Part_B/week17_trainticket/2023-01-29_092139_basic_return) | return | 09:21:39 | 110 | 1,064 | 199,406 | 7 |  | 77 | 완료 |
| [ts-basic-service](Part_B/week17_trainticket/2023-01-29_092539_basic_exception) | exception | 09:25:39 | 96 | 960 | 181,600 | 6 |  | 52 | 완료 |
| [ts-food-service](Part_B/week17_trainticket/2023-01-29_093009_food_return) | return | 09:30:09 | 19 | 69 | 3,450 | 1 | 3,450 | 5 | 완료 |
| [ts-food-service](Part_B/week17_trainticket/2023-01-29_093419_food_return) | return | 09:34:19 | 9 | 43 | 1,948 | 1 | 1,948 | 7 | 완료 |
| [ts-verification-code-service](Part_B/week17_trainticket/2023-01-29_094226_verification-code_return) | return | 09:42:26 | 10 | 40 | 1,223 | 1 | 1,223 | 15 | 완료 |
| [ts-verification-code-service](Part_B/week17_trainticket/2023-01-29_094934_verification-code_return) | return | 09:49:34 | 18 | 72 | 2,258 | 1 | 2,258 | 22 | 완료 |
| [ts-verification-code-service](Part_B/week17_trainticket/2023-01-29_095804_verification-code_return) | return | 09:58:04 | 16 | 64 | 2,020 | 1 | 2,020 | 16 | 완료 |
| [ts-travel-service](Part_B/week17_trainticket/2023-01-29_100434_travel_exception) | exception | 10:04:34 | 54 | 539 | 64,048 | 3 |  | 85 | 완료 |
| [ts-travel-service](Part_B/week17_trainticket/2023-01-29_101248_travel_exception) | exception | 10:12:48 | 69 | 758 | 86,834 | 3 |  | 127 | 완료 |
| [ts-travel-service](Part_B/week17_trainticket/2023-01-29_102010_travel_exception) | exception | 10:20:10 | 28 | 222 | 31,937 | 1 | 31,937 | 19 | 완료 |
| [ts-travel2-service](Part_B/week17_trainticket/2023-01-29_102620_travel2_exception) | exception | 10:26:20 | 45 | 331 | 50,101 | 2 |  | 69 | 완료 |
| [ts-travel2-service](Part_B/week17_trainticket/2023-01-29_104510_travel2_exception) | exception | 10:45:10 | 53 | 361 | 56,920 | 2 |  | 53 | 완료 |
| [ts-travel2-service](Part_B/week17_trainticket/2023-01-29_105016_travel2_exception) | exception | 10:50:16 | 51 | 343 | 51,323 | 2 |  | 51 | 완료 |
| [ts-route-service](Part_B/week17_trainticket/2023-01-29_105645_route_exception) | exception | 10:56:45 | 65 | 80 | 9,050 | 1 | 9,050 | 29 | 완료 |
| [ts-route-service](Part_B/week17_trainticket/2023-01-29_110405_route_exception) | exception | 11:04:05 | 36 | 51 | 4,354 | 1 | 4,354 | 8 | 완료 |
| [ts-route-service](Part_B/week17_trainticket/2023-01-29_111356_route_exception) | exception | 11:13:56 | 55 | 81 | 7,783 | 1 | 7,783 | 19 | 완료 |
| [ts-price-service](Part_B/week17_trainticket/2023-01-29_111959_price_exception) | exception | 11:19:59 | 84 | 162 | 13,022 | 1 | 13,022 | 54 | 완료 |
| ts-price-service | exception | 11:29:03 | | | | | | | 제외 |
| [ts-price-service](Part_B/week17_trainticket/2023-01-29_113606_price_exception) | exception | 11:36:06 | 43 | 89 | 6,951 | 1 | 6,951 | 27 | 완료 |

> TrainTicket 최대 토큰: 단일 청크 사건은 전체 토큰과 같다. 다청크 사건은 각 사건 `chunks32k/03_labels/<서비스>/manifest.csv` 참조.

---

## 정제 규칙

**공통** — [원본 Nezha](https://github.com/IntelligentDDS/Nezha/tree/d8140101fdb4e7dfb60d3ef9f64706f382b68470)에서 주입 시각이 속한 분과 이어지는 분들의 CSV를 읽는다. 주입 pod의 Trace만 보고, 장애 구간에 걸린 Trace의 줄을 복원한다. Qwen2.5-7B-Instruct 토크나이저로 특수 토큰 없이 토큰을 센다. 레벨은 입력 선정에 쓰지 않는다.

**OnlineBoutique (2022-08-22·23)**
- 시간 창: 주입 시각 기준 **이후 60초**.
- 정답 라인: 로그의 `severity`(error/warning) + 서비스별 실패 메시지 패턴.

**TrainTicket (2023-01-29) — 다르게 한 부분**
TrainTicket은 로그 형식·시간 체계가 달라 규칙을 바꿨다 (근거는 `claude/TrainTicket_정제기준_결정.md`):
1. **시간 앵커 = `inject_time` 글자를 UTC로.** fault_list의 `inject_timestamp`가 실제 로그와 **8시간(중국 시차) 어긋나고** 일부 값이 중복(09:03/09:12 동일)이라 신뢰 불가 → 사람이 읽는 시각 문자열을 기준으로 삼는다.
2. **시간 창 = 앵커 ±120초.** TrainTicket은 에러가 주입 시각보다 ~1분 먼저 뜨기도 하고, 주입 간격이 4분 이상이라 ±120초면 한 사건만 깔끔히 담긴다.
3. **정답 라인 = Nezha 공식 `construct_data/root_cause_ts.json` 패턴(class#줄) 매칭.** 레벨 기반 ERROR 휴리스틱을 쓰지 않는다 → route·price처럼 **INFO 로그가 원인**인 사건도 같은 기준으로 포함되고, "ERROR 있는 사건만 고르는" 편향이 없다.
4. **제외:** price 11:29:03은 해당 구간 데이터 공백(로그 6줄, 공식 패턴 미출현)으로 정답 라인을 정의할 수 없어 제외.

**라벨 해석** — `is_alert=1`은 원인 증거 후보, `0`은 미선정(정상 판정이 아님). 보존율은 사건별로 보존한 후보 수 ÷ 전체 후보 수이며, 공식 RCA 정확도와는 구분한다.
