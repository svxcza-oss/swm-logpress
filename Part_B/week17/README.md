# Nezha · 2022-08-22 Exception 3건

[32K 입력 목록](chunks32k/03_labels/manifest.csv) · [단일 입력 목록](full/manifest.csv) · [Week12 후보](nezha_exception_dataset.json) · [재생성 코드](scripts/)

## Nezha 로그원인 케이스 (총 38건 · 완료 3 · 할것 35)

### 2022-08-22
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| frontend | return | 04:02:07 | | | | | | | 할것 |
| [frontend](full/frontend/) | exception | 04:18:35 | 537 | 25,972 | 812,128 | 27 | 31,014 | 42 | 완료 |
| [checkoutservice](full/checkoutservice/) | exception | 05:01:13 | 548 | 26,988 | 837,492 | 27 | 31,680 | 27 | 완료 |
| checkoutservice | return | 05:09:50 | | | | | | | 할것 |
| adservice | return | 07:44:20 | | | | | | | 할것 |
| [adservice](full/adservice/) | exception | 07:53:33 | 499 | 24,206 | 772,385 | 25 | 31,823 | 46 | 완료 |

### 2022-08-23
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| frontend | return | 12:10:21 | | | | | | | 할것 |
| frontend | exception | 12:27:23 | | | | | | | 할것 |
| checkoutservice | exception | 13:02:09 | | | | | | | 할것 |
| checkoutservice | return | 13:10:36 | | | | | | | 할것 |
| productcatalogservice | return | 14:47:40 | | | | | | | 할것 |
| productcatalogservice | exception | 15:04:28 | | | | | | | 할것 |
| adservice | return | 16:13:38 | | | | | | | 할것 |
| adservice | exception | 16:22:53 | | | | | | | 할것 |

### 2023-01-29
| 주입 서비스 | 타입 | 시각 UTC | Trace | 로그 | 전체 토큰 | 32K 개수 | 최대 토큰 | 후보 | 상태 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| ts-contacts-service | return | 08:43:04 | | | | | | | 할것 |
| ts-contacts-service | return | 08:52:06 | | | | | | | 할것 |
| ts-contacts-service | return | 08:58:16 | | | | | | | 할것 |
| ts-basic-service | return | 09:03:53 | | | | | | | 할것 |
| ts-basic-service | return | 09:12:56 | | | | | | | 할것 |
| ts-basic-service | return | 09:21:39 | | | | | | | 할것 |
| ts-basic-service | exception | 09:25:39 | | | | | | | 할것 |
| ts-food-service | return | 09:30:09 | | | | | | | 할것 |
| ts-food-service | return | 09:34:19 | | | | | | | 할것 |
| ts-verification-code-service | return | 09:42:26 | | | | | | | 할것 |
| ts-verification-code-service | return | 09:49:34 | | | | | | | 할것 |
| ts-verification-code-service | return | 09:58:04 | | | | | | | 할것 |
| ts-travel-service | exception | 10:04:34 | | | | | | | 할것 |
| ts-travel-service | exception | 10:12:48 | | | | | | | 할것 |
| ts-travel-service | exception | 10:20:10 | | | | | | | 할것 |
| ts-travel2-service | exception | 10:26:20 | | | | | | | 할것 |
| ts-travel2-service | exception | 10:45:10 | | | | | | | 할것 |
| ts-travel2-service | exception | 10:50:16 | | | | | | | 할것 |
| ts-route-service | exception | 10:56:45 | | | | | | | 할것 |
| ts-route-service | exception | 11:04:05 | | | | | | | 할것 |
| ts-route-service | exception | 11:13:56 | | | | | | | 할것 |
| ts-price-service | exception | 11:19:59 | | | | | | | 할것 |
| ts-price-service | exception | 11:29:03 | | | | | | | 할것 |
| ts-price-service | exception | 11:36:06 | | | | | | | 할것 |

> 1/30은 전부 metric(network·cpu) 고장이라 로그원인 0개 → 제외.
## 입력 선택

- **32K** · [첫 입력](chunks32k/02_chunks/frontend/chunk_000.txt)과 [평가 CSV](chunks32k/03_labels/frontend/chunk_000.proxy.csv)를 예로 볼 수 있다. manifest의 input과 proxy는 chunks32k를 기준으로 해석한다. 같은 Trace가 두 파일로 나뉘지 않는다. 각 파일 안에서는 시간순이며 파일 사이의 Attention은 공유하지 않는다.
- **장애별 단일 입력** · full 아래 각 서비스의 input.txt는 나노초 기준 전체 시간순이다. 동시에 진행된 요청이 있어 32K 파일을 이어 붙이면 순서가 달라진다. 단일 입력의 모델 실행 가능성은 미검증이다.
- 모델에는 TXT만 제공한다. 32K의 line_id는 전체 79개 파일에 걸쳐 연속이다. TXT 행 번호는 line_id − start_line_id + 1이다. 단일 입력은 사건마다 0부터 다시 센다. 두 버전의 대응 키는 사건명과 original_index이며 32K 매핑은 03_labels의 각 사건 폴더에 있다.

## 정제 규칙

[원본 Nezha](https://github.com/IntelligentDDS/Nezha/tree/d8140101fdb4e7dfb60d3ef9f64706f382b68470)에서 주입 시각이 속한 분과 이어지는 두 분의 CSV를 읽었다. 주입 후 60초 이내에 한 번이라도 기록된 Trace의 행을 세 파일 범위에서 모두 복원했다. 경계 밖 행은 각각 72, 173, 6개다. 세 파일 밖의 기록까지 보장하지 않는다.

8개 필드가 전부 같은 중복 수집 이벤트만 합치고 반복 메시지는 유지했다. 레벨이나 후보 라벨을 입력 선정에 쓰지 않았다. 모델 입력은 상대 시간, 서비스, Trace 별칭, 심각도, 메시지 순이다. Qwen2.5-7B-Instruct 토크나이저로 특수 토큰 없이 계산했다. Trace 시작 순서를 유지하고 파일 수를 최소화한 뒤 길이가 고르게 나뉘도록 구성했다.

## 라벨 해석

is_alert=1은 Week12에서 선정한 증거 후보다. 0은 미선정이며 정상 판정을 뜻하지 않는다. adservice 후보 47건 중 중복 수집 1건을 합쳤다. 후보가 없는 26개 청크의 보존율은 N/A다. 사건별로 보존한 후보 수 합을 전체 후보 수로 나눈다. 공식 RCA 정확도와 구분한다.

## 재생성

이 디렉터리에서 Python 3.11과 tokenizers, huggingface_hub를 사용한다. 원본 저장소 기본 경로는 ~/projects/Nezha다. 이전 결과와 충돌하지 않도록 새 출력 폴더를 만든다.

```bash
set -e
R=$(mktemp -d)
python scripts/01_split_traces.py --case all --output "$R"
python scripts/02_pack_chunks.py --case all --output "$R"
python scripts/03_make_labels.py --case all --output "$R" --candidates nezha_exception_dataset.json
python scripts/build_full.py --compare "$R/all" --output "$R/full" --candidates nezha_exception_dataset.json
python scripts/verify.py
```

마지막 명령은 저장소에 배포한 파일을 검증한다. 원본 CSV, 중간 Trace별 CSV, 모델 캐시는 배포하지 않는다.
