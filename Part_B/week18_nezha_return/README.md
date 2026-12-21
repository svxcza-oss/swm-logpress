# Nezha 추가 사례 — frontend return (2022-08-22 04:02:07)

week17과 동일 규격으로 추가한 1건.

| 항목 | 값 |
|---|---|
| 사건 ID | frontend_return |
| 주입 | 2022-08-22 04:02:07 · frontend · return |
| Trace / 로그 | 543 / 16,577 |
| 32K 청크 / 최대 토큰 | 16 / 31,330 |
| full 토큰 | 480,728 |
| 후보(is_alert=1) | 464 (Trace 232 × 2) |
| 후보 근거 | /product/ 요청의 "Product id not specified" + "Request error" |

- 후보 JSON: `candidates/frontend_return_candidates.json` (미검증 증거 후보)
- 검증: verify_return 통과 (SHA256·재토큰화·행수·ID연속성·32K↔full 라벨 일치)
- 원본 CSV·중간 Trace·모델 캐시는 커밋 제외.
