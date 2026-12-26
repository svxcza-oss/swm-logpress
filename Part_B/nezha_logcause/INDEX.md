# Nezha 로그-원인 정제 case (통합)

앵커: OB=inject_timestamp · TT=inject_time(UTC) / 창 ±120초 / 정답=공식패턴 전이깨짐(+ERROR 폴백)
제외: adservice·route·price·travel2 (자기 로그에 원인 신호 없음), price 11:29(데이터 공백)

| case | 데이터셋 | 서비스 | 타입 | 후보 | Trace | 라인 | 토큰 | 32K |
|---|---|---|---|---|---|---|---|---|
| 2022-08-22_040207_frontend_return | OnlineBoutique | frontend | return | 711 | 1509 | 7289 | 121480 | 4 |
| 2022-08-22_041835_frontend_exception | OnlineBoutique | frontend | exception | 38 | 1567 | 8100 | 134331 | 5 |
| 2022-08-22_050113_checkoutservice_exception | OnlineBoutique | checkoutservice | exception | 46 | 58 | 1378 | 67135 | 3 |
| 2022-08-22_050950_checkoutservice_return | OnlineBoutique | checkoutservice | return | 25 | 61 | 1482 | 68203 | 3 |
| 2022-08-23_121021_frontend_return | OnlineBoutique | frontend | return | 698 | 1497 | 7231 | 120613 | 4 |
| 2022-08-23_122723_frontend_exception | OnlineBoutique | frontend | exception | 33 | 1483 | 7671 | 126737 | 4 |
| 2022-08-23_130209_checkoutservice_exception | OnlineBoutique | checkoutservice | exception | 36 | 52 | 1218 | 57736 | 2 |
| 2022-08-23_131036_checkoutservice_return | OnlineBoutique | checkoutservice | return | 32 | 48 | 1150 | 55238 | 2 |
| 2022-08-23_144740_productcatalogservice_return | OnlineBoutique | productcatalogservice | return | 715 | 1416 | 18486 | 811766 | 26 |
| 2022-08-23_150428_productcatalogservice_exception | OnlineBoutique | productcatalogservice | exception | 768 | 1403 | 16458 | 725368 | 24 |
| 2023-01-29_084304_contacts_return | TrainTicket | ts-contacts-service | return | 19 | 24 | 96 | 4324 | 1 |
| 2023-01-29_085206_contacts_return | TrainTicket | ts-contacts-service | return | 21 | 27 | 108 | 4902 | 1 |
| 2023-01-29_085816_contacts_return | TrainTicket | ts-contacts-service | return | 24 | 24 | 96 | 4356 | 1 |
| 2023-01-29_090353_basic_return | TrainTicket | ts-basic-service | return | 36 | 91 | 1096 | 176023 | 6 |
| 2023-01-29_091256_basic_return | TrainTicket | ts-basic-service | return | 54 | 97 | 1000 | 188086 | 7 |
| 2023-01-29_092139_basic_return | TrainTicket | ts-basic-service | return | 77 | 110 | 1064 | 199406 | 7 |
| 2023-01-29_092539_basic_exception | TrainTicket | ts-basic-service | exception | 8 | 96 | 960 | 181600 | 6 |
| 2023-01-29_093009_food_return | TrainTicket | ts-food-service | return | 5 | 19 | 69 | 3450 | 1 |
| 2023-01-29_093419_food_return | TrainTicket | ts-food-service | return | 7 | 9 | 43 | 1948 | 1 |
| 2023-01-29_094226_verification-code_return | TrainTicket | ts-verification-code-service | return | 5 | 10 | 40 | 1223 | 1 |
| 2023-01-29_094934_verification-code_return | TrainTicket | ts-verification-code-service | return | 14 | 18 | 72 | 2258 | 1 |
| 2023-01-29_095804_verification-code_return | TrainTicket | ts-verification-code-service | return | 16 | 16 | 64 | 2020 | 1 |
| 2023-01-29_100434_travel_exception | TrainTicket | ts-travel-service | exception | 25 | 54 | 539 | 64048 | 3 |
| 2023-01-29_101248_travel_exception | TrainTicket | ts-travel-service | exception | 47 | 69 | 758 | 86834 | 3 |
| 2023-01-29_102010_travel_exception | TrainTicket | ts-travel-service | exception | 19 | 28 | 222 | 31937 | 1 |

총 25개 (OnlineBoutique 10 + TrainTicket 15).