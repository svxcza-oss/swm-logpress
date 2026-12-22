# week19_trainticket — TrainTicket(1/29) 정제 case

공통 규칙: 앵커=inject_time(UTC) · 창=±120초 · 정답 라인=Nezha 공식 root_cause_ts.json 패턴 매칭 (ERROR 휴리스틱 아님)

| case | 서비스 | 타입 | 주입시각 | 후보 | Trace | 32K청크 | 토큰 | Nezha패턴 |
|---|---|---|---|---|---|---|---|---|
| 2023-01-29_084304_contacts_return | contacts | return | 2023-01-29 08:43:04 | 29 | 24 | 1 | 4324 | `c.s.ContactsServiceImpl#31_c.s.ContactsServiceImpl#34` |
| 2023-01-29_085206_contacts_return | contacts | return | 2023-01-29 08:52:06 | 33 | 27 | 1 | 4902 | `c.s.ContactsServiceImpl#31_c.s.ContactsServiceImpl#34` |
| 2023-01-29_085816_contacts_return | contacts | return | 2023-01-29 08:58:16 | 24 | 24 | 1 | 4356 | `c.s.ContactsServiceImpl#31_c.s.ContactsServiceImpl#34` |
| 2023-01-29_090353_basic_return | basic | return | 2023-01-29 09:03:53 | 100 | 91 | 6 | 176023 | `f.m.s.BasicServiceImpl#405_f.m.s.BasicServiceImpl#418` |
| 2023-01-29_091256_basic_return | basic | return | 2023-01-29 09:12:56 | 112 | 97 | 7 | 188086 | `f.m.s.BasicServiceImpl#405_f.m.s.BasicServiceImpl#418` |
| 2023-01-29_092139_basic_return | basic | return | 2023-01-29 09:21:39 | 77 | 110 | 7 | 199406 | `f.m.s.BasicServiceImpl#405_f.m.s.BasicServiceImpl#418` |
| 2023-01-29_092539_basic_exception | basic | exception | 2023-01-29 09:25:39 | 52 | 96 | 6 | 181600 | `f.m.s.BasicServiceImpl#100_f.m.s.BasicServiceImpl#119` |
| 2023-01-29_093009_food_return | food | return | 2023-01-29 09:30:09 | 5 | 19 | 1 | 3450 | `f.s.FoodServiceImpl#240_f.s.FoodServiceImpl#243` |
| 2023-01-29_093419_food_return | food | return | 2023-01-29 09:34:19 | 7 | 9 | 1 | 1948 | `f.s.FoodServiceImpl#240_f.s.FoodServiceImpl#243` |
| 2023-01-29_094226_verification-code_return | verification-code | return | 2023-01-29 09:42:26 | 15 | 10 | 1 | 1223 | `v.s.i.VerifyCodeServiceImpl#114_v.s.i.VerifyCodeServiceImpl#132` |
| 2023-01-29_094934_verification-code_return | verification-code | return | 2023-01-29 09:49:34 | 22 | 18 | 1 | 2258 | `v.s.i.VerifyCodeServiceImpl#114_v.s.i.VerifyCodeServiceImpl#132` |
| 2023-01-29_095804_verification-code_return | verification-code | return | 2023-01-29 09:58:04 | 16 | 16 | 1 | 2020 | `v.s.i.VerifyCodeServiceImpl#114_v.s.i.VerifyCodeServiceImpl#132` |
| 2023-01-29_100434_travel_exception | travel | exception | 2023-01-29 10:04:34 | 85 | 54 | 3 | 64048 | `t.s.TravelServiceImpl#451_t.s.TravelServiceImpl#457` |
| 2023-01-29_101248_travel_exception | travel | exception | 2023-01-29 10:12:48 | 127 | 69 | 3 | 86834 | `t.s.TravelServiceImpl#451_t.s.TravelServiceImpl#457` |
| 2023-01-29_102010_travel_exception | travel | exception | 2023-01-29 10:20:10 | 19 | 28 | 1 | 31937 | `t.s.TravelServiceImpl#451_t.s.TravelServiceImpl#457` |
| 2023-01-29_102620_travel2_exception | travel2 | exception | 2023-01-29 10:26:20 | 69 | 45 | 2 | 50101 | `t.s.TravelServiceImpl#366_t.s.TravelServiceImpl#372` |
| 2023-01-29_104510_travel2_exception | travel2 | exception | 2023-01-29 10:45:10 | 53 | 53 | 2 | 56920 | `t.s.TravelServiceImpl#366_t.s.TravelServiceImpl#372` |
| 2023-01-29_105016_travel2_exception | travel2 | exception | 2023-01-29 10:50:16 | 51 | 51 | 2 | 51323 | `t.s.TravelServiceImpl#366_t.s.TravelServiceImpl#372` |
| 2023-01-29_105645_route_exception | route | exception | 2023-01-29 10:56:45 | 29 | 65 | 1 | 9050 | `RouteController.queryByIds start_r.c.RouteController#53` |
| 2023-01-29_110405_route_exception | route | exception | 2023-01-29 11:04:05 | 8 | 36 | 1 | 4354 | `RouteController.queryByIds start_r.c.RouteController#53` |
| 2023-01-29_111356_route_exception | route | exception | 2023-01-29 11:13:56 | 19 | 55 | 1 | 7783 | `RouteController.queryByIds start_r.c.RouteController#53` |
| 2023-01-29_111959_price_exception | price | exception | 2023-01-29 11:19:59 | 54 | 84 | 1 | 13022 | `PriceController.query start_p.c.PriceController#46` |
| 2023-01-29_113606_price_exception | price | exception | 2023-01-29 11:36:06 | 27 | 43 | 1 | 6951 | `PriceController.query start_p.c.PriceController#46` |

총 23개. price 11:29:03은 데이터 공백으로 제외(24개 중).
OnlineBoutique(week18_nezha_add)은 ERROR 패턴, TrainTicket은 Nezha 공식 패턴.