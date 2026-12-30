# frontend return 2건 라벨 수정 번들

## 무엇을 고쳤나
frontend return의 Nezha 패턴 B가 'GetProduct start'(다운스트림 호출)라, 정상 완료된 요청도
'깨진 전이'로 과잉 라벨됨. 성공 완료 신호를 A의 완료형('Serving product page complete')으로
바로잡고, 정답에서 ① 주입 시각 이전 줄 ② 성공 완료된 trace 를 제외.

- 2022-08-22 frontend return: 후보 711 → 503
- 2022-08-23 frontend return: 후보 698 → 489
- 나머지 8개 OB 케이스: 변동 없음 (패턴 B가 원래 완료 신호라 문제 없음)

## 파일
- pipeline/ob_prepare.py   : 수정된 정식 코드 (완료 필터 포함)
- verify/verify_frontend_fix.py : 리뷰 재현 + 수정 검증 (주입前/완료 후보 0 확인)
- prep_fixed/<2 케이스>     : 수정된 prep 출력 (trace + candidates.json)

## 맥에서 할 일 (deploy 재생성)
입력(input.txt)은 ±120초 그대로라 토큰 수·청크는 그대로고, 라벨만 바뀐다.
1. prep_fixed/ 의 두 폴더를 기존 prep 위치(ob_out 또는 nezha_prep)에 덮어쓴다.
2. 두 케이스에 대해 tt_tokenize.py 재실행 → 새 deploy(full + chunks + 라벨) 생성.
3. 새 deploy의 두 케이스 폴더로 Part_B/nezha_logcause 의 해당 폴더를 교체.
4. README_nezha.md(후보 503/489로 갱신본) 반영 후 커밋·푸시.
