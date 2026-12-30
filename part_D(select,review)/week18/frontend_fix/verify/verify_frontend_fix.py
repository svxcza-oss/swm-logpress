#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_frontend_fix.py — frontend return 2건 라벨 과잉 리뷰 재현 + 수정 검증.

리뷰 지적(원본 로그 대조):
  - frontend return 후보 1,409개 중 417개가 'Serving product page complete'(성공 완료)된 요청인데도
    '깨진 전이'로 라벨됨(과잉). 그중 다수는 주입 시각 이전에 끝난 정상 트래픽.
원인:
  - Nezha 패턴이 frontend return의 B를 'GetProduct start'(다운스트림 호출)로 정의 → 완료 신호가 아님.
    정상적으로 페이지를 서빙 완료(+200)한 요청도 "GetProduct 안 불렀네 → 깨짐"으로 찍힘.
수정(ob_prepare.py):
  - 성공 완료 신호 = A의 완료형('Serving product page started' → 'Serving product page complete').
  - 정답에서 ① 주입 시각 이전 줄, ② 성공 완료된 trace 를 제외.

사용:
  python3 -I verify_frontend_fix.py            # ob_out(수정본) 기준으로 검증
  (원본 로그 경로는 NEZHA 로 설정)
"""
import csv, json, glob, os

NEZHA = "/Users/mac/Nezha"
OB_OUT = "/Users/mac/Nezha/ob_out"
NS = 10**9
SUCCESS = "Serving product page complete"   # frontend 성공 완료 신호(리뷰어 기준)
CASES = [("2022-08-22_040207_frontend_return", "2022-08-22"),
         ("2022-08-23_121021_frontend_return", "2022-08-23")]


def completed_tids(date):
    """원본 로그 전체에서 성공 완료(SUCCESS)가 찍힌 trace_id."""
    s = set()
    for f in glob.glob(f"{NEZHA}/rca_data/{date}/log/*.csv"):
        with open(f, newline="") as fh:
            for row in csv.reader(fh):
                if len(row) >= 8 and SUCCESS in row[7]:   # row[5]=TraceID, row[7]=Log
                    s.add(row[5])
    return s


def check(folder, date):
    inc = json.load(open(f"{OB_OUT}/{folder}/candidates.json"))["incidents"][0]
    anchor = int(inc["incident"]["inject_timestamp"]) * NS
    cands = inc["evidence_candidates"]
    done = completed_tids(date)
    pre = sum(1 for c in cands if int(c["timestamp_ns"]) < anchor)
    comp = sum(1 for c in cands if c["trace_id"] in done)
    return len(cands), pre, comp


def main():
    ok = True
    for folder, date in CASES:
        n, pre, comp = check(folder, date)
        status = "OK" if (pre == 0 and comp == 0) else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"[{status}] {folder}: 후보 {n} | 주입前 {pre} | 성공완료 {comp}")
    print("\n검증:", "통과 — 모든 후보가 주입 이후 & 미완료(깨진 전이)" if ok
          else "실패 — 주입前/완료 후보가 남아있음")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
