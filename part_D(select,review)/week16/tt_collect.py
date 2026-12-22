#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tt_collect.py — (맥에서 실행) tt_deploy의 23개 TrainTicket case를 한 폴더로 모으고
각 case 선정근거.md + INDEX.md 자동 생성. 숫자는 전부 deploy 파일에서 읽음(예상값 없음).

TrainTicket은 OnlineBoutique과 기준이 달라 폴더를 분리한다:
  - 앵커 = inject_time(UTC), 창 = ±120초 (공통규칙)
  - 정답 라인 = Nezha 공식 root_cause_ts.json 패턴 (ERROR 휴리스틱 아님)
"""
import csv, json, shutil
from pathlib import Path

# ================== config ==================
DEPLOY  = Path("/Users/mac/tt_deploy")                # tt_tokenize 산출물
REPO    = Path("/Users/mac/무제 폴더/swm-logpress")
COLLECT = "Part_B/week19_trainticket"                 # 모을 폴더 (OnlineBoutique과 분리)
# ============================================

# Nezha 공식 원인패턴 (construct_data/root_cause_ts.json 에서 복사)
ROOT_CAUSE = {
 "ts-contacts-service": {"return": "c.s.ContactsServiceImpl#31_c.s.ContactsServiceImpl#34"},
 "ts-basic-service": {"return": "f.m.s.BasicServiceImpl#405_f.m.s.BasicServiceImpl#418",
                      "exception": "f.m.s.BasicServiceImpl#100_f.m.s.BasicServiceImpl#119"},
 "ts-food-service": {"return": "f.s.FoodServiceImpl#240_f.s.FoodServiceImpl#243"},
 "ts-verification-code-service": {"return": "v.s.i.VerifyCodeServiceImpl#114_v.s.i.VerifyCodeServiceImpl#132"},
 "ts-travel-service": {"exception": "t.s.TravelServiceImpl#451_t.s.TravelServiceImpl#457"},
 "ts-travel2-service": {"exception": "t.s.TravelServiceImpl#366_t.s.TravelServiceImpl#372"},
 "ts-route-service": {"exception": "RouteController.queryByIds start_r.c.RouteController#53"},
 "ts-price-service": {"exception": "PriceController.query start_p.c.PriceController#46"},
}

COMMON_RULE = ("앵커=inject_time(UTC) · 창=±120초 · 정답 라인=Nezha 공식 "
               "root_cause_ts.json 패턴 매칭 (ERROR 휴리스틱 아님)")


def service_of(pod): return "-".join(pod.split("-")[:-2])


def sample_alert_lines(case_dir, inc, k=6):
    proxy = case_dir / "full" / inc / "labels.proxy.csv"
    inp = case_dir / "full" / inc / "input.txt"
    if not (proxy.exists() and inp.exists()): return []
    ids = [int(r["line_id"]) for r in csv.DictReader(open(proxy, encoding="utf-8")) if r["is_alert"] in ("1","True","true")]
    lines = inp.read_text(encoding="utf-8", errors="replace").splitlines()
    return [f"[line {i}] {lines[i].strip()[:150]}" for i in ids[:k] if 0 <= i < len(lines)]


def write_md(dest, inc, incident, row, n_chunks, pattern, samples):
    typ = incident.get("inject_type", "")
    L = []
    L += [f"# 선정근거 — {inc} ({typ}) [TrainTicket]", ""]
    L += ["## 1. 장애 정보 (주입)",
          f"- 주입 시각: {incident.get('inject_time','?')}",
          f"- 주입 Pod: {incident.get('inject_pod','?')}",
          f"- 장애 타입: {typ}", ""]
    L += ["## 2. 공통 규칙", f"- {COMMON_RULE}", ""]
    L += ["## 3. 정답 라인 기준 (Nezha 공식)", f"- 패턴: `{pattern}`", ""]
    L += ["## 4. 검증된 숫자 (deploy 파일에서 읽음)",
          f"- 후보(candidate) 수: **{row.get('candidate_count','?')}**",
          f"- Trace 수: **{row.get('traces','?')}**",
          f"- full 입력 라인: {row.get('lines','?')}",
          f"- full 입력 토큰: {row.get('tokens','?')}",
          f"- 창 내 라인(within_window): {row.get('within_60s','?')}",
          f"- 32K 청크 수: {n_chunks}", ""]
    L += ["## 5. 실제 정답 라인 샘플 (input.txt에서 그대로)"]
    if samples:
        L += ["```"] + samples + ["```"]
    else:
        L += ["- (없음)"]
    L += ["", "> 숫자·라인은 전부 이 case의 deploy 파일에서 읽은 값. 예상값 아님.",
          "> 기준 차이: OnlineBoutique은 ERROR 패턴, TrainTicket은 Nezha 공식 패턴(위 3번)."]
    (dest / "선정근거.md").write_text("\n".join(L), encoding="utf-8")


def main():
    collect = REPO / COLLECT
    if collect.exists(): shutil.rmtree(collect)
    collect.mkdir(parents=True)
    cases = sorted(p for p in DEPLOY.iterdir() if p.is_dir())
    index = []
    for cdir in cases:
        fm = list(csv.DictReader(open(cdir / "full" / "manifest.csv", encoding="utf-8")))[0]
        inc = fm["incident"]
        incident = json.loads((cdir / "full" / inc / "incident.json").read_text(encoding="utf-8"))
        svc = service_of(incident["inject_pod"]); typ = incident["inject_type"]
        pattern = ROOT_CAUSE.get(svc, {}).get(typ, "(패턴 없음)")
        n_chunks = len(list((cdir / "chunks32k" / "02_chunks").rglob("chunk_*.txt")))
        dest = collect / cdir.name
        shutil.copytree(cdir, dest)
        write_md(dest, inc, incident, fm, n_chunks, pattern, sample_alert_lines(cdir, inc))
        index.append((cdir.name, inc, typ, incident["inject_time"], fm.get("candidate_count"),
                      fm.get("traces"), n_chunks, fm.get("tokens"), pattern))
        print(f"[완료] {cdir.name} (후보 {fm.get('candidate_count')}, trace {fm.get('traces')}, 청크 {n_chunks})")
    md = ["# week19_trainticket — TrainTicket(1/29) 정제 case", "",
          f"공통 규칙: {COMMON_RULE}", "",
          "| case | 서비스 | 타입 | 주입시각 | 후보 | Trace | 32K청크 | 토큰 | Nezha패턴 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(index):
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | `{r[8]}` |")
    md += ["", f"총 {len(index)}개. price 11:29:03은 데이터 공백으로 제외(24개 중).",
           "OnlineBoutique(week18_nezha_add)은 ERROR 패턴, TrainTicket은 Nezha 공식 패턴."]
    (collect / "INDEX.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n총 {len(index)}개 모음 → {collect}")


if __name__ == "__main__":
    main()
