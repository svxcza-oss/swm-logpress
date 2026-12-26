#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nezha_collect.py — (맥에서) nezha_deploy의 25개 case를 한 폴더로 모으고 선정근거.md + INDEX.md 생성.
OnlineBoutique(hipster) · TrainTicket(ts) 공통 처리. 숫자는 전부 deploy 파일에서 읽음.
"""
import csv, json, shutil
from pathlib import Path

# ================== config ==================
DEPLOY  = Path("/Users/mac/nezha_deploy")
REPO    = Path("/Users/mac/무제 폴더/swm-logpress")
COLLECT = "Part_B/nezha_logcause"      # 모을 폴더 (원하면 주차명으로 바꿔도 됨)
# ============================================

RC_HIPSTER = {
 "frontend": {"return": "Serving product page started_GetProduct start",
              "exception": "Placing order started_Order placed complete"},
 "checkoutservice": {"return": "Start charge card_Charge successfully",
                     "exception": "Start charge card_Charge successfully"},
 "productcatalogservice": {"return": "Query product with name_Query product successfully",
                           "exception": "Query product with name_Query product successfully"},
}
RC_TS = {
 "ts-contacts-service": {"return": "c.s.ContactsServiceImpl#31_c.s.ContactsServiceImpl#34"},
 "ts-basic-service": {"return": "f.m.s.BasicServiceImpl#405_f.m.s.BasicServiceImpl#418",
                      "exception": "f.m.s.BasicServiceImpl#100_f.m.s.BasicServiceImpl#119"},
 "ts-food-service": {"return": "f.s.FoodServiceImpl#240_f.s.FoodServiceImpl#243"},
 "ts-verification-code-service": {"return": "v.s.i.VerifyCodeServiceImpl#114_v.s.i.VerifyCodeServiceImpl#132"},
 "ts-travel-service": {"exception": "t.s.TravelServiceImpl#451_t.s.TravelServiceImpl#457"},
}


def info(incident):
    pod = incident["inject_pod"]; typ = incident["inject_type"]
    if pod.startswith("ts-"):
        svc = "-".join(pod.split("-")[:-2]); ds = "TrainTicket"; anchor = "inject_time(UTC)"
        pat = RC_TS.get(svc, {}).get(typ, "(ERROR 폴백)")
    else:
        svc = pod.split("-")[0]; ds = "OnlineBoutique"; anchor = "inject_timestamp"
        pat = RC_HIPSTER.get(svc, {}).get(typ, "?")
    return svc, ds, anchor, pat


def samples(case_dir, inc, k=6):
    proxy = case_dir / "full" / inc / "labels.proxy.csv"
    txt = case_dir / "full" / inc / "input.txt"
    if not (proxy.exists() and txt.exists()):
        return []
    ids = [int(r["line_id"]) for r in csv.DictReader(open(proxy, encoding="utf-8")) if r["is_alert"] in ("1", "True", "true")]
    lines = txt.read_text(encoding="utf-8", errors="replace").splitlines()
    return [f"[line {i}] {lines[i].strip()[:150]}" for i in ids[:k] if 0 <= i < len(lines)]


def write_md(dest, inc_name, incident, row, n_chunks, svc, ds, anchor, pat):
    typ = incident.get("inject_type", "")
    L = [f"# 선정근거 — {inc_name} ({typ}) [{ds}]", "",
         "## 1. 장애 정보", f"- 주입 시각: {incident.get('inject_time','?')}",
         f"- 주입 Pod: {incident.get('inject_pod','?')}", f"- 타입: {typ}", "",
         "## 2. 방법", f"- 앵커: {anchor} · 창: ±120초",
         f"- 정답 라인: Nezha 공식패턴 전이 깨짐(A 있고 B 없음), 전이로 0이면 명시적 ERROR/WARN 폴백",
         f"- 공식패턴: `{pat}`", "",
         "## 3. 검증된 숫자 (deploy에서 읽음)",
         f"- 후보 수: **{row.get('candidate_count','?')}**",
         f"- Trace 수: **{row.get('traces','?')}**",
         f"- full 라인: {row.get('lines','?')} · 토큰: {row.get('tokens','?')}",
         f"- 32K 청크: {n_chunks}", "",
         "## 4. 실제 정답 라인 샘플 (input.txt)"]
    s = samples(dest, inc_name)
    L += (["```"] + s + ["```"]) if s else ["- (없음)"]
    L += ["", "> 숫자·라인 전부 deploy 파일에서 읽은 값. 예상값 아님.",
          "> adservice·route·price·travel2는 자기 로그에 원인 신호가 없어 제외됨."]
    (dest / "선정근거.md").write_text("\n".join(L), encoding="utf-8")


def main():
    collect = REPO / COLLECT
    if collect.exists():
        shutil.rmtree(collect)
    collect.mkdir(parents=True)
    index = []
    for cdir in sorted(p for p in DEPLOY.iterdir() if p.is_dir()):
        fm = list(csv.DictReader(open(cdir / "full" / "manifest.csv", encoding="utf-8")))[0]
        inc_name = fm["incident"]
        incident = json.loads((cdir / "full" / inc_name / "incident.json").read_text(encoding="utf-8"))
        svc, ds, anchor, pat = info(incident)
        n_chunks = len(list((cdir / "chunks32k" / "02_chunks").rglob("chunk_*.txt")))
        dest = collect / cdir.name
        shutil.copytree(cdir, dest)
        write_md(dest, inc_name, incident, fm, n_chunks, svc, ds, anchor, pat)
        index.append((cdir.name, ds, svc, incident["inject_type"], fm.get("candidate_count"),
                      fm.get("traces"), fm.get("lines"), fm.get("tokens"), n_chunks))
        print(f"[완료] {cdir.name} ({ds}) 후보 {fm.get('candidate_count')}, trace {fm.get('traces')}, 청크 {n_chunks}")
    md = ["# Nezha 로그-원인 정제 case (통합)", "",
          "앵커: OB=inject_timestamp · TT=inject_time(UTC) / 창 ±120초 / 정답=공식패턴 전이깨짐(+ERROR 폴백)",
          "제외: adservice·route·price·travel2 (자기 로그에 원인 신호 없음), price 11:29(데이터 공백)", "",
          "| case | 데이터셋 | 서비스 | 타입 | 후보 | Trace | 라인 | 토큰 | 32K |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(index):
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {r[8]} |")
    md += ["", f"총 {len(index)}개 (OnlineBoutique 10 + TrainTicket 15)."]
    (collect / "INDEX.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n총 {len(index)}개 → {collect}")


if __name__ == "__main__":
    main()
