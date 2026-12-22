#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finalize.py  — 네자 정제 결과를 한 폴더로 모으고, 각 case 선정근거 MD를 자동 생성한다.

하는 일 (한 번 실행):
  1) OUT 폴더들을 찾는다 (아래 OUT_DIRS / OUT_GLOB)
  2) 각 OUT 안의 full/manifest.csv · incident.json 을 읽어 '검증된 숫자'만 뽑는다
  3) REPO/<COLLECT>/<case폴더>/ 로 통째로 복사한다
  4) 그 안에 선정근거.md 를 쓴다 (숫자 + 실제 알럿 라인 샘플, 전부 디스크에서 읽은 값)
  5) 맨 위에 INDEX.md (전체 요약)를 쓴다

지어내는 값 없음. 전부 OUT 폴더 파일에서 읽은 값만 들어간다.
"""

import csv, json, re, shutil, sys
from glob import glob
from pathlib import Path

# ===================== 여기만 확인/수정 =====================
REPO     = "/Users/mac/무제 폴더/swm-logpress"          # 저장소 루트
COLLECT  = "Part_B/week18_nezha_add"                     # 모을 폴더 (REPO 기준 상대경로)

# OUT 폴더들: 자동으로 긁을 패턴 + 직접 적을 경로. 둘 다 써도 됨.
OUT_GLOB = ["/Users/mac/nezha_out_*"]                    # 패턴 (없으면 [])
OUT_DIRS = [                                             # 추가로 직접 넣을 경로 (없으면 [])
   "/Users/mac/nezha_return_out/deploy",
    # "/Users/mac/어디/nezha_out_frontend_ret_0822",
]
# ==========================================================

# (선택) case별 사람이 판단한 '왜 이 패턴을 골랐나' 한 줄 메모.
# 키 = (서비스, 타입)  — 날짜 무관하게 같은 패턴이면 재사용됨. 없으면 숫자만 들어감.
NOTES = {
    ("frontend", "return"):
        '정상 product 요청이 "Product id not specified" + "Request error"(product id not specified)로 바뀜. 경로 /product/.',
    ("frontend", "exception"):
        '주문 흐름이 "Failed to complete the order" + "Request error"로 실패. 경로 /cart/checkout.',
    ("checkoutservice", "return"):
        '결제 단계에서 "Could not charge the card: charge card error."가 Trace마다 1건씩 발생.',
    ("checkoutservice", "exception"):
        '결제/주문 단계 예외. 실제 알럿 라인은 아래 샘플 참조.',
    ("productcatalogservice", "return"):
        '상품 조회 단계 return 장애. 실제 알럿 라인은 아래 샘플 참조.',
    ("productcatalogservice", "exception"):
        '상품 조회 단계 예외. 실제 알럿 라인은 아래 샘플 참조.',
}


def read_manifest(out: Path):
    """full/manifest.csv 의 각 incident 행을 dict 리스트로."""
    mpath = out / "full" / "manifest.csv"
    if not mpath.exists():
        return None
    with open(mpath, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_incident_meta(out: Path, incident: str):
    p = out / "full" / incident / "incident.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def find_chunk_txts(out: Path):
    """deploy(chunks32k) / 생짜(chunks_work) 둘 다에서 청크 txt를 찾는다. full/ 밑은 제외."""
    res = []
    for p in out.rglob("chunk_*.txt"):
        s = str(p)
        if f"{out}/full/" in s + "/":
            continue
        res.append(p)
    return sorted(res)


def find_label_proxies(out: Path):
    """32K 라벨 proxy (03_labels 밑에 있는 것만). full/ 의 labels.proxy.csv 는 제외."""
    return sorted(p for p in out.rglob("*.proxy.csv") if "03_labels" in str(p))


def count_alerts(proxies):
    n = 0
    for p in proxies:
        with open(p, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if str(row.get("is_alert")) in ("1", "True", "true"):
                    n += 1
    return n


def normalize_copy(out: Path, dest: Path, incident: str):
    """OUT에서 깨끗한 것만 골라 통일된 deploy 형식으로 dest에 복사. 중간 산출물 제외."""
    dest.mkdir(parents=True, exist_ok=True)
    # 1) full/ (실제 데이터셋) 통째로
    src_full = out / "full"
    if src_full.exists():
        shutil.copytree(src_full, dest / "full", dirs_exist_ok=True)
    # 2) 32K 청크 → chunks32k/02_chunks/<incident>/
    chunk_dst = dest / "chunks32k" / "02_chunks" / incident
    chunk_dst.mkdir(parents=True, exist_ok=True)
    chunks = find_chunk_txts(out)
    for p in chunks:
        shutil.copy2(p, chunk_dst / p.name)
    # 3) 32K 라벨 → chunks32k/03_labels/<incident>/ (+ manifest/line_map 있으면)
    label_dst = dest / "chunks32k" / "03_labels" / incident
    label_dst.mkdir(parents=True, exist_ok=True)
    proxies = find_label_proxies(out)
    for p in proxies:
        shutil.copy2(p, label_dst / p.name)
    for extra in ("manifest.csv", "line_map.csv"):
        for src in out.rglob(extra):
            if "03_labels" in str(src):
                shutil.copy2(src, label_dst / extra)
                break
    # 4) scripts / README / dataset json (있으면)
    for name in ("scripts",):
        if (out / name).exists():
            shutil.copytree(out / name, dest / name, dirs_exist_ok=True)
    for name in ("nezha_exception_dataset.json", "README.md"):
        if (out / name).exists():
            shutil.copy2(out / name, dest / name)
    return len(chunks), count_alerts(proxies)


def sample_alert_lines(out: Path, incident: str, k: int = 6):
    """full/<incident>/labels.proxy.csv 에서 is_alert=1 인 line_id 를 찾아 input.txt 의 실제 줄을 반환."""
    proxy = out / "full" / incident / "labels.proxy.csv"
    inp   = out / "full" / incident / "input.txt"
    if not (proxy.exists() and inp.exists()):
        return []
    alert_ids = []
    with open(proxy, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("is_alert")) in ("1", "True", "true"):
                try:
                    alert_ids.append(int(row["line_id"]))
                except (ValueError, KeyError):
                    pass
    if not alert_ids:
        return []
    lines = inp.read_text(encoding="utf-8", errors="replace").splitlines()
    out_lines = []
    for lid in alert_ids[:k]:
        if 0 <= lid < len(lines):
            txt = lines[lid].strip()
            out_lines.append(f"[line {lid}] {txt[:160]}")
    return out_lines


def case_folder_name(meta: dict, incident: str):
    """2022-08-23_121021_frontend_return 형태."""
    t = meta.get("inject_time", "")        # "2022-08-23 12:10:21"
    typ = meta.get("inject_type", "")
    m = re.match(r"(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):(\d{2})", t)
    if m:
        date = m.group(1)
        hhmmss = m.group(2) + m.group(3) + m.group(4)
    else:
        date, hhmmss = "unknown", "000000"
    inc = incident
    if typ and inc.endswith("_" + typ):   # incident명에 이미 타입이 붙어있으면 중복 방지
        inc = inc[: -(len(typ) + 1)]
    return f"{date}_{hhmmss}_{inc}_{typ}"


def write_md(dest: Path, meta, row, n_chunks, label_sum, samples):
    incident = row["incident"]
    typ = meta.get("inject_type", "")
    note = NOTES.get((incident, typ), "실제 알럿 라인은 아래 샘플 참조.")
    lines = []
    lines.append(f"# 선정근거 — {incident} ({typ})")
    lines.append("")
    lines.append("## 1. 장애 정보 (주입)")
    lines.append(f"- 주입 시각: {meta.get('inject_time','?')}")
    lines.append(f"- 주입 Pod: {meta.get('inject_pod','?')}")
    lines.append(f"- 장애 타입: {typ}")
    lines.append("")
    lines.append("## 2. 선정 근거 (패턴)")
    lines.append(f"- {note}")
    lines.append("")
    lines.append("## 3. 검증된 숫자 (deploy 파일에서 읽음)")
    lines.append(f"- 후보(candidate) 수: **{row.get('candidate_count','?')}**")
    lines.append(f"- Trace 수: **{row.get('traces','?')}**")
    lines.append(f"- full 입력 라인: {row.get('lines','?')} 줄")
    lines.append(f"- full 입력 토큰: {row.get('tokens','?')}")
    lines.append(f"- 장애 후 60초 내 라인(within_60s): {row.get('within_60s','?')}")
    lines.append(f"- 32K 청크 수: {n_chunks}")
    lines.append(f"- 32K 라벨 알럿 합계: {label_sum}")
    lines.append("")
    lines.append("## 4. 실제 알럿 라인 샘플 (input.txt에서 그대로)")
    if samples:
        lines.append("```")
        lines.extend(samples)
        lines.append("```")
    else:
        lines.append("- (알럿 라인 없음 / 읽지 못함)")
    lines.append("")
    lines.append("> 위 숫자·라인은 전부 이 case의 deploy 폴더 파일에서 읽은 값이다. 예상값 아님.")
    (dest / "선정근거.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    repo = Path(REPO)
    if not repo.exists():
        sys.exit(f"[중단] REPO 경로가 없음: {REPO}")
    collect = repo / COLLECT
    if collect.exists():                      # 재실행 시 깨끗하게 다시 쌓기 위해 비움 (생성물 폴더라 안전)
        shutil.rmtree(collect)
    collect.mkdir(parents=True, exist_ok=True)

    # OUT 폴더 모으기
    outs = []
    for pat in OUT_GLOB:
        outs += [Path(p) for p in glob(pat) if Path(p).is_dir()]
    outs += [Path(p) for p in OUT_DIRS if Path(p).is_dir()]
    # 중복 제거
    seen, uniq = set(), []
    for o in outs:
        rp = o.resolve()
        if rp not in seen:
            seen.add(rp); uniq.append(o)
    outs = uniq

    if not outs:
        sys.exit("[중단] OUT 폴더를 하나도 못 찾음. OUT_GLOB / OUT_DIRS 확인.")

    print(f"찾은 OUT 폴더 {len(outs)}개:")
    for o in outs:
        print("  -", o)
    print()

    index_rows = []
    done = 0
    for out in outs:
        rows = read_manifest(out)
        if not rows:
            print(f"  [건너뜀] full/manifest.csv 없음: {out}")
            continue
        for row in rows:
            incident = row["incident"]
            meta = read_incident_meta(out, incident)
            folder = case_folder_name(meta, incident)
            dest = collect / folder
            if dest.exists():
                shutil.rmtree(dest)
            n_chunks, label_sum = normalize_copy(out, dest, incident)
            samples = sample_alert_lines(out, incident)
            write_md(dest, meta, row, n_chunks, label_sum, samples)
            print(f"  [완료] {folder}  (후보 {row.get('candidate_count','?')}, Trace {row.get('traces','?')}, 청크 {n_chunks})")
            index_rows.append((folder, incident, meta.get("inject_type",""),
                               meta.get("inject_time",""), row.get("candidate_count","?"),
                               row.get("traces","?"), n_chunks, row.get("tokens","?")))
            done += 1

    # INDEX.md
    idx = ["# week18_nezha_add — 추가 정제 case 목록", "",
           "| case 폴더 | 서비스 | 타입 | 주입시각 | 후보 | Trace | 32K청크 | full토큰 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in sorted(index_rows):
        idx.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} |")
    idx.append("")
    idx.append(f"총 {done}개 case. 각 폴더의 선정근거.md 참조. 숫자는 전부 deploy 파일에서 읽은 검증값.")
    (collect / "INDEX.md").write_text("\n".join(idx), encoding="utf-8")

    print()
    print(f"끝. 총 {done}개 case 를 {collect} 에 모음.")
    print(f"INDEX: {collect / 'INDEX.md'}")


if __name__ == "__main__":
    main()