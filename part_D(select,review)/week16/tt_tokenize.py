#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tt_tokenize.py — (맥에서 실행) tt_prepare 산출물 → deploy 형식(full/ + chunks32k/).
32K 청크 알고리즘은 week17 02_pack_chunks.py 의 partition()을 그대로 복사 (방법론 일관성).
로컬 Qwen 토크나이저 사용 (HuggingFace 캐시 또는 --tokenizer 경로).

실행:
  python tt_tokenize.py                       # HF 캐시의 tokenizer.json 자동 사용
  python tt_tokenize.py --tokenizer /경로/tokenizer.json
"""
import argparse, csv, hashlib, json, shutil
from pathlib import Path

# ================== config ==================
PREP = Path("/Users/mac/Downloads/nezha_prep")      # tt_prepare 산출물 (case 폴더들)
OUT  = Path("/Users/mac/nezha_deploy")    # deploy 출력 루트 (case별 폴더)
LIMIT = 32_000
MODEL = "Qwen/Qwen2.5-7B-Instruct"
# ============================================


def get_tokenizer(path):
    from tokenizers import Tokenizer
    if not path:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(MODEL, "tokenizer.json", local_files_only=True)
        except Exception:
            path = hf_hub_download(MODEL, "tokenizer.json")
    tok = Tokenizer.from_file(str(path)); tok.no_truncation(); tok.no_padding()
    return tok


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# --- week17 02_pack_chunks.partition() 그대로 복사 ---
def partition(weights):
    best = [(0, 0, 0)]
    for end in range(1, len(weights) + 1):
        total = 0; choices = []
        for pos in range(end - 1, -1, -1):
            total += weights[pos]
            if total > LIMIT: break
            files, cost, _ = best[pos]
            choices.append((files + 1, cost + total ** 2, pos))
        if not choices: raise SystemExit(f"단일 Trace {end-1}이 {LIMIT}토큰 초과")
        best.append(min(choices))
    result = []; end = len(weights)
    while end:
        start = best[end][2]; result.append(range(start, end)); end = start
    return result[::-1]


def load_case(case_dir):
    index = list(csv.DictReader(open(case_dir / "trace_index.csv", encoding="utf-8")))
    groups = []
    for item in index:
        rows = list(csv.DictReader(open(case_dir / item["file"], encoding="utf-8")))
        groups.append(rows)
    incident = json.loads((case_dir / "incident.json").read_text(encoding="utf-8"))
    cands = json.loads((case_dir / "candidates.json").read_text(encoding="utf-8"))["incidents"][0]["evidence_candidates"]
    cand_keys = {f"{c['csv_file']}:{c['csv_row_index']}" for c in cands}
    return index, groups, incident, cand_keys


def is_alert(row, cand_keys):
    return int(bool(set(row["sources"].split("|")) & cand_keys))


def build(case_dir, tok):
    index, groups, incident, cand_keys = load_case(case_dir)
    pod = incident["inject_pod"]; service = "-".join(pod.split("-")[:-2])
    inc = service[3:] if service.startswith("ts-") else service
    if inc.endswith("-service"): inc = inc[:-8]
    out = OUT / case_dir.name
    if out.exists(): shutil.rmtree(out)
    (out / "full" / inc).mkdir(parents=True)
    (out / "chunks32k" / "02_chunks" / inc).mkdir(parents=True)
    (out / "chunks32k" / "03_labels" / inc).mkdir(parents=True)

    # ---- 32K 청크 ----
    weights = []
    for g in groups:
        enc = tok.encode_batch([r["text"] + "\n" for r in g], add_special_tokens=False)
        weights.append(sum(len(e.ids) for e in enc))
    chunk_manifest = []; clabels_manifest = []; cline_map = []; gid = 0
    for number, idxs in enumerate(partition(weights)):
        name = f"chunk_{number:03}"; rows = []
        for i in idxs: rows.extend(groups[i])
        rows.sort(key=lambda r: int(r["original_index"]))
        txt = out / "chunks32k" / "02_chunks" / inc / (name + ".txt")
        txt.write_text("".join(r["text"] + "\n" for r in rows), encoding="utf-8")
        n = len(tok.encode(txt.read_text(encoding="utf-8"), add_special_tokens=False).ids)
        if n > LIMIT: raise SystemExit(f"{case_dir.name} {name} 토큰 {n} > {LIMIT}")
        labels = []
        start = gid
        for j, r in enumerate(rows):
            a = is_alert(r, cand_keys)
            labels.append(dict(line_id=gid, is_alert=a))
            cline_map.append(dict(chunk=name, local_line_id=j, line_id=gid,
                                  **{k: v for k, v in r.items() if k != "text"}))
            gid += 1
        proxy = out / "chunks32k" / "03_labels" / inc / (name + ".proxy.csv")
        wcsv(proxy, labels)
        chunk_manifest.append(dict(incident=inc, chunk=name, lines=len(rows), tokens=n,
                                   traces=len(idxs), sha256=digest(txt), start_line_id=start,
                                   candidate_count=sum(x["is_alert"] for x in labels),
                                   input=f"02_chunks/{inc}/{name}.txt", proxy=f"03_labels/{inc}/{name}.proxy.csv"))
    wcsv(out / "chunks32k" / "03_labels" / inc / "line_map.csv", cline_map)
    wcsv(out / "chunks32k" / "03_labels" / "manifest.csv", chunk_manifest)

    # ---- full (전체 창 입력) ----
    allrows = [r for g in groups for r in g]
    allrows.sort(key=lambda r: int(r["original_index"]))
    inp = out / "full" / inc / "input.txt"
    inp.write_text("".join(r["text"] + "\n" for r in allrows), encoding="utf-8")
    ntok = len(tok.encode(inp.read_text(encoding="utf-8"), add_special_tokens=False).ids)
    flabels = []; flinemap = []
    for lid, r in enumerate(allrows):
        flabels.append(dict(line_id=lid, is_alert=is_alert(r, cand_keys)))
        flinemap.append(dict(line_id=lid, **{k: v for k, v in r.items() if k != "text"}))
    wcsv(out / "full" / inc / "labels.proxy.csv", flabels)
    wcsv(out / "full" / inc / "line_map.csv", flinemap)
    (out / "full" / inc / "incident.json").write_text(json.dumps(incident, ensure_ascii=False, indent=2), encoding="utf-8")
    cand_total = sum(x["is_alert"] for x in flabels)
    within = sum(int(r["within_60s"]) for r in allrows)
    fman = [dict(incident=inc, inject_utc=incident["inject_time"], lines=len(allrows), tokens=ntok,
                 traces=len(index), start_line_id=0, within_60s=within, candidate_count=cand_total,
                 input=f"{inc}/input.txt", proxy=f"{inc}/labels.proxy.csv", sha256=digest(inp))]
    wcsv(out / "full" / "manifest.csv", fman)
    (out / "full" / "tokenizer_info.json").write_text(json.dumps(
        {"model": MODEL, "add_special_tokens": False, "truncation": False}, indent=2), encoding="utf-8")
    sha = [f"{digest(p)}  {p.relative_to(out/'full')}" for p in sorted((out/"full").rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (out / "full" / "SHA256SUMS").write_text("\n".join(sha) + "\n", encoding="utf-8")
    return inc, len(index), len(allrows), ntok, len(chunk_manifest), cand_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()
    tok = get_tokenizer(args.tokenizer)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in PREP.iterdir() if p.is_dir())
    print(f"{len(cases)}개 case 처리\n")
    for c in cases:
        inc, ntr, nl, ntok, nch, nc = build(c, tok)
        print(f"[완료] {c.name}: trace {ntr}, 줄 {nl}, 토큰 {ntok}, 청크 {nch}, 후보 {nc}")
    print(f"\n끝 → {OUT}")


if __name__ == "__main__":
    main()
