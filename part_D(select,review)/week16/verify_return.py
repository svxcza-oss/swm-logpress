"""
신규 출력 검증기 — OUT 경로를 받아 정제 결과를 검사한다.
기존 verify.py와 '같은 교차검사' + TXT 재토큰화 추가.
고정값(79청크·77166줄) 없음. 검사한 절대 경로와 사건명을 출력한다.

실행:  /opt/anaconda3/envs/kvpress_final/bin/python verify_return.py
"""
OUT          = "/Users/mac/nezha_out_pc_exc_0823"
from pathlib import Path
import csv, hashlib

chunks = Path(OUT) / "chunks_work" / "all"
full = Path(OUT) / "full"


def rows(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def check(ok, msg):
    if not ok:
        raise SystemExit(f"[검증 실패] {msg}")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# 재토큰화용 토크나이저 (파이프라인과 동일)
try:
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    tpath = hf_hub_download("Qwen/Qwen2.5-7B-Instruct", "tokenizer.json")
    tok = Tokenizer.from_file(str(tpath)); tok.no_truncation(); tok.no_padding()
    ntok = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
except Exception as e:
    tok = None
    print("[경고] 토크나이저 로드 실패 → 재토큰화만 건너뜀:", e)

# full SHA256SUMS 대조
for row in (full / "SHA256SUMS").read_text().splitlines():
    h, p = row.split("  ", 1)
    check(digest(full / p) == h, f"SHA256 불일치 {p}")

ms = rows(chunks / "03_labels" / "manifest.csv")
print(f"32K manifest 청크 수: {len(ms)}")

gid = 0
for case in rows(full / "manifest.csv"):
    name = case["incident"]
    labels = rows(full / case["proxy"])
    lines = (full / case["input"]).read_text(encoding="utf8").splitlines()
    src = rows(full / name / "line_map.csv")
    mapping = rows(chunks / "03_labels" / name / "line_map.csv")
    n = len(lines)
    check(n == len(src) == len(labels) == len(mapping) == int(case["lines"]), f"{name} 행 수 불일치")
    check(all(int(src[i]["timestamp_ns"]) <= int(src[i + 1]["timestamp_ns"]) for i in range(n - 1)), f"{name} 시간순 아님")
    if tok:
        check(ntok((full / case["input"]).read_text(encoding="utf8")) == int(case["tokens"]), f"{name} full 재토큰화 불일치")

    seen, owners, tokens, j = set(), {}, 0, 0
    for m in ms:
        if m["incident"] != name:
            continue
        p = chunks / m["input"]
        x = p.read_text(encoding="utf8").splitlines()
        y = rows(chunks / m["proxy"])
        check(digest(p) == m["sha256"] and len(x) == len(y) == int(m["lines"]) and int(m["tokens"]) <= 32000, f"{p} 청크 기본검사")
        if tok:
            check(ntok(p.read_text(encoding="utf8")) == int(m["tokens"]), f"{m['chunk']} 재토큰화 불일치")
        check(gid == int(m["start_line_id"]) and sum(int(v["is_alert"]) for v in y) == int(m["candidate_count"]), f"{p} start/후보수")
        tokens += int(m["tokens"])
        for k, (t, l) in enumerate(zip(x, y)):
            r = mapping[j]; i = int(r["original_index"])
            check(i not in seen and 0 <= i < n and t == lines[i] and l["is_alert"] == labels[i]["is_alert"], f"{name} gid={gid} 본문/라벨")
            check(int(labels[i]["line_id"]) == i and int(l["line_id"]) == gid == int(r["line_id"]), f"{name} gid={gid} line_id")
            check(r["chunk"] == m["chunk"] and int(r["local_line_id"]) == k and all(r[key] == v for key, v in src[i].items() if key != "line_id"), f"{name} gid={gid} 매핑")
            check(owners.setdefault(r["trace_id"], m["chunk"]) == m["chunk"], f"{name} Trace가 여러 청크에 gid={gid}")
            seen.add(i); j += 1; gid += 1
    check(len(seen) == n and len(owners) == int(case["traces"]) and tokens == int(case["tokens"]), f"{name} 합계 불일치")
    check(sum(int(l["is_alert"]) for l in labels) == int(case["candidate_count"]), f"{name} full 후보수 불일치")

    chunk_cnt = sum(1 for m in ms if m["incident"] == name)
    maxtok = max(int(m["tokens"]) for m in ms if m["incident"] == name)
    print(f"PASS {name}: 행 {n} · Trace {len(owners)} · 청크 {chunk_cnt} · 최대토큰 {maxtok} · 후보 {int(case['candidate_count'])} · 토큰 {tokens}")

print(f"\n✅ 전체 검증 통과. 총 라인 {gid}" + (" (재토큰화 포함)" if tok else " (재토큰화 제외)"))
print("검사 경로:")
print("  32K :", chunks.resolve())
print("  full:", full.resolve())
