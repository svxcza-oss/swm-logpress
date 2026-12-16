
import json, csv, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]                   
W16  = REPO / "part_C/week16/output"
CHUNK_TXT = REPO / "Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt"
FIRST_LINE_ID = 5589                                     # README: 원본 Line ID 5589~5877

# 통계 함수: week7toweek5.py 

def binom_cdf_half(k, n):
    pmf = 0.5 ** n
    cdf = pmf
    for i in range(1, k + 1):
        pmf *= (n - i + 1) / i
        cdf += pmf
    return cdf

def mcnemar(x, y, idx):
    p = q = 0
    for i in idx:
        if x[i] != y[i]:                 # 엇갈린 것만
            if x[i] == 1: p += 1
            else:         q += 1
    n = p + q
    if n == 0:
        return p, q, 1.0
    return p, q, min(2 * binom_cdf_half(min(p, q), n), 1.0)

def bh_fdr(pvals, alpha=0.05):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    p_adj = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        p_adj[i] = prev
    return p_adj

LEVEL_RE = re.compile(r"(ERROR|FAIL|FATAL|EXCEPTION|CRITICAL)", re.I)
LOGPRESS_FILE = {0.5: "7b_fp16_32k.json", 0.7: "7b_fp16_32k_c70.json", 0.9: "7b_fp16_32k_c90.json"}


# ── 1. cause(=alert) 라인 목록 ───────────────────────────────────────
def load_cause_lines():
    cause = []
    with open(W16 / "chunk13_alert_labels.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["is_alert"] == "1":
                cause.append(int(r["line_id"]))
    return cause                                          # 54개


# ── 2. 각 방법이 '남긴 라인 집합' ────────────────────────────────────
def logpress_kept(ratio, policy="A4_plus_attention"):
    d = json.load(open(W16 / LOGPRESS_FILE[ratio], encoding="utf-8"))
    return set(d["ablation"][policy]["selected_line_ids"])

def baseline_kept(ratio, name):                           # name: "ObservedAttention" | "H2O"
    d = json.load(open(W16 / "partd_baseline_32k_v2.json", encoding="utf-8"))
    for r in d["results"]:
        if r["baseline"] == name and abs(r["compression"] - ratio) < 1e-6:
            return set(r["selected_global_ids"])
    raise KeyError((name, ratio))
    # ※ README 주의: baseline 선택라인은 per-head Top-K 투영이라 '완전한 KV 보존'과 다름.
    #    해석할 때 이 비대칭 감안.

def levelfilter_kept(ratio):
    """레벨필터 = regex 로 ERROR계열 줄만 남김. 모델/GPU 안 씀. (가장 중요한 기준선)"""
    text = load_line_text()
    kept = {lid for lid, t in text.items() if LEVEL_RE.search(t)}
    # ratio 반영 방식(예산 초과 시 처리)은 정책 확정 후. 지금은 '매칭 줄 전부' = 기본.
    return kept


# ── 3. cause 라인별 kept 벡터 (1=남김, 0=버림) ───────────────────────
def kept_vector(kept_set, cause_lines):
    return [1 if c in kept_set else 0 for c in cause_lines]

def recall(vec):
    return sum(vec) / len(vec) if vec else None


# ── 4. 층화 (전체 / 비-ERROR 원인 / 중간위치 원인) ───────────────────
def strata(cause_lines, line_text, is_middle):
    return {
        "전체":          cause_lines,
        "비-ERROR 원인": [c for c in cause_lines if not LEVEL_RE.search(line_text[c])],
        "중간위치 원인": [c for c in cause_lines if is_middle(c)],
    }


def load_line_text():
    lines = CHUNK_TXT.read_text(encoding="utf-8", errors="replace").splitlines()
    return {FIRST_LINE_ID + i: t for i, t in enumerate(lines)}

def make_is_middle():
    pos = {}
    with open(W16 / "window_314927_positions.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["position"].strip():
                pos[int(r["line_id"])] = float(r["position"])
    def is_middle(global_id):
        return 0.25 <= pos.get(global_id - FIRST_LINE_ID, -1.0) <= 0.75
    return is_middle


# ── 5. 메인: 압축률 × 층화 × (LogPress vs 기준선들) ──────────────────
def run(policy="A4_plus_attention"):
    cause     = load_cause_lines()
    line_text = load_line_text()
    is_middle = make_is_middle()

    for ratio in (0.5, 0.7, 0.9):
        lp_kept = logpress_kept(ratio, policy)
        bases = {
            "level_filter":      levelfilter_kept(ratio),   # 핵심 기준선
            "ObservedAttention": baseline_kept(ratio, "ObservedAttention"),
            "H2O":               baseline_kept(ratio, "H2O"),
        }
        for sname, lines in strata(cause, line_text, is_middle).items():
            if not lines:                                   
                print(f"[압축 {int(ratio*100)}% · {sname}] 원인 줄 0개 — 건너뜀 (이 자체가 Alert≠원인 의 증거)")
                continue
            lp_vec = kept_vector(lp_kept, lines)         
            idx = list(range(len(lines)))                  
            rows, pvals = [], []
            for bname, bkept in bases.items():
                b_vec = kept_vector(bkept, lines)
                b, c, p = mcnemar(lp_vec, b_vec, idx)      
                margin = recall(lp_vec) - recall(b_vec)     
                rows.append((bname, recall(b_vec), margin, p))
                pvals.append(p)
            p_adj = bh_fdr(pvals)                           
            # 출력: 압축률 / 층 / LogPress 보존율 / 각 기준선 대비 순증마진 / p_bh
            print(f"[압축 {int(ratio*100)}% · {sname}] LogPress recall={recall(lp_vec):.3f}")
            for (bname, brec, margin, _), pa in zip(rows, p_adj):
                print(f"   vs {bname:18} 기준선 {brec:.3f} | 순증 {margin:+.3f} | p_bh={pa:.3f}")


if __name__ == "__main__":
    run()
