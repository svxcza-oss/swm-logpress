# ============================================================
#  Nezha 1층평가  (= 네 week16/1층평가.py 를 Nezha 로 repoint)
# ------------------------------------------------------------
#  로직(McNemar·BH·층화·recall)은 1층평가.py '그대로'.
#  바뀐 건 데이터 출처 4개:
#    원인줄   : chunk13_alert_labels.csv      → 각 케이스 labels.proxy.csv
#    베이스라인: partd_baseline_32k_v2.json   → run_nezha_baseline.py 결과(selected_line_ids)
#    줄 텍스트: 썬더버드 chunk + 5589 offset  → 각 케이스 input.txt (line_id = 0부터)
#    위치     : window_...positions.csv       → line_id / (줄수-1)
#    + 1개 청크 → 18개 케이스 '풀링'(합쳐서 전체 보존율)
#
#  입력 : run_nezha_baseline.py 가 만든 JSON (기본 ~/results/nezha_baseline.json)
#  출력 : 압축률 × 층(전체/비-ERROR/중간) × 방법(level_filter·ObservedAttention·H2O[·LogPress]) 보존율
#         LogPress JSON 을 주면 McNemar(LogPress vs 각 베이스라인)+BH 까지.
# ============================================================
import sys, json, csv, re
from pathlib import Path

REPO       = Path(__file__).resolve().parents[2]
DATA_ROOT  = REPO / "Part_B" / "nezha_logcause"
BASELINE_JSON = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "results" / "nezha_baseline.json"
LOGPRESS_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else None   # 있으면 LogPress 비교 포함

LEVEL_RE = re.compile(r"(ERROR|FAIL|FATAL|EXCEPTION|CRITICAL)", re.I)

# ── 통계 함수: 네 1층평가.py 그대로 ──────────────────────────
def binom_cdf_half(k, n):
    pmf = 0.5 ** n; cdf = pmf
    for i in range(1, k + 1):
        pmf *= (n - i + 1) / i; cdf += pmf
    return cdf

def mcnemar(x, y, idx):
    p = q = 0
    for i in idx:
        if x[i] != y[i]:
            if x[i] == 1: p += 1
            else:         q += 1
    n = p + q
    if n == 0: return p, q, 1.0
    return p, q, min(2 * binom_cdf_half(min(p, q), n), 1.0)

def bh_fdr(pvals):
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i])
    p_adj = [0.0] * m; prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]; prev = min(prev, pvals[i] * m / rank); p_adj[i] = prev
    return p_adj

# ── 케이스별 메타 (원인줄·줄텍스트·위치) ─────────────────────
def load_case_meta(case, service):
    svc = DATA_ROOT / case / "full" / service
    lines = (svc / "input.txt").read_text(encoding="utf-8").splitlines()
    n = len(lines)
    cause = []
    with open(svc / "labels.proxy.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["is_alert"] == "1":
                cause.append(int(r["line_id"]))
    text = {i: lines[i] for i in range(n)}
    pos  = {i: (i / (n - 1) if n > 1 else 0.0) for i in range(n)}   # 0=첫줄, 1=마지막
    return n, cause, text, pos

def load_kept(path):
    """JSON → {(case, 방법, 압축률): set(남긴 줄 id)} + cases{case:service}"""
    d = json.load(open(path, encoding="utf-8"))
    kept, cases = {}, {}
    for r in d["results"]:
        key_lines = r.get("selected_line_ids", r.get("selected_global_ids", []))
        kept[(r["case"], r["baseline"], r["compression"])] = set(key_lines)
        cases[r["case"]] = r["service"]
    return kept, cases


def main():
    kept, cases = load_kept(BASELINE_JSON)
    ratios    = sorted({k[2] for k in kept})
    baselines = sorted({k[1] for k in kept})
    meta = {c: load_case_meta(c, s) for c, s in cases.items()}
    # level_filter: ERROR계열 줄 (압축률 무관 = 매칭 줄 전부), 케이스별
    lf = {c: {i for i, t in meta[c][2].items() if LEVEL_RE.search(t)} for c in cases}

    lp_kept = None
    if LOGPRESS_JSON and Path(LOGPRESS_JSON).exists():
        lp_kept, _ = load_kept(LOGPRESS_JSON)

    print(f"케이스 {len(cases)}개 · 방법 {baselines} · 압축률 {ratios}"
          + (" · LogPress 포함" if lp_kept else " · (LogPress 없음)"))

    def pool(sname):
        """층 조건에 맞는 원인줄을 18개 케이스에서 다 모아 [(case, line_id)] 로."""
        out = []
        for c in cases:
            _, cause, text, pos = meta[c]
            for lid in cause:
                if sname == "전체": out.append((c, lid))
                elif sname == "비-ERROR 원인" and not LEVEL_RE.search(text[lid]): out.append((c, lid))
                elif sname == "중간위치 원인" and 0.25 <= pos[lid] <= 0.75:        out.append((c, lid))
        return out

    def vec(method, items, ratio):
        v = []
        for (c, lid) in items:
            s = lf[c] if method == "level_filter" else kept.get((c, method, ratio), set())
            v.append(1 if lid in s else 0)
        return v

    for ratio in ratios:
        for sname in ["전체", "비-ERROR 원인", "중간위치 원인"]:
            items = pool(sname)
            if not items:
                print(f"[압축 {int(ratio*100)}% · {sname}] 원인 줄 0개 — 건너뜀"); continue
            methods = ["level_filter"] + baselines
            recalls = {m: sum(vec(m, items, ratio)) / len(items) for m in methods}
            head = f"[압축 {int(ratio*100)}% · {sname}] 원인 {len(items)}개"
            if lp_kept is not None:
                lp_vec = [1 if lid in lp_kept.get((c, "LogPress", ratio), set()) else 0 for (c, lid) in items]
                print(f"{head} · LogPress recall={sum(lp_vec)/len(items):.3f}")
                idx = list(range(len(items))); pvals, rows = [], []
                for m in methods:
                    b, cc, p = mcnemar(lp_vec, vec(m, items, ratio), idx)
                    rows.append((m, recalls[m], sum(lp_vec)/len(items) - recalls[m], p)); pvals.append(p)
                for (m, br, margin, _), pa in zip(rows, bh_fdr(pvals)):
                    print(f"   vs {m:18} 기준선 {br:.3f} | 순증 {margin:+.3f} | p_bh={pa:.3f}")
            else:
                print(head)
                for m in methods:
                    print(f"   {m:18} recall={recalls[m]:.3f}")


if __name__ == "__main__":
    main()
