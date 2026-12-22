"""
3막 — 한 케이스의 '원인 후보(정답지)' JSON을 만든다.
week12 build_evidence_candidates.py를 케이스마다 바꿔 쓰게 정리한 버전.

★★★ 아래 config 블록만 바꾸면 됨 ★★★
지금은 frontend return (2022-08-22 04:02:07) 용으로 채워져 있음.
다른 케이스는 config만 그 케이스에 맞게 바꾸면 됨.
"""
# ================= config (여기만 수정) =================
DATA_DIR      = "/Users/mac/Desktop/네자데이터"
INJECT_TIME   = "2022-08-23 15:04:28"
INJECT_TYPE   = "exception"
LOG_FILES     = ["15_04_log.csv", "15_05_log.csv", "15_06_log.csv"]
SEVERITY      = "warning"
PATH_PREFIX   = ""
PATTERNS = [
    ("failed to scan mysql query result", None),
]
CASE_NAME     = "2022-08-23_150428_productcatalogservice_exception"
EVIDENCE_RULE = "productcatalog exception mysql-scan WARNING pattern"
# =======================================================

import csv, json
from collections import defaultdict
from pathlib import Path

NS = 1_000_000_000
DATE = INJECT_TIME[:10]
data_dir = Path(DATA_DIR)
fault_path = data_dir / f"{DATE}-fault_list.json"
log_dir = data_dir / "log"

# 1) fault_list에서 이 케이스(incident) 찾기
faults = [x for hour in json.loads(fault_path.read_text(encoding="utf-8")).values() for x in hour]
matches = [x for x in faults if x["inject_time"] == INJECT_TIME and x["inject_type"] == INJECT_TYPE]
if len(matches) != 1:
    raise SystemExit(f"fault_list에서 케이스 {len(matches)}개 발견 (1개여야 함). INJECT_TIME/TYPE 확인")
incident = matches[0]
inject_ts = int(incident["inject_timestamp"]) * NS
end_ts = inject_ts + 60 * NS
pattern_names = {name for name, _ in PATTERNS}


def parse(raw):
    try:
        outer = json.loads(raw)
        inner = outer.get("log", "")
        data = json.loads(inner) if isinstance(inner, str) else inner
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


# 2) 로그 훑어서 후보 모으기
candidates, searched = [], []
for fn in LOG_FILES:
    p = log_dir / fn
    if not p.exists():
        print(f"[주의] 파일 없음: {p}")
        continue
    searched.append(fn)
    with open(p, encoding="utf-8-sig", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            ts = int(row["TimeUnixNano"])
            if not (inject_ts <= ts < end_ts):
                continue
            if row["PodName"] != incident["inject_pod"]:
                continue
            data = parse(row["Log"])
            if str(data.get("severity", "")).lower() != SEVERITY.lower():
                continue
            if PATH_PREFIX and not str(data.get("http.req.path", "")).startswith(PATH_PREFIX):
                continue
            message = str(data.get("message", ""))
            error = str(data.get("error", ""))
            pattern = None
            for name, err_need in PATTERNS:
                if name in message and (err_need is None or err_need in error):
                    pattern = name
                    break
            if pattern is None:
                continue
            candidates.append({
                "timestamp_ns": str(ts),
                "trace_id": row["TraceID"],
                "csv_file": fn,
                "csv_row_index": idx,
                "message_pattern": pattern,
                "evidence_status": "candidate_unverified",
            })

# 3) Trace별 검증: 기대 문구를 다 가진 Trace만 남긴다
by_trace = defaultdict(list)
for c in candidates:
    by_trace[c["trace_id"]].append(c)

good, dropped = [], 0
for tid, logs in by_trace.items():
    if {l["message_pattern"] for l in logs} == pattern_names:
        good.extend(logs)
    else:
        dropped += 1

good.sort(key=lambda x: (int(x["timestamp_ns"]), x["csv_file"], x["csv_row_index"]))

# 4) 저장 (week12 per-case JSON과 같은 모양)
result = {
    "incident_id": CASE_NAME,
    "incident": incident,
    "investigation_window_seconds": 60,
    "searched_csv_files": searched,
    "evidence_status": "candidate_unverified",
    "evidence_rule": EVIDENCE_RULE,
    "candidate_count": len(good),
    "trace_count": len({l["trace_id"] for l in good}),
    "evidence_candidates": good,
}
out_dir = Path(__file__).resolve().parent / "output"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / f"{CASE_NAME}_candidates.json"
out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

print("저장 완료:", out_path)
print("후보 줄 수:", len(good), "/ Trace 수:", result["trace_count"])
if dropped:
    print(f"(참고) 기대 문구를 다 못 갖춘 Trace {dropped}개는 제외함")
