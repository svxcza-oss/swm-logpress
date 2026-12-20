"""1단계. 장애 이후 60초에 등장한 요청별로 CSV를 하나씩 만든다."""
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from common import DAY, TIMES, check, options, read_json, stage, write_csv, write_json

FIELDS = "Timestamp TimeUnixNano Node PodName Container TraceID SpanID Log".split()
NS = 1_000_000_000


def unpack(raw):
    # 일부 서비스의 내부 log는 JSON이 아닌 일반 문자열이다.
    inner = json.loads(raw)["log"]
    try:
        event = json.loads(inner) if isinstance(inner, str) else inner
    except json.JSONDecodeError:
        event = {}
    if not isinstance(event, dict):
        event = {}
    message = str(event.get("message") or inner)
    if event.get("error"):
        message += " " + str(event["error"])
    message = re.sub(r"TraceID: \w+,? SpanID: \w+,? ", "", message)
    return event.get("severity", ""), " ".join(message.strip().splitlines())


def split(base, incident, folder):
    start = int(incident["inject_timestamp"]) * NS
    clock = datetime.fromisoformat(incident["inject_time"])
    end = start + 60 * NS
    sources = defaultdict(list)
    selected = set()
    # 파일명은 읽을 파일을 찾는 데만 쓰고 실제 포함 여부는 나노초 시각으로 판정한다.
    for offset in range(3):
        filename = (clock + timedelta(minutes=offset)).strftime("%H_%M_log.csv")
        with (base / "log" / filename).open(encoding="utf-8-sig", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                key = tuple(row[k] for k in FIELDS)
                sources[key].append(f"{filename}:{idx}")  # 완전 중복도 두 출처를 보관
                if start <= int(row["TimeUnixNano"]) < end:
                    selected.add(row["TraceID"])
    check(selected and all(re.fullmatch("[0-9a-fA-F]{32}", t) and int(t, 16)
                           for t in selected), "TraceID 누락 또는 형식 오류")
    # 60초 경계의 앞뒤에서도 같은 요청이면 읽어 둔 세 파일 안에서 복원한다.
    records = sorted((k for k in sources if k[5] in selected),
                     key=lambda k: (int(k[1]), sources[k][0].split(":")[0],
                                    int(sources[k][0].split(":")[1])))
    groups = {}
    for rank, key in enumerate(records):
        _, ts, node, pod, _, tid, sid, raw = key
        if tid not in groups:
            groups[tid] = []
        group = groups[tid]
        alias = group[0]["alias"] if group else f"T{len(groups)-1}"
        severity, message = unpack(raw)
        service = pod.split("-")[0]  # Online Boutique 세 사례용
        delta = (int(ts) - start) / NS
        text = f"{delta:.3f} {service} {alias} {severity} {message}"
        group.append(dict(original_index=rank, timestamp_ns=ts, service=service,
                          pod=pod, node=node, trace_id=tid, alias=alias, span_id=sid,
                          within_60s=int(start <= int(ts) < end),
                          sources="|".join(sources[key]), text=text))
    folder.mkdir()
    summary = []
    for number, (tid, group) in enumerate(groups.items()):
        filename = f"trace_{number:04}.csv"
        write_csv(folder / filename, group)
        summary.append(dict(file=filename, trace_id=tid, lines=len(group),
                            first_ns=group[0]["timestamp_ns"], last_ns=group[-1]["timestamp_ns"]))
    write_csv(folder / "trace_index.csv", summary)
    write_json(folder / "incident.json", incident)
    print(folder, "Trace 수", len(groups), "로그 수", len(records))


def main():
    args = options()
    base = args.nezha / "rca_data" / DAY
    faults = read_json(base / f"{DAY}-fault_list.json")
    output = stage(args, "01_traces")
    for case in args.cases:
        matches = [x for hour in faults.values() for x in hour
                   if x["inject_time"] == DAY + " " + TIMES[case]
                   and x["inject_type"] == "exception" and x["inject_pod"].startswith(case + "-")]
        check(len(matches) == 1, f"{case} 장애 목록을 확인하세요.")
        split(base, matches[0], output / case)
    (output / "DONE").touch()


if __name__ == "__main__":
    main()
