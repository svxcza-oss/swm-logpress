#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ob_prepare.py — OnlineBoutique(2022-08-22·23) 전용: trace 분리 + Nezha 공식패턴(hipster) 후보.
TrainTicket의 tt_prepare와 같은 역할이되, OnlineBoutique 특성에 맞춤:
  - 앵커 = inject_timestamp (OnlineBoutique은 로그와 일치하므로 그대로. 8h 보정 없음)
  - 창 = 앵커 ±120초 (TrainTicket과 동일 규칙)
  - 정답(구문→줄) = root_cause_hipster.json의 원인 패턴(메시지 템플릿) 매칭
출력 스키마는 tt_prepare와 동일 → tt_tokenize.py 그대로 사용 가능.
"""
import csv, json, re, shutil
from collections import defaultdict
from pathlib import Path

# ================== config ==================
NEZHA = Path("/Users/mac/Nezha")
OUT = Path("/Users/mac/Nezha/ob_out")
WINDOW_SEC = 120
DATES = ["2022-08-22", "2022-08-23"]
# 자기 로그에 원인 신호가 없는 다운스트림 서비스는 제외 (호출한 쪽에만 나타남)
EXCLUDE_SERVICES = {"adservice"}
# ============================================

NS = 1_000_000_000
FIELDS = "Timestamp TimeUnixNano Node PodName Container TraceID SpanID Log".split()
RC = json.loads((NEZHA / "construct_data" / "root_cause_hipster.json").read_text(encoding="utf-8"))


def service_of(pod):
    return pod.split("-")[0]  # frontend-579b9bff58-t2dbm -> frontend


def unpack(raw):
    """OnlineBoutique: Log → inner JSON(event) 에서 severity/message/error 추출 (01_split 방식)."""
    inner = json.loads(raw)["log"]
    try:
        event = json.loads(inner) if isinstance(inner, str) else inner
    except json.JSONDecodeError:
        event = {}
    if not isinstance(event, dict):
        event = {}
    severity = str(event.get("severity", ""))
    message = str(event.get("message") or inner)
    if event.get("error"):
        message += " " + str(event["error"])
    message = re.sub(r"TraceID: \w+,? SpanID: \w+,? ", "", message)
    return severity, " ".join(message.strip().splitlines())


def cause_tokens(service, typ):
    pat = RC.get(service, {}).get(typ)
    return [t for t in pat.split("_") if t] if pat else []


# 리뷰 반영: has_B는 ±2분 윈도우 안의 완료만 보므로, 윈도우 밖에서 완료된 trace를 놓친다.
# 원본 로그 전체(해당 날짜)에서 완료 토큰 B가 찍힌 trace_id를 모아 "완료된 요청"으로 간주하고 후보에서 제외한다.
_completed_cache = {}
def completed_trace_ids(date, markers):
    """원본 로그 전체에서 '성공 완료' 신호(markers 중 하나)가 찍힌 trace_id 집합."""
    markers = tuple(markers)
    ck = (date, markers)
    if ck in _completed_cache:
        return _completed_cache[ck]
    done = set()
    if markers:
        logdir = NEZHA / "rca_data" / date / "log"
        for p in sorted(logdir.glob("*.csv")):
            with p.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.reader(f):
                    if len(row) >= 8 and any(m in row[7] for m in markers):  # row[5]=TraceID, row[7]=Log
                        done.add(row[5])
    _completed_cache[ck] = done
    return done


def process(date, incident):
    from datetime import datetime, timedelta
    pod = incident["inject_pod"]; service = service_of(pod); typ = incident["inject_type"]
    tokens = cause_tokens(service, typ)
    anchor = int(incident["inject_timestamp"]) * NS
    clock = datetime.fromisoformat(incident["inject_time"])
    lo, hi = anchor - WINDOW_SEC * NS, anchor + WINDOW_SEC * NS
    logdir = NEZHA / "rca_data" / date / "log"

    sources = defaultdict(list); selected = set(); raw_of = {}
    for off in range(-2, 3):
        p = logdir / (clock + timedelta(minutes=off)).strftime("%H_%M_log.csv")
        if not p.exists():
            continue
        with p.open(encoding="utf-8-sig", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if row.get("PodName") != pod:
                    continue
                key = tuple(row.get(k, "") for k in FIELDS)
                sources[key].append(f"{p.name}:{idx}")
                if key not in raw_of:
                    raw_of[key] = unpack(row["Log"])
                if lo <= int(row["TimeUnixNano"]) <= hi:
                    selected.add(row["TraceID"])
    if not selected:
        return None

    records = sorted((k for k in sources if k[5] in selected),
                     key=lambda k: (int(k[1]), sources[k][0].split(":")[0], int(sources[k][0].split(":")[1])))
    groups = defaultdict(list); order = {}
    rowmeta = {}   # key -> (tid, msg, ts, inw, src)
    for rank, key in enumerate(records):
        _, ts, node, p_pod, _, tid, sid, _ = key
        sev, msg = raw_of[key]
        if tid not in order:
            order[tid] = f"T{len(order)}"
        alias = order[tid]
        delta = (int(ts) - anchor) / NS
        text = f"{delta:.3f} {service} {alias} {sev} {msg}".rstrip()
        inw = int(lo <= int(ts) <= hi)
        groups[tid].append(dict(original_index=rank, timestamp_ns=ts, service=service,
                                pod=p_pod, node=node, trace_id=tid, alias=alias, span_id=sid,
                                within_60s=inw, sources="|".join(sources[key]), text=text))
        rowmeta[key] = (tid, msg, ts, inw, sources[key][0])

    # 전이 깨짐 라벨링: 패턴 "A_B"에서, trace 안에 A는 있고 B는 없으면(완료 실패) 그 trace의 A 줄을 후보로.
    cand = []
    if len(tokens) >= 2:
        A, B = tokens[0], tokens[1]
        by_trace = defaultdict(list)
        for key, (tid, msg, ts, inw, src) in rowmeta.items():
            by_trace[tid].append((key, msg, ts, inw, src))
        for tid, rows in by_trace.items():
            has_A = any(A in m for _, m, _, _, _ in rows)
            has_B = any(B in m for _, m, _, _, _ in rows)
            if has_A and not has_B:                       # 전이가 깨진 trace
                for key, m, ts, inw, src in rows:
                    if inw and A in m:                     # 그 trace에서 A에 해당하는 줄
                        cand.append(dict(csv_file=src.split(":")[0], csv_row_index=int(src.split(":")[1]),
                                         trace_id=tid, timestamp_ns=ts, message_pattern=A))
        # 정답 기준 보정(리뷰 반영):
        #   ① 주입 시각 이전 줄 제외(주입 전 줄은 원인일 수 없음)
        #   ② 실제로 성공 완료된 trace 제외(완료됐으면 깨진 전이가 아님)
        #      - 성공 신호 = A의 완료형. 패턴 B가 다운스트림 호출(예: frontend return의 "GetProduct start")이라
        #        완료 신호가 아닌 경우를 바로잡는다. 'X started' → 'X complete' 을 원본 로그에서 확인.
        markers = []
        if A.endswith("started"):
            markers.append(A[:-len("started")] + "complete")
        before = len(cand)
        done = completed_trace_ids(date, markers)
        cand = [c for c in cand
                if int(c["timestamp_ns"]) >= anchor and c["trace_id"] not in done]
        if before != len(cand):
            print(f"       (보정: {before} → {len(cand)}, 제거 {before - len(cand)})")
    return groups, cand, incident


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for date in DATES:
        faults = json.loads((NEZHA / "rca_data" / date / f"{date}-fault_list.json").read_text(encoding="utf-8"))
        cases = [x for h in faults.values() for x in h if x.get("inject_type") in ("exception", "return")]
        for inc in cases:
            pod = inc["inject_pod"]; service = service_of(pod); typ = inc["inject_type"]
            if service in EXCLUDE_SERVICES:
                print(f"[제외] {inc['inject_time']} {service} {typ} (자기 로그에 원인 신호 없음)")
                continue
            hhmmss = inc["inject_time"][11:].replace(":", "")
            case = f"{date}_{hhmmss}_{service}_{typ}"
            res = process(date, inc)
            if res is None:
                print(f"[건너뜀] {case}: 창 안 trace 없음"); continue
            groups, cand, incident = res
            folder = OUT / case
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir()
            index = []
            for n, (tid, rows) in enumerate(groups.items()):
                fn = f"trace_{n:04}.csv"
                with (folder / fn).open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
                index.append(dict(file=fn, trace_id=tid, lines=len(rows),
                                  first_ns=rows[0]["timestamp_ns"], last_ns=rows[-1]["timestamp_ns"]))
            with (folder / "trace_index.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(index[0])); w.writeheader(); w.writerows(index)
            (folder / "incident.json").write_text(json.dumps(incident, ensure_ascii=False, indent=2), encoding="utf-8")
            (folder / "candidates.json").write_text(json.dumps(
                {"incidents": [dict(incident=incident, evidence_candidates=cand)]}, ensure_ascii=False, indent=2), encoding="utf-8")
            ntr = len(groups); nl = sum(len(r) for r in groups.values())
            summary.append((case, ntr, nl, len(cand)))
            print(f"[완료] {case}: trace {ntr}, 줄 {nl}, 후보 {len(cand)}  (패턴 {RC.get(service,{}).get(typ)})")
    print(f"\n총 {len(summary)}개 → {OUT}")


if __name__ == "__main__":
    main()
