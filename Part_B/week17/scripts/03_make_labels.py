"""3단계. Week12 후보 원본 좌표를 읽어 TXT 하나당 평가용 CSV 하나를 만든다."""
import csv
from collections import defaultdict
from common import check, digest, options, read_json, stage, write_csv


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    args = options()
    source = args.output / "02_chunks"
    check((source / "DONE").exists(), "같은 --case로 2단계를 먼저 완료하세요.")
    dataset = read_json(args.candidates)
    output = stage(args, "03_labels")
    manifest = []
    gid = 0
    for case in args.cases:
        folder = output / case
        folder.mkdir()
        incident = read_json(args.output / "01_traces" / case / "incident.json")
        matches = [x for x in dataset["incidents"] if x["incident"] == incident]
        check(len(matches) == 1, f"{case} Week12 장애 정보 불일치")
        records = matches[0]["evidence_candidates"]
        candidates = {f"{x['csv_file']}:{x['csv_row_index']}": x for x in records}
        check(len(candidates) == len(records), "Week12 후보 위치 중복")
        matched = set()
        chunks = defaultdict(list)
        for row in read_csv(source / case / "line_map.csv"):
            chunks[row["chunk"]].append(row)
        line_map = []
        for meta in read_csv(source / case / "chunks.csv"):
            name = meta["chunk"]
            txt = source / case / (name + ".txt")
            check(digest(txt) == meta["sha256"], f"TXT가 변경됨 {name}")
            lines = txt.read_text(encoding="utf8").splitlines()
            check(len(lines) == len(chunks[name]) == int(meta["lines"]), name)
            start = gid
            labels = []
            for j, row in enumerate(chunks.pop(name)):
                check(int(row["local_line_id"]) == j, "줄 번호 오류")
                # 여러 CSV에 중복 수집된 로그는 출처 중 하나만 일치해도 1줄로 채점한다.
                hits = set(row["sources"].split("|")) & candidates.keys()
                for key in hits:
                    x = candidates[key]
                    check(x["trace_id"] == row["trace_id"] and
                          str(x["timestamp_ns"]) == row["timestamp_ns"] and
                          x["message_pattern"] in lines[j] and key not in matched, key)
                    matched.add(key)
                labels.append(dict(line_id=gid, is_alert=int(bool(hits))))
                line_map.append(dict(line_id=gid, **row))
                gid += 1
            label = folder / (name + ".proxy.csv")
            write_csv(label, labels)
            manifest.append(dict(incident=case, **meta, start_line_id=start,
                                 candidate_count=sum(x["is_alert"] for x in labels),
                                 input=txt.relative_to(args.output), proxy=label.relative_to(args.output)))
        check(not chunks and matched == candidates.keys(), "후보 누락 또는 매핑 누락")
        write_csv(folder / "line_map.csv", line_map)
        count = sum(m["candidate_count"] for m in manifest if m["incident"] == case)
        print(case, "원본 후보", len(matched), "중복 통합 후 후보", count)
    write_csv(output / "manifest.csv", manifest)
    (output / "DONE").touch()
    print("평가 입력 목록", output / "manifest.csv")


if __name__ == "__main__":
    main()
