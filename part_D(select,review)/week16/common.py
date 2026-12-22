"""세 단계에서 공유하는 파일 경로와 읽기·쓰기 도구."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DAY = "2022-08-22"
LIMIT = 32_000
MODEL = "Qwen/Qwen2.5-7B-Instruct"
TIMES = {"frontend": "04:18:35", "checkoutservice": "05:01:13", "adservice": "07:53:33"}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=[*TIMES, "all"], default="frontend")
    p.add_argument("--nezha", type=Path, default=Path.home() / "projects/Nezha")
    p.add_argument("--candidates", type=Path, default=Path.home() /
                   "projects/swm-logpress/Part_B/week12/output/nezha_exception_dataset.json")
    p.add_argument("--output", type=Path, default=HERE / "work")
    p.add_argument("--tokenizer", type=Path, help="로컬 tokenizer.json 경로")
    args = p.parse_args()
    args.output = args.output / args.case
    args.cases = list(TIMES) if args.case == "all" else [args.case]
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stage(args, name):
    # 기존 결과에 새 파일을 섞지 않는다. 재실행은 새 --output 경로로 한다.
    folder = args.output / name
    if folder.exists():
        raise SystemExit(f"이미 존재하는 폴더 {folder} — 새 --output 경로를 사용하세요.")
    folder.mkdir(parents=True)
    return folder
