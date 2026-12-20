"""2단계. 원인 후보를 읽지 않고 Trace 단위로 32K TXT를 구성한다."""
import csv
from tokenizers import Tokenizer
from common import LIMIT, MODEL, check, digest, options, stage, write_csv


def get_tokenizer(path):
    if not path:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(MODEL, "tokenizer.json", local_files_only=True)
        except FileNotFoundError:
            path = hf_hub_download(MODEL, "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def partition(weights):
    # best[i] = 앞 i개 Trace의 최소 (파일 수, 토큰 수 제곱합, 마지막 묶음 시작점)
    # 파일 수가 같으면 길이가 균등한 묶음을 선택한다.
    best = [(0, 0, 0)]
    for end in range(1, len(weights) + 1):
        total = 0
        choices = []
        for pos in range(end - 1, -1, -1):
            total += weights[pos]
            if total > LIMIT:
                break
            files, cost, _ = best[pos]
            choices.append((files + 1, cost + total ** 2, pos))
        check(choices, f"단일 Trace {end-1}이 {LIMIT}토큰을 초과했습니다.")
        best.append(min(choices))
    result = []
    end = len(weights)
    while end:
        start = best[end][2]
        result.append(range(start, end))
        end = start
    return result[::-1]


def pack(source, folder, tok):
    folder.mkdir()
    groups, weights, assignment = [], [], []
    with (source / "trace_index.csv").open(encoding="utf8") as f:
        index = list(csv.DictReader(f))
    for item in index:
        with (source / item["file"]).open(encoding="utf8", newline="") as f:
            group = list(csv.DictReader(f))
        check(len(group) == int(item["lines"]) and
              all(r["trace_id"] == item["trace_id"] for r in group), item["file"])
        groups.append(group)
        enc = tok.encode_batch([r["text"] + "\n" for r in group], add_special_tokens=False)
        weights.append(sum(len(e.ids) for e in enc))

    chunks, mapping = [], []
    for number, indices in enumerate(partition(weights)):
        name = f"chunk_{number:03}"
        rows = []
        for i in indices:
            rows.extend(groups[i])
            assignment.append(dict(chunk=name, **index[i], trace_tokens=weights[i]))
        rows.sort(key=lambda r: int(r["original_index"]))
        txt = folder / (name + ".txt")
        txt.write_text("".join(r["text"] + "\n" for r in rows), encoding="utf8")
        # 파일을 다시 읽어서 실제 최종 입력의 토큰 수를 검사한다.
        text = txt.read_text(encoding="utf8")
        n = len(tok.encode(text, add_special_tokens=False).ids)
        check(n <= LIMIT and len(rows) == len(text.splitlines()), name)
        for j, r in enumerate(rows):
            mapping.append(dict(chunk=name, local_line_id=j,
                                **{k: v for k, v in r.items() if k != "text"}))
        chunks.append(dict(chunk=name, lines=len(rows), tokens=n,
                           traces=len(indices), sha256=digest(txt)))
    check(len({x["trace_id"] for x in assignment}) == len(index), "Trace 중복")
    check(sorted(int(r["original_index"]) for r in mapping) == list(range(len(mapping))),
          "원본 행 누락 또는 중복")
    write_csv(folder / "trace_to_chunk.csv", assignment)
    write_csv(folder / "line_map.csv", mapping)
    write_csv(folder / "chunks.csv", chunks)
    print(folder, "Chunk 수", len(chunks), "최대 토큰", max(x["tokens"] for x in chunks))


def main():
    args = options()
    source = args.output / "01_traces"
    check((source / "DONE").exists(), "같은 --case로 1단계를 먼저 완료하세요.")
    tok = get_tokenizer(args.tokenizer)
    output = stage(args, "02_chunks")
    for case in args.cases:
        pack(source / case, output / case, tok)
    (output / "DONE").touch()


if __name__ == "__main__":
    main()
