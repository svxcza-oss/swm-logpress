"""Run controlled Part C (multi-anchor) + Part D (position) ablation.

From swm-logpress repository root:
    python part_C/week14/run_ablation.py --chunks 13 --keep-ratio 0.5
    python part_C/week14/run_ablation.py --chunks 12 13 --keep-ratio 0.5

Requires Part_A/week6/thunderbird/chunks/*.txt + metadata.csv, and the
existing Part C sources in part_C/src/.  Alerts are ONLY used after selection.
No Qwen forward or full KV compression is performed here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'part_C' / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prepare_week6_thunderbird import make_inputs
from line_kv_compressor_position import load_positions
from ablation_core import (
    parse_chunk_source, prepare_combined, policies, select_policy,
    verify_partc_reference, evaluate_selection, summarize_chunks,
)


def load_alerts(path: Path) -> set[int]:
    result = set()
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['is_alert'] == '1':
                result.add(int(row['line_id']))
    return result


def load_attention(path_template: str | None, chunk_index: int) -> dict | None:
    """Optional REAL line-attention maps. Never synthesize absent attention.

    JSON format: {"anchor_line_id": {"previous_line_id": float, ...}, ...}
    For multiple chunks, use a template containing {chunk}, e.g.
        --attention-template 'attention/chunk{chunk}.json'
    """
    if not path_template:
        return None
    path = Path(path_template.replace('{chunk}', str(chunk_index)))
    if not path.is_file():
        raise FileNotFoundError(f'Attention 파일 없음: {path}')
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('Attention JSON은 딕셔너리여야 합니다')
    return {
        int(anchor): {int(line): float(score) for line, score in scores.items()}
        for anchor, scores in raw.items()
    }


def experiment_chunk(chunk_index: int, args) -> tuple[list[dict], dict]:
    # Existing Part A->C bridge. Position computed from ALL 15 parent chunks.
    # `make_inputs` also writes a label CSV, which is not opened until scoring
    # and selection of every policy have completed.
    chunk_dir = args.chunks_dir
    working = args.output_dir / 'prepared' / f'chunk{chunk_index}'
    files = make_inputs(chunk_dir, working, window_id=args.window_id,
                        chunk_index=chunk_index, model=args.model)
    token_file = Path(files['token_map_jsonl'])
    chunk = json.loads(next(x for x in token_file.read_text(encoding='utf-8').splitlines() if x.strip()))
    if chunk['window_idx'] != chunk_index:
        raise ValueError('Chunk 인덱스 불일치')

    with (chunk_dir / f'window_{args.window_id}_metadata.csv').open(
            newline='', encoding='utf-8-sig') as f:
        metadata = {r['chunk']: r for r in csv.DictReader(f)}
    meta = metadata[f'chunk{chunk_index}']
    first_line_id = int(meta['start_line'])
    nonstandard_lines = []
    source = parse_chunk_source(chunk['text'], first_line_id,
                                nonstandard_lines=nonstandard_lines)
    ids = list(dict.fromkeys(t['line_id'] for t in chunk['token_map']))
    if (len(ids) != int(meta['log_count']) or
            ids != list(range(first_line_id, int(meta['end_line']) + 1)) or
            any(i not in source for i in ids)):
        raise ValueError('원본 라인 ID와 Chunk 토큰 매핑 불일치')
    positions = load_positions(files['positions_csv'])
    for lid in ids:
        if lid not in positions or positions[lid]['node'] != source[lid]['user']:
            raise ValueError(f'위치 메타데이터 불일치 line_id={lid}')

    prepared = prepare_combined(
        chunk['token_map'], source, positions,
        distance_scale=args.distance_scale,
        attention_rows=load_attention(args.attention_template, chunk_index),
    )
    assert prepared['total_tokens'] == len(chunk['input_ids'])
    # A1 must be BITWISE IDENTICAL in selected IDs to existing Part C baseline.
    verify_partc_reference(prepared, keep_ratio=args.keep_ratio, seed=args.seed)
    variants = policies(position_gain=args.position_gain,
                        distance_gain=args.distance_gain,
                        attention_gain=args.attention_gain,
                        has_attention=prepared['has_attention'])
    selections = {}
    # We do not read the Alert label file until all selections are finalized.
    for name, coeffs in variants.items():
        selections[name] = select_policy(prepared, coeffs,
                                         keep_ratio=args.keep_ratio, seed=args.seed)

    alert_ids = load_alerts(Path(files['alert_labels_csv']))
    truth = alert_ids & set(ids)
    if len(truth) != int(meta['alert_count']):
        raise ValueError('Alert 라벨 수와 Chunk metadata가 다릅니다')
    results = []
    for name, selection in selections.items():
        ev = evaluate_selection(selection, prepared, truth)
        results.append({
            'chunk': chunk_index, 'method': name, 'weights': variants[name],
            'evaluation': ev,
        })
        if args.save_selections:
            path = args.output_dir / 'selections' / f'chunk{chunk_index}_{name}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            record = asdict(selection)
            record['method'] = name
            record['parent_window_id'] = args.window_id
            record['chunk_index'] = chunk_index
            record['note'] = '원본 토큰 위치; 실제 KV 압축은 별도 모델 입력/캐시 필요'
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {
        'chunk': chunk_index, 'tokens': len(chunk['token_map']),
        'lines': len(ids), 'alert_count': len(truth),
        'anchor_count': len(prepared['anchors']),
        'alert_anchor_overlap': len(truth & set(prepared['anchors'])),
        'positions_source': 'parent window, node x fixed-clock 1 hour',
        'attention_available': prepared['has_attention'],
        'partc_reference_verified': True,
        'nonstandard_log_count': len(nonstandard_lines),
        'nonstandard_log_lines': nonstandard_lines,
    }
    return results, manifest


def fmt(x: float | None) -> str:
    return 'N/A' if x is None else f'{x:.2%}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window-id', type=int, default=314927)
    parser.add_argument('--chunks', type=int, nargs='+', default=[13])
    parser.add_argument('--keep-ratio', type=float, default=0.5,
                        help='전체 원본 토큰 중 보존할 비율 (기본 0.5)')
    parser.add_argument('--chunks-dir', type=Path,
                        default=ROOT / 'Part_A/week6/thunderbird/chunks')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'part_C/week14/output')
    parser.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    parser.add_argument('--position-gain', type=float, default=0.2)
    parser.add_argument('--distance-gain', type=float, default=0.2)
    parser.add_argument('--attention-gain', type=float, default=0.2)
    parser.add_argument('--distance-scale', type=float, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--attention-template', default=None,
                        help='Optional real per-chunk line-attention JSON; can contain {chunk}')
    parser.add_argument('--save-selections', action='store_true',
                        help='Write full selected token indices for KV follow-up; large output')
    args = parser.parse_args()
    if not args.chunks or len(args.chunks) != len(set(args.chunks)) or min(args.chunks) < 0:
        parser.error('Chunk 번호는 중복 없는 0 이상의 정수여야 합니다')
    if not 0 < args.keep_ratio <= 1 or not math.isfinite(args.keep_ratio):
        parser.error('--keep-ratio는 (0,1] 이어야 합니다')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = []
    for chunk_index in args.chunks:
        result, metadata = experiment_chunk(chunk_index, args)
        rows.extend(result)
        manifest.append(metadata)
        print(f'chunk{chunk_index}: {metadata["tokens"]:,} tokens, '
              f'{metadata["lines"]} lines, {metadata["alert_count"]} Alerts, '
              f'{metadata["anchor_count"]} keyword Anchors')
        if metadata['nonstandard_log_count']:
            print(f'  [형식 확인] 비표준 로그 {metadata["nonstandard_log_count"]}개 '
                  f'(line_id: {[x["line_id"] for x in metadata["nonstandard_log_lines"][:10]]})')
        for record in result:
            m = record['evaluation']['metrics']
            print(f'  {record["method"]:<28} '
                  f'{fmt(m["overall_alert"]["recall"]):>7} overall  '
                  f'{fmt(m["non_keyword_anchor_alert"]["recall"]):>7} non-keyword  '
                  f'{fmt(m["middle_original_hour_alert"]["recall"]):>7} middle')
    summary = summarize_chunks(rows)
    payload = {
        'experiment': 'Part C multi-anchor + Part D position controlled ablation',
        'window_id': args.window_id, 'chunks': args.chunks,
        'keep_ratio': args.keep_ratio,
        'seed': args.seed, 'position_gain': args.position_gain,
        'distance_gain': args.distance_gain,
        'attention_gain': args.attention_gain,
        'distance_scale': args.distance_scale,
        'candidate_policy': 'ALL lines incl. anchors; no protected lines',
        'tie_break': 'SHA256(seed:line_id), same for all variants',
        'scoring': 'Greedy whole-line tokens, floor(total_tokens*keep_ratio), same across variants',
        'ground_truth_note': 'Original Thunderbird Alert labels used ONLY after scoring; NOT RCA evidence labels',
        'position_note': 'P=rank/(N-1), 1-P as hypothesis; node x full-hour, NOT chunk rank',
        'attention_note': 'A4 omitted unless REAL attention rows supplied. No fabricated attention.',
        'manifest': manifest, 'summary': summary, 'rows': rows,
    }
    path = args.output_dir / f'window{args.window_id}_ablation.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n== Micro / macro (Alert 있는 Chunk만 분모에 포함) ==')
    for item in summary:
        metrics = item['metrics']
        overall = metrics['overall_alert']
        middle = metrics['middle_original_hour_alert']
        non_keyword = metrics['non_keyword_anchor_alert']
        print(f'{item["method"]:<28} micro={fmt(overall["micro_recall"]):>7}, '
              f'macro={fmt(overall["macro_recall"]):>7}, '
              f'middle={fmt(middle["micro_recall"]):>7} (n={middle["total"]}), '
              f'non-keyword={fmt(non_keyword["micro_recall"]):>7} (n={non_keyword["total"]})')
    print(f'\nJSON 결과 저장: {path}')
    print('주의: Alert 대리 보존율입니다. 실제 원인·증거 보존율/모델 KV 압축은 아닙니다.')


if __name__ == '__main__':
    main()
