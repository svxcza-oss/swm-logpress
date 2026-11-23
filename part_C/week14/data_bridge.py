"""Verified Week14 8K data alignment and real DynamicCache index_select helpers.

Bundled for independent Week15 integration; does not require the older 8K ZIP.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "part_C" / "src"
WEEK14 = ROOT / "part_C" / "week14"
for path in (str(SRC), str(WEEK14)):
    if path not in sys.path:
        sys.path.insert(0, path)


def locate_subchunk(parent_text: str, sub_text: str, first_line_id: int,
                    *, override_start: int | None = None) -> list[int]:
    """Map original subchunk lines to unique, contiguous parent chunk global IDs.

    This is a TEXT identity check, not a label/answer-guided alignment. Full
    line comparison tolerates a missing final newline in a subchunk file.
    """
    parent = parent_text.splitlines()
    subset = sub_text.splitlines()
    if not subset:
        raise ValueError("Subchunk 내용이 비어 있습니다.")
    if override_start is not None:
        offset = override_start - first_line_id
        if offset < 0 or offset + len(subset) > len(parent) or parent[offset:offset+len(subset)] != subset:
            raise ValueError("--start-line-id 위치가 원본 Chunk 텍스트와 일치하지 않습니다.")
        return list(range(override_start, override_start+len(subset)))
    starts = [i for i in range(len(parent) - len(subset) + 1)
              if parent[i:i+len(subset)] == subset]
    if not starts:
        raise ValueError("Subchunk 연속 라인들이 원본 Chunk에서 발견되지 않습니다. 파일 또는 줄바꿈 확인 필요")
    if len(starts) > 1:
        raise ValueError("원본 Chunk 내 중복된 동일 Subchunk를 찾았습니다. --start-line-id로 지정해 주세요")
    start = first_line_id + starts[0]
    return list(range(start, start+len(subset)))


def build_token_map(text: str, line_ids: list[int], tokenizer) -> tuple[list[int], list[dict]]:
    """Tokenize EXACT model text with offsets and assign each token to one log line."""
    lines = text.splitlines(keepends=True)
    if len(lines) != len(line_ids):
        raise ValueError(f"Subchunk 라인 수 불일치: {len(lines)} vs {len(line_ids)}")
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("오프셋 매핑을 위해 Fast tokenizer가 필요합니다")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    starts, ends = [], []
    point = 0
    for line in lines:
        starts.append(point)
        point += len(line)
        ends.append(point)
    mapping = []
    for idx, ((start, end), tid) in enumerate(zip(offsets, ids)):
        local = bisect.bisect_right(starts, start)-1
        if start >= end or local < 0 or local >= len(lines) or end > ends[local]:
            raise ValueError(f"라인 경계를 넘는 토큰: idx={idx}, offset=({start},{end}). "
                             "원본 토큰↔라인 매핑을 임의로 수정하지 않았습니다")
        mapping.append({"token_idx": idx, "token_id": int(tid),
                        "line_id": line_ids[local]})
    if not mapping or len(mapping) != len(ids) or set(x["line_id"] for x in mapping) != set(line_ids):
        raise ValueError("일부 로그 라인에 토큰이 없거나 토큰 매핑에 문제가 있습니다")
    return ids, mapping


def load_parent_and_positions(chunks_dir: Path, parent_chunk: int,
                              window_id: int, positions_path: Path | None,
                              *, prepared_dir: Path) -> tuple[str, int, dict, Path]:
    metadata_path = chunks_dir / f"window_{window_id}_metadata.csv"
    with metadata_path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["chunk"]: r for r in csv.DictReader(f)}
    row = rows[f"chunk{parent_chunk}"]
    first_line_id = int(row["start_line"])
    parent_path = chunks_dir / f"window_{window_id}_chunk{parent_chunk}.txt"
    parent = parent_path.read_text(encoding="utf-8")
    if len(parent.splitlines()) != int(row["log_count"]):
        raise ValueError("Parent Chunk 라인 수와 메타데이터가 불일치합니다")

    candidates = ([positions_path] if positions_path is not None else [
        prepared_dir / f"chunk{parent_chunk}" / f"window_{window_id}_positions.csv",
        SRC / "output" / f"week6_{window_id}" / f"window_{window_id}_positions.csv",
    ])
    position_file = next((p for p in candidates if p is not None and p.is_file()), None)
    if position_file is None:
        raise FileNotFoundError(
            "원본 1시간 위치값 CSV가 없습니다. Week14 Ablation을 먼저 실행하거나 "
            "--positions-csv로 지정하세요.\n후보 경로: " + ", ".join(map(str,candidates)))
    from line_kv_compressor_position import load_positions
    return parent, first_line_id, load_positions(position_file), position_file


def prepare_subchunk(tokenizer, sub_text: str, parent_text: str, first_line_id: int,
                     positions: dict, *, start_line_id: int | None,
                     distance_scale: float) -> tuple[list[int], dict, dict]:
    from ablation_core import parse_chunk_source, prepare_combined
    line_ids = locate_subchunk(parent_text, sub_text, first_line_id, override_start=start_line_id)
    ids, token_map = build_token_map(sub_text, line_ids, tokenizer)
    source = parse_chunk_source(sub_text, line_ids[0])
    if set(source) != set(line_ids):
        raise AssertionError("원본 로그 파서와 line_id 매핑이 불일치합니다")
    prepared = prepare_combined(token_map, source, positions,
                                distance_scale=distance_scale, attention_rows=None)
    if prepared["total_tokens"] != len(ids):
        raise AssertionError("토큰 길이 불일치")
    return ids, prepared, {"first_line_id": line_ids[0],
                           "last_line_id": line_ids[-1], "lines": len(line_ids),
                           "anchors": len(prepared["anchors"])}


def selected_indices(prepared: dict, name: str, *, keep_ratio: float,
                     position_gain: float, distance_gain: float, seed: int) -> tuple[list[int], object]:
    from ablation_core import policies, select_policy
    available = policies(position_gain=position_gain, distance_gain=distance_gain,
                         has_attention=False)
    if name not in available:
        raise ValueError(f"지원하지 않는 신호: {name}. 가능한 값: {list(available)}")
    selection = select_policy(prepared, available[name], keep_ratio=keep_ratio, seed=seed)
    indices = selection.kept_token_indices
    if not indices or any(i < 0 or i >= prepared["total_tokens"] for i in indices):
        raise ValueError("잘못된 보존 토큰 인덱스")
    if indices != sorted(set(indices)):
        raise ValueError("보존 토큰 인덱스가 정렬/중복 제거되지 않았습니다")
    if len(indices) != selection.used_tokens:
        raise AssertionError("선택 token count 불일치")
    return indices, selection


def cache_statistics(cache) -> tuple[int, list[tuple[int,int,int,int]]]:
    """Physical tensor bytes; shape (batch, KV heads, tokens, head_dim)."""
    layers = getattr(cache, "layers", None)
    if not layers:
        raise RuntimeError("DynamicCache.layers를 찾지 못했습니다. transformers 버전 확인 필요")
    size = 0
    shapes = []
    for i, layer in enumerate(layers):
        if not hasattr(layer, "keys") or not hasattr(layer, "values"):
            raise TypeError(f"Layer {i}에 .keys/.values가 없습니다: {type(layer).__name__}")
        k, v = layer.keys, layer.values
        if k is None or v is None or k.ndim != 4 or k.shape != v.shape:
            raise ValueError(f"Layer {i} K/V 텐서 형상 오류")
        shapes.append(tuple(k.shape))
        size += k.numel()*k.element_size() + v.numel()*v.element_size()
    return size, shapes


def compress_dynamic_cache(cache, keep: list[int], *, expected_length: int) -> tuple[int, int]:
    """Real index_select on every Qwen DynamicLayer's K and V in dim=2."""
    import torch
    before, shapes = cache_statistics(cache)
    if not all(shape[2] == expected_length for shape in shapes):
        raise ValueError("Prefill 캐시 길이가 원본 토큰 수와 일치하지 않습니다")
    if not keep or keep != sorted(set(keep)) or keep[-1] >= expected_length:
        raise ValueError("압축 인덱스가 정렬·유효범위 조건을 만족하지 않습니다")
    for layer in cache.layers:
        index = torch.tensor(keep, dtype=torch.long, device=layer.keys.device)
        old_k, old_v = layer.keys, layer.values
        # Physical new allocations. There is no full dense attention matrix.
        layer.keys = old_k.index_select(2, index).contiguous()
        layer.values = old_v.index_select(2, index).contiguous()
        del old_k, old_v, index
    after, compressed_shapes = cache_statistics(cache)
    if not all(shape[2] == len(keep) for shape in compressed_shapes):
        raise AssertionError("실제 KV Cache 길이 감소가 확인되지 않습니다")
    if after >= before:
        raise AssertionError("실제 K/V 텐서 크기가 감소하지 않았습니다")
    return before, after


def memory_info(device: str) -> str:
    import torch
    if device == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return f"MPS allocated={torch.mps.current_allocated_memory()/2**20:.1f} MiB"
    if device == "cuda":
        return f"CUDA allocated={torch.cuda.memory_allocated()/2**20:.1f} MiB"
    return "CPU device (GPU memory unavailable)"


