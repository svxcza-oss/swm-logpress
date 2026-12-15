"""Part C + Part D: controlled, line-level ablation on the SAME candidates.

Selection features from Part C: prepare_chunk_features() (multi-anchor).
Position from Part D: node x fixed 1-hour position rank/(N-1).
All policies use the SAME scoring/greedy selection/tie-break implementation.
Ground-truth Alert labels are never an input to preparation or selection.

This is an offline LINE/TOKEN selection experiment, NOT a Qwen KV forward pass.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chunk_line_selector import prepare_chunk_features, select_prepared_chunk
from line_kv_compressor import Selection, Weights


def parse_chunk_source(chunk_text: str, first_line_id: int, *,
                       nonstandard_lines: list[dict] | None = None) -> dict[int, dict]:
    """Parse clean Thunderbird chunk lines without silently dropping short records.

    Standard logs have 8 header tokens plus message text. Some valid logs
    contain no text after ``component:`` or have a shortened syslog header.
    The Part A bridge already guarantees timestamp/date/node for every line.
    Keep all lines and report nonstandard ones for a manual data-quality check.

    No Alert labels are inspected. For a short/ambiguous header we avoid
    inventing a component and retain available trailing text as content.
    """
    source = {}
    for offset, raw in enumerate(chunk_text.splitlines()):
        fields = raw.split(maxsplit=8)
        if len(fields) < 3:
            raise ValueError(
                f"Thunderbird 로그 기본 필드 부족: local line {offset} "
                f"(global line_id={first_line_id + offset})"
            )
        try:
            int(fields[0])
        except ValueError as exc:
            raise ValueError(f"UNIX timestamp 파싱 실패: local line {offset}") from exc

        if len(fields) >= 9:
            # Preserve the exact behavior of the original Week14 parser.
            component = re.sub(r":$", "", fields[7])
            content = fields[8]
        elif len(fields) == 8 and fields[7].endswith(":"):
            # The final field is 'component:' with no message after it.
            component = fields[7][:-1]
            content = ""
        else:
            # Incomplete/alternative Thunderbird header. Never discard a
            # log line or invent a component name; keep the remaining text.
            component = ""
            content = " ".join(fields[3:])

        if len(fields) < 9 and nonstandard_lines is not None:
            nonstandard_lines.append({
                "local_line": offset,
                "line_id": first_line_id + offset,
                "field_count": len(fields),
            })
        source[first_line_id + offset] = {
            "timestamp": fields[0],
            "user": fields[2],
            "component": component,
            "content": content,
        }
    return source


def prepare_combined(token_map: list[dict], source: Mapping[int, dict],
                     positions: Mapping[int, dict], *,
                     distance_scale: float = 1024.0,
                     attention_rows: dict | None = None) -> dict:
    """Compute Part C features once; attach Part D parent-window position.

    Position is *not* recomputed from chunk index.  N=1 is neutral (0.5),
    as was done in Week13; labels / Alert are not used.
    """
    base = prepare_chunk_features(token_map, source, attention_rows,
                                  distance_scale=distance_scale)
    for lid, f in base["features"].items():
        if lid not in positions:
            raise ValueError(f"원본 1시간 윈도우 position 누락: line_id={lid}")
        pos = positions[lid]
        if pos.get("node") != source[lid]["user"]:
            raise ValueError(f"노드 불일치: line_id={lid}")
        p = pos.get("position")
        if p is not None and (not isinstance(p, (int, float)) or
                              not math.isfinite(p) or not 0 <= p <= 1):
            raise ValueError(f"잘못된 위치값: line_id={lid}")
        f["position"] = p
        f["position_front"] = 0.5 if p is None else 1.0 - p
        f["position_back"] = 0.5 if p is None else p
    return base


def policies(*, position_gain: float = 0.2, distance_gain: float = 0.2,
             attention_gain: float = 0.2,
             has_attention: bool = False) -> OrderedDict[str, dict[str, float]]:
    """Add ONE nonzero coefficient at a time without rescaling prior ones.

    Original Part C structure+identifier baseline is .5 S + .5 I.
    The new position term is an explicit experimental hypothesis, not a
    validated coefficient in Part D.  Scaling does not affect comparisons
    between rows except through the newly added term.
    """
    for gain in (position_gain, distance_gain, attention_gain):
        if not math.isfinite(gain) or gain < 0:
            raise ValueError("추가 신호 가중치는 유한한 음이 아닌 수여야 합니다.")
    result = OrderedDict([
        ("P0_position_front", {"position_front": 1.0}),
        ("P1_position_back", {"position_back": 1.0}),
        ("A0_structure", {"structure": 0.5}),
        ("A1_plus_identifier", {"structure": 0.5, "identifier": 0.5}),
        ("A2_plus_position", {"structure": 0.5, "identifier": 0.5,
                              "position_front": position_gain}),
        ("A3_plus_anchor_distance", {"structure": 0.5, "identifier": 0.5,
                                      "position_front": position_gain,
                                      "anchor_distance": distance_gain}),
        ("D0_keyword_reference", {"keyword": 1.0}),
    ])
    if has_attention:
        result["A4_plus_attention"] = {
            "structure": 0.5, "identifier": 0.5,
            "position_front": position_gain, "anchor_distance": distance_gain,
            "attention": attention_gain,
        }
    return result


def select_policy(prepared: dict, coefficients: Mapping[str, float], *,
                  keep_ratio: float = 0.5, seed: int = 0) -> Selection:
    """Shared greedy selection for EVERY ablation policy.

    Equivalent to Part C's select_prepared_chunk: full-line candidates, same
    SHA256 seed tie breaker, no auto-protected lines, and floor(token budget).
    """
    if not math.isfinite(keep_ratio) or not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio는 (0,1] 이어야 합니다")
    if not coefficients:
        raise ValueError("점수 구성 항목이 비었습니다")
    groups = prepared["groups"]
    ids = list(groups)
    details = {}
    for lid in ids:
        f = prepared["features"][lid]
        score = 0.0
        for name, coefficient in coefficients.items():
            if name not in f:
                raise ValueError(f"알 수 없는 점수 성분: {name}")
            if not math.isfinite(coefficient) or coefficient < 0:
                raise ValueError("잘못된 점수 계수")
            value = f[name]
            if value is None or not math.isfinite(value):
                raise ValueError(f"점수 성분이 유한하지 않습니다: {name} / {lid}")
            score += coefficient * value
        details[lid] = dict(f, score=score, cost=len(groups[lid]))
    order = sorted(ids, key=lambda lid: (
        -details[lid]["score"],
        hashlib.sha256(f"{seed}:{lid}".encode()).hexdigest(),
    ))
    budget = math.floor(prepared["total_tokens"] * keep_ratio)
    chosen = set()
    used = 0
    for lid in order:
        cost = len(groups[lid])
        if used + cost <= budget:
            chosen.add(lid)
            used += cost
    kept = sorted(i for lid in chosen for i in groups[lid])
    return Selection(prepared["total_tokens"], budget,
                     [lid for lid in ids if lid in chosen], kept, [], details)


def verify_partc_reference(prepared: dict, *, keep_ratio: float, seed: int) -> None:
    """Prove A1 uses the original Part C selector's exact candidate/budget logic."""
    original = select_prepared_chunk(
        prepared, keep_ratio=keep_ratio, weights=Weights(0, 0.5, 0.5, 0),
        recency_mode="end", seed=seed, protect_first_line=False,
    )
    combined = select_policy(
        prepared, {"structure": 0.5, "identifier": 0.5},
        keep_ratio=keep_ratio, seed=seed,
    )
    if (original.selected_line_ids != combined.selected_line_ids or
            original.kept_token_indices != combined.kept_token_indices or
            original.budget_tokens != combined.budget_tokens):
        raise AssertionError("Part C 기존 기준선과 A1 선택 결과가 다릅니다")


def evaluate_selection(selection: Selection, prepared: dict,
                       alert_line_ids: set[int]) -> dict:
    """Evaluate only AFTER selection, never use labels as scoring features."""
    ids = set(prepared["groups"])
    if not alert_line_ids <= ids:
        raise ValueError("평가 정답에 Chunk 밖의 line_id가 포함되었습니다")
    anchors = set(prepared["anchors"])
    middle = {lid for lid in alert_line_ids if (
        prepared["features"][lid]["position"] is not None and
        0.25 <= prepared["features"][lid]["position"] <= 0.75
    )}
    # The final Anchor is in chronological token-map order, not numeric ID order.
    ordered_ids = list(prepared["groups"])
    last_anchor_index = max((i for i, lid in enumerate(ordered_ids) if lid in anchors),
                            default=-1)
    after_last = set(ordered_ids[last_anchor_index + 1:]) & alert_line_ids if last_anchor_index >= 0 else set()
    cohorts = {
        "overall_alert": alert_line_ids,
        "non_keyword_anchor_alert": alert_line_ids - anchors,
        "middle_original_hour_alert": middle,
        "after_last_anchor_alert": after_last,
    }
    kept = set(selection.selected_line_ids)
    metrics = {}
    for name, truth in cohorts.items():
        retained = truth & kept
        metrics[name] = {
            "total": len(truth), "kept": len(retained),
            "recall": len(retained) / len(truth) if truth else None,
            "missed_ids": sorted(truth - kept),
        }
    return {
        "metrics": metrics,
        "used_tokens": selection.used_tokens,
        "budget_tokens": selection.budget_tokens,
        "total_tokens": selection.total_tokens,
        "used_ratio": selection.used_tokens / selection.total_tokens,
        "selected_lines": len(selection.selected_line_ids),
        "selected_line_ids": selection.selected_line_ids,
    }


def summarize_chunks(rows: list[dict]) -> list[dict]:
    """Chunk-level macro / line-level micro. Empty hardcase cohorts stay N/A."""
    by_method = list(dict.fromkeys(row["method"] for row in rows))
    summary = []
    for method in by_method:
        subset = [r for r in rows if r["method"] == method]
        metric_names = list(subset[0]["evaluation"]["metrics"])
        metrics = {}
        for key in metric_names:
            counts = [r["evaluation"]["metrics"][key] for r in subset]
            valid = [c for c in counts if c["total"] > 0]
            denominator = sum(c["total"] for c in valid)
            metrics[key] = {
                "total": denominator,
                "kept": sum(c["kept"] for c in valid),
                "micro_recall": sum(c["kept"] for c in valid) / denominator if denominator else None,
                "macro_recall": sum(c["recall"] for c in valid) / len(valid) if valid else None,
                "positive_chunks": len(valid),
                "total_chunks": len(counts),
            }
        summary.append({
            "method": method,
            "metrics": metrics,
            "mean_used_ratio": sum(r["evaluation"]["used_ratio"] for r in subset) / len(subset),
        })
    return summary
