"""Summarize a real KV experiment JSON; optional independently supplied Alert labels.

This script NEVER changes selector results and NEVER substitutes token/line ratios for
RCA ground-truth cause/evidence retention. It uses only Python stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def pct(numerator: int | float, denominator: int | float) -> str:
    return f"{100 * numerator / denominator:.2f}%" if denominator else "N/A"


def _load_full_labels(path: Path, expected_ids: set[int]) -> set[int]:
    """Require a labeled is_alert value for *every* source log line, not sparse positives."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if not {"line_id", "is_alert"}.issubset(r.fieldnames or []):
            raise ValueError("Label CSV must include line_id,is_alert fields")
        labels: dict[int, int] = {}
        for row in r:
            idx = int(row["line_id"])
            if idx not in expected_ids:
                continue
            if idx in labels:
                raise ValueError(f"Duplicated line_id in label CSV: {idx}")
            val = int(row["is_alert"])
            if val not in (0, 1):
                raise ValueError(f"is_alert must be 0 or 1 for line_id={idx}")
            labels[idx] = val
    missing = expected_ids - labels.keys()
    if missing:
        raise ValueError(
            f"Label CSV does not cover all {len(expected_ids)} input lines; "
            f"missing {len(missing)} (e.g. {sorted(missing)[:5]}). "
            "Do not report retention from an incomplete denominator."
        )
    return {idx for idx, is_alert in labels.items() if is_alert == 1}


def evaluate(result: dict, labels: Path | None = None) -> tuple[dict, list[dict]]:
    original = int(result["original_tokens"])
    policy = result["policy_compressed"]
    ablation = result["ablation"]
    chosen = ablation[policy]
    kept = int(result["physical_keep_tokens"])
    if kept != int(chosen["kept_tokens"]):
        raise ValueError("Selected policy token count differs from physical kept token count")
    if kept <= 0 or kept >= original:
        raise ValueError("Invalid token compression counts")

    meta = result["line_metadata"]
    first = int(meta["first_line_id"])
    last = int(meta["last_line_id"])
    num_lines = int(meta["lines"])
    expected_ids = set(range(first, last + 1))
    if len(expected_ids) != num_lines:
        raise ValueError("Source line range and line_metadata count differ")

    selected = {int(x) for x in chosen["selected_line_ids"]}
    if len(selected) != len(chosen["selected_line_ids"]):
        raise ValueError("Duplicated line ids in selected policy")
    if not selected <= expected_ids:
        raise ValueError("Selected IDs fall outside the original input line range")
    if len(selected) != int(chosen["kept_lines"]):
        raise ValueError("Selected log line count inconsistent")

    kv_before = int(result["kv_before_bytes"])
    kv_after = int(result["kv_after_bytes"])
    if not (0 < kv_after < kv_before):
        raise ValueError("Invalid physical K/V byte counts")

    alert_set = _load_full_labels(labels, expected_ids) if labels else None
    rows = []
    for name, ab in ablation.items():
        ids = {int(x) for x in ab["selected_line_ids"]}
        if not ids <= expected_ids:
            raise ValueError(f"Ablation {name}: selected line ids outside source")
        row = {
            "policy": name,
            "kept_tokens": int(ab["kept_tokens"]),
            "kept_lines": len(ids),
            "alert_kept": None,
            "alert_total": None,
        }
        if alert_set is not None:
            row["alert_kept"] = len(ids & alert_set)
            row["alert_total"] = len(alert_set)
        rows.append(row)

    a3 = {int(x) for x in ablation["A3_plus_anchor_distance"]["selected_line_ids"]}
    a4 = {int(x) for x in ablation["A4_plus_attention"]["selected_line_ids"]}
    summary = {
        "model": result["model"],
        "source": result["source"],
        "policy": policy,
        "original_tokens": original,
        "selected_tokens": kept,
        "token_keep_ratio": pct(kept, original),
        "token_compression_ratio": pct(original - kept, original),
        "original_lines": num_lines,
        "selected_lines": len(selected),
        "line_selection_ratio": pct(len(selected), num_lines),
        "kv_before_mib": kv_before / 2**20,
        "kv_after_mib": kv_after / 2**20,
        "kv_reduction": pct(kv_before-kv_after, kv_before),
        "decode_ok": result["decode_ok"],
        "attention_mode": result.get("attention_mode", "unknown"),
        "alert_retention": (
            f"{len(selected & alert_set)}/{len(alert_set)} = "
            f"{pct(len(selected & alert_set),len(alert_set))}"
            if alert_set is not None else "NOT MEASURED (no labels)"
        ),
        "rca_retention": "NOT MEASURED (no RCA cause/evidence labels)",
        "a3_a4_same_selected_lines": a3 == a4,
        "a4_only_line_ids": sorted(a4 - a3),
        "a3_only_line_ids": sorted(a3 - a4),
    }
    return summary, rows


def format_report(summary: dict, rows: list[dict]) -> str:
    s = summary
    out = [
        "# KV Cache experiment metrics (JSON-derived)", "",
        f"- Model: `{s['model']}`",
        f"- Source: `{s['source']}`",
        f"- Physical compression policy: `{s['policy']}`",
        f"- Original / selected tokens: **{s['original_tokens']:,} / {s['selected_tokens']:,}**",
        f"- Token compression: **{s['token_compression_ratio']}** (keep: {s['token_keep_ratio']})",
        f"- Original / selected lines: **{s['original_lines']} / {s['selected_lines']}** "
        f"(line selection: {s['line_selection_ratio']}; NOT RCA retention)",
        f"- Physical K/V bytes: **{s['kv_before_mib']:.1f} → {s['kv_after_mib']:.1f} MiB** "
        f"(reduction: {s['kv_reduction']})",
        f"- One-token decode: **{s['decode_ok']}**",
        f"- Attention mode: `{s['attention_mode']}`",
        f"- Alert retention (proxy): **{s['alert_retention']}**",
        f"- RCA cause/evidence retention (official KPI): **{s['rca_retention']}**",
        f"- A3/A4 identical selected line IDs: **{s['a3_a4_same_selected_lines']}**",
        f"- A4-only IDs: `{s['a4_only_line_ids']}`; A3-only IDs: `{s['a3_only_line_ids']}`",
        "", "## Ablation selection", "",
        "| Policy | Selected tokens | Selected lines | Alert retention (proxy) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        alert = "NOT MEASURED" if r["alert_kept"] is None else (
            f'{r["alert_kept"]}/{r["alert_total"]} ({pct(r["alert_kept"],r["alert_total"])})'
        )
        out.append(f'| {r["policy"]} | {r["kept_tokens"]:,} | {r["kept_lines"]} | {alert} |')
    out += [
        "", "> Alert is only a proxy; not equivalent to RCA ground-truth cause/evidence retention.",
        "> The original run did not serialize MPS memory or performance peaks; "
        "consult REAL_KV_32K_PROGRESS.md for terminal-log checkpoints.", "",
    ]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--labels", type=Path, help="Optional complete line_id,is_alert CSV")
    p.add_argument("--output-md", type=Path, help="Optional generated markdown result")
    args = p.parse_args()
    data = json.loads(args.result.read_text(encoding="utf-8"))
    summary, rows = evaluate(data, args.labels)
    report = format_report(summary, rows)
    print(report)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report, encoding="utf-8")
        print(f"\nSaved: {args.output_md}")


if __name__ == "__main__":
    main()
