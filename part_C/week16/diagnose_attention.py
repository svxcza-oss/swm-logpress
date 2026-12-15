"""Week14 attention diagnostics: capture once, replay identical selector offline.

No changes to the existing compressor. Labels are evaluated only after selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from ablation_core import policies, select_policy
from summarize_32k_result import _load_full_labels

A3 = 'A3_plus_anchor_distance'
A4 = 'A4_plus_attention'
RATIOS = (0.5, 0.3, 0.1)
GAINS = (0., 0.2, 0.5, 1., 2., 5., 10.)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def capture(snapshot, argv):
    import run_real_kv_blockwise as runner
    if argv and argv[0] == '--':
        argv = argv[1:]
    args = runner.parse_args(argv)
    if snapshot.exists():
        raise FileExistsError(f'{snapshot} exists; use a new snapshot path')
    if args.output.exists():
        raise FileExistsError(f'{args.output} exists; use a NEW run output path')
    original_attach = runner.attach_attention_to_lines

    def attach_and_save(prepared, token_scores):
        prepared = original_attach(prepared, token_scores)
        payload = {
            'format': 1,
            'config': {
                'model': args.model, 'source': str(args.subchunk_path),
                'source_sha256': hashlib.sha256(args.subchunk_path.read_bytes()).hexdigest(),
                'seed': args.seed, 'position_gain': args.position_gain,
                'distance_gain': args.distance_gain, 'attention_gain': args.attention_gain,
                'distance_scale': args.distance_scale, 'prefill_step': args.prefill_step,
                'block_size': args.block_size, 'query_limit': args.query_limit,
            },
            'prepared': prepared,
        }
        write_json(snapshot, payload)
        print(f'Attention feature snapshot saved: {snapshot}', flush=True)
        return prepared

    runner.attach_attention_to_lines = attach_and_save
    try:
        runner.main(argv)
    finally:
        runner.attach_attention_to_lines = original_attach
    if not snapshot.is_file():
        raise RuntimeError('Feature capture did not run')


def load_snapshot(path):
    snap = json.loads(path.read_text(encoding='utf-8'))
    if snap['format'] != 1:
        raise ValueError('Unsupported snapshot format')
    p = snap['prepared']
    for field in ('groups', 'features'):
        p[field] = {int(k): v for k, v in p[field].items()}
    ids = set(p['groups'])
    if not ids or ids != set(p['features']):
        raise ValueError('Candidate mismatch')
    tokens = [i for group in p['groups'].values() for i in group]
    if sorted(tokens) != list(range(p['total_tokens'])) or any(not g for g in p['groups'].values()):
        raise ValueError('Token groups do not partition the input')
    for f in p['features'].values():
        for name in ('structure', 'identifier', 'position_front', 'anchor_distance', 'attention', 'attention_raw'):
            if not math.isfinite(f[name]):
                raise ValueError(f'Nonfinite feature: {name}')
        if not 0 <= f['attention'] <= 1:
            raise ValueError('Attention outside min-max range')
    return snap


def percentile(values, q):
    s = sorted(values)
    idx = (len(s)-1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    return s[lo] + (s[hi]-s[lo]) * (idx-lo)


def stats(values):
    return dict(min=min(values), median=statistics.median(values), p90=percentile(values,.9),
                p99=percentile(values,.99), max=max(values), mean=statistics.mean(values))


def scores_and_ranks(p, coeff, seed):
    scores = {lid: sum(w*p['features'][lid][k] for k,w in coeff.items()) for lid in p['groups']}
    order = sorted(scores, key=lambda lid: (-scores[lid], hashlib.sha256(f'{seed}:{lid}'.encode()).hexdigest()))
    return scores, {lid: rank for rank,lid in enumerate(order,1)}


def reference_checks(paths, snap, replays):
    checks = []
    c = snap['config']
    for path in paths:
        r = json.loads(path.read_text(encoding='utf-8'))
        keep = float(r['keep_ratio'])
        if keep not in RATIOS:
            raise ValueError(f'Unexpected keep ratio in {path}')
        keys = {'model':'model', 'source':'source', 'position_gain':'position_gain',
                'distance_gain':'distance_gain', 'attention_gain':'attention_gain',
                'prefill_step':'prefill_step', 'attention_block_size':'block_size',
                'attention_query_limit':'query_limit'}
        mismatches = [k for k,v in keys.items() if r.get(k) != c[v]]
        if r['original_tokens'] != snap['prepared']['total_tokens']:
            mismatches.append('original_tokens')
        meta = r['line_metadata']
        if set(snap['prepared']['groups']) != set(range(int(meta['first_line_id']),int(meta['last_line_id'])+1)):
            mismatches.append('line_metadata')
        if mismatches:
            raise ValueError(f'{path}: reference config mismatch: {mismatches}')
        for policy, gain in ((A3, 0.),(A4, c['attention_gain'])):
            actual = replays[(keep,gain)]
            prev = set(r['ablation'][policy]['selected_line_ids'])
            current = set(actual.selected_line_ids)
            checks.append({'file': str(path), 'policy': policy, 'keep_ratio': keep,
                           'identical': prev == current and r['ablation'][policy]['kept_tokens'] == len(actual.kept_token_indices),
                           'new_only': sorted(current-prev),'old_only':sorted(prev-current)})
    return checks


def analyze(snapshot, labels, refs, out):
    snap = load_snapshot(snapshot)
    p,c = snap['prepared'],snap['config']
    ids = list(p['groups'])
    truth = _load_full_labels(labels,set(ids))
    if not truth:
        raise ValueError('No positive labels; retention undefined')
    seed = c['seed']
    base = policies(position_gain=c['position_gain'], distance_gain=c['distance_gain'],
                    has_attention=True)[A3]
    gain0 = c['attention_gain']
    gains = sorted(set(GAINS + (gain0,)))
    coefs = {w: dict(base, attention=w) for w in gains}
    coefs[0.] = dict(base)
    score_rank = {w: scores_and_ranks(p,coef,seed) for w,coef in coefs.items()}
    raw = [p['features'][lid]['attention_raw'] for lid in ids]
    norm = [p['features'][lid]['attention'] for lid in ids]
    dist = {'attention_raw':stats(raw), 'attention_normalized':stats(norm)}
    for k,w in dict(base, attention=gain0).items():
        dist[f'weighted_{k}'] = stats([w*p['features'][lid][k] for lid in ids])
    dist['A3_score'] = stats(list(score_rank[0.][0].values()))
    dist['A4_score'] = stats(list(score_rank[gain0][0].values()))
    replays = {(ratio,w):select_policy(p,coef,keep_ratio=ratio,seed=seed)
               for ratio in RATIOS for w,coef in coefs.items()}
    checks = reference_checks(refs,snap,replays)
    rows = []
    line_rows = []
    selected_sets = {k:set(s.selected_line_ids) for k,s in replays.items()}
    for ratio in RATIOS:
        baseline = selected_sets[(ratio,0.)]
        for w in gains+['attention_only']:
            s = replays[(ratio,w)] if w != 'attention_only' else select_policy(p,{'attention':1.},keep_ratio=ratio,seed=seed)
            chosen = set(s.selected_line_ids)
            new, removed = chosen-baseline,baseline-chosen
            rows.append(dict(compression_target=round(100*(1-ratio)), keep_ratio=ratio,
                             attention_gain=w, selected_tokens=len(s.kept_token_indices),
                             selected_lines=len(chosen), alert_kept=len(chosen&truth),alert_total=len(truth),
                             alert_retention_pct=100*len(chosen&truth)/len(truth),
                             jaccard_pct=100*len(baseline&chosen)/len(baseline|chosen) if baseline|chosen else 100.,
                             new_lines=len(new),removed_lines=len(removed),
                             new_alerts=len(new&truth),removed_alerts=len(removed&truth),
                             new_ids=sorted(new),removed_ids=sorted(removed),
                             selected_line_ids=sorted(chosen)))
    for lid in ids:
        f=p['features'][lid]
        row={'line_id':lid,'is_alert':int(lid in truth),'token_cost':len(p['groups'][lid]),
             **{k:f[k] for k in base},'attention_raw':f['attention_raw'],'attention_norm':f['attention'],
             **{f'weighted_{k}':f[k]*w for k,w in base.items()},'attention_contribution':gain0*f['attention'],
             'A3_score':score_rank[0.][0][lid],'A4_score':score_rank[gain0][0][lid],
             'A3_rank':score_rank[0.][1][lid],'A4_rank':score_rank[gain0][1][lid],
             'rank_change_A3_minus_A4':score_rank[0.][1][lid]-score_rank[gain0][1][lid]}
        for ratio in RATIOS:
            target=round(100*(1-ratio))
            for w in gains:
                row[f'c{target}_gain_{w:g}_selected']=int(lid in selected_sets[(ratio,w)])
        line_rows.append(row)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'line_scores.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(line_rows[0])); writer.writeheader();writer.writerows(line_rows)
    with (out/'weight_sweep.csv').open('w',newline='',encoding='utf-8') as f:
        fields=[k for k in rows[0] if k not in ('selected_line_ids',)]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    rank_changed = sum(score_rank[0.][1][lid] != score_rank[gain0][1][lid] for lid in ids)
    report={'config':c,'source_lines':len(ids),'source_tokens':p['total_tokens'],'alert_total':len(truth),
            'distributions':dist,'rank_changed_at_original_gain':rank_changed,
            'reference_checks':checks,'sweep':rows,
            'note':'Offline selection only; no new physical compression or decode for each sweep point. Alert is a proxy.'}
    write_json(out/'attention_diagnostics.json',report)
    md=['# Week14 attention diagnostics','',f'- Lines / tokens / Alert: {len(ids)} / {p["total_tokens"]} / {len(truth)}',
        f'- A3 coefficients: `{base}`; original A4 gain: {gain0}',
        f'- Rank changed at original gain: {rank_changed}/{len(ids)} (including deterministic tie-break)',
        '- Alert is a proxy, not RCA cause/evidence ground truth. Sweep is offline, not a physical KV/forward test.', '',
        '## Historical replay checks','']
    if checks:
        md += [f'- {Path(ch["file"]).name} {ch["policy"]}: {"MATCH" if ch["identical"] else "MISMATCH"}' for ch in checks]
        if not all(ch['identical'] for ch in checks):
            md += ['', '**WARNING: historical selection differs; investigate reproducibility before comparing against prior runs.**']
    else:
        md += ['- No historical reference files supplied.']
    md += ['', '## Score distributions','', '| Feature | Min | Median | P90 | P99 | Max | Mean |','|---|---:|---:|---:|---:|---:|---:|']
    for k,values in dist.items():
        md.append('| '+k+' | '+' | '.join(f'{values[key]:.6g}' for key in ('min','median','p90','p99','max','mean'))+' |')
    md += ['', '## Same selector, different Attention gains','', '| Target compression | Gain | Tokens | Lines | Alert recall | Jaccard vs A3 | Added / removed lines | Added / removed Alerts |', '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        md.append(f'| {r["compression_target"]}% | {r["attention_gain"]} | {r["selected_tokens"]} | {r["selected_lines"]} | {r["alert_kept"]}/{r["alert_total"]} ({r["alert_retention_pct"]:.2f}%) | {r["jaccard_pct"]:.2f}% | {r["new_lines"]}/{r["removed_lines"]} | {r["new_alerts"]}/{r["removed_alerts"]} |')
    md += ['', 'Do not select a final gain using this one chunk. Test fixed candidates on independent chunks/datasets.']
    report_text='\n'.join(md)+'\n'
    (out/'attention_diagnostics.md').write_text(report_text,encoding='utf-8')
    print(report_text)
    print(f'Saved CSV, JSON, MD to {out}')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    cap=sub.add_parser('capture');cap.add_argument('--snapshot',type=Path,required=True);cap.add_argument('runner_args',nargs=argparse.REMAINDER)
    ana=sub.add_parser('analyze');ana.add_argument('--snapshot',type=Path,required=True);ana.add_argument('--labels',type=Path,required=True);ana.add_argument('--reference',type=Path,nargs='*',default=[]);ana.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='capture':capture(a.snapshot,a.runner_args)
    else:analyze(a.snapshot,a.labels,a.reference,a.out)


if __name__=='__main__':
    main()
