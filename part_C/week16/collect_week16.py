#!/usr/bin/env python3
"""Archive the actual locally executed Week14/16 code and outputs, without editing or staging existing Git files."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.home()/'projects/swm-logpress')
    p.add_argument('--baseline', type=Path, default=Path.home()/'projects/logpress-baseline-mps.MAN2Uf')
    a = p.parse_args()
    repo, base = a.repo.resolve(), a.baseline.resolve()
    here = Path(__file__).resolve().parent
    dest = repo/'part_C/week16'
    top = subprocess.check_output(['git','-C',str(repo),'rev-parse','--show-toplevel'],text=True).strip()
    if Path(top).resolve() != repo:
        raise SystemExit('Expected repository root: '+str(repo))
    if base.is_relative_to(repo) or repo.is_relative_to(base):
        raise SystemExit('Baseline experiment must be outside the original repository.')
    if dest.exists():
        raise SystemExit(f'{dest} already exists. No files changed. Inspect it before merging this snapshot.')
    w = repo/'part_C/week14'
    files = {}
    def add(src, rel):
        if rel in files:
            raise ValueError('Duplicate target: '+rel)
        files[rel] = src
    for name in ('README.md','REPRODUCE.md','collect_week16.py'):
        add(here/name, name)
    for name in ('run_real_kv_blockwise.py','blockwise_attention.py','data_bridge.py','ablation_core.py',
                 'run_ablation.py','summarize_32k_result.py','diagnose_attention.py',
                 'test/test_blockwise_integration.py','test/test_ablation.py'):
        add(w/name, name)
    for name in ('7b_fp16_32k','7b_fp16_32k_c70','7b_fp16_32k_c90'):
        for suffix in ('.json','_metrics.md'):
            add(w/'output'/(name+suffix), 'output/'+name+suffix)
    for name in ('chunk13_alert_labels.csv','chunk13_features.json','7b_fp16_32k_diagnostic.json'):
        add(w/'output'/name, 'output/'+name)
    for name in ('attention_diagnostics.md','attention_diagnostics.json','line_scores.csv','weight_sweep.csv'):
        add(w/'output/attention_diagnostics'/name, 'output/attention_diagnostics/'+name)
    for name in ('run_partd_baselines_mps.py','run_partd_baselines_mps_v2.py'):
        add(base/name, 'baseline/'+name)
    add(base/'output/partd_baseline_32k_v2.json','output/partd_baseline_32k_v2.json')
    missing = [str(src) for src in files.values() if not src.is_file()]
    if missing:
        raise SystemExit('Required files missing; no snapshot written:\n'+'\n'.join(missing))
    # Verify observed results against the actual artifact, not newly simulated metrics.
    with files['output/chunk13_alert_labels.csv'].open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    labels = {int(r['line_id']):int(r['is_alert']) for r in rows}
    if len(rows)!=289 or set(labels)!=set(range(5589,5878)) or set(labels.values())-{0,1} or sum(labels.values())!=54:
        raise SystemExit('Chunk13 label mismatch')
    truth = {k for k,v in labels.items() if v}
    for name, ratio, count, lines, kept in [('7b_fp16_32k',.5,16357,115,54),('7b_fp16_32k_c70',.3,9803,69,30),('7b_fp16_32k_c90',.1,3245,23,11)]:
        r = read_json(files['output/'+name+'.json'])
        ids = set(r['ablation']['A4_plus_attention']['selected_line_ids'])
        a3 = set(r['ablation']['A3_plus_anchor_distance']['selected_line_ids'])
        assert r['original_tokens']==32727 and r['physical_keep_tokens']==count and r['decode_ok'] is True
        assert r['keep_ratio']==ratio and r['policy_compressed']=='A4_plus_attention'
        assert len(ids)==lines and ids==a3 and len(ids&truth)==kept and ids<=set(labels)
    report = read_json(files['output/attention_diagnostics/attention_diagnostics.json'])
    assert len(report['reference_checks'])==6 and all(x['identical'] for x in report['reference_checks'])
    assert len(report['sweep'])==24 and report['alert_total']==54 and report['source_tokens']==32727
    b = read_json(files['output/partd_baseline_32k_v2.json'])
    assert b['tokens']==32727 and b['alerts']==54 and b['lines']==289 and b['physical_compression_tested'] is False
    expected = {('ObservedAttention',.5):17, ('H2O',.5):18, ('ObservedAttention',.7):11, ('H2O',.7):11, ('ObservedAttention',.9):5, ('H2O',.9):5}
    assert len(b['results'])==6
    assert {(x['baseline'],round(x['compression'],2)):x['retained_alerts'] for x in b['results']}==expected
    for x in b['results']:
        ids=set(x['selected_global_ids'])
        assert ids<=set(labels) and len(ids)==x['selected_line_count'] and len(ids&truth)==x['retained_alerts']
    # Archive the exact position file referenced by the run, if still present.
    r = read_json(files['output/7b_fp16_32k_c90.json'])
    pos = Path(r.get('position_csv',''))
    if not pos.is_absolute():
        pos = repo/pos
    if pos.is_file():
        add(pos,'output/window_314927_positions.csv')
    else:
        print('WARNING: original position CSV not found; fresh LogPress run requires it:',pos)
    # Record paths/hashes, not bulky/raw files, for independent replay.
    excluded = []
    for src in (repo/'Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt',
                repo/'Part_A/week6/thunderbird/chunks/window_314927_metadata.csv',
                base/'output/partd_baseline_32k_v2.scores.pt'):
        info={'path':str(src),'present':src.is_file(),'copied':False}
        if src.is_file():
            info.update(bytes=src.stat().st_size,sha256=sha(src))
        else:
            print('WARNING: excluded replay input not found:',src)
        excluded.append(info)
    for rel,src in files.items():
        if src.stat().st_size>=50*1024**2:
            raise SystemExit(f'Unexpected large file {src}; no snapshot written')
    head = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    manifest={'source_head_at_collection':head,'scope':'actual local files, not a fresh run',
              'files':[{ 'target':rel,'source':str(src),'bytes':src.stat().st_size,'sha256':sha(src)} for rel,src in sorted(files.items())],
              'excluded_replay_inputs':excluded,
              'position_csv_archived': 'output/window_314927_positions.csv' in files}
    # Preflight completed; now write only the new folder. No Git staging/commit/push here.
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.week16-collect-',dir=dest.parent) as td:
        tmp=Path(td)/'week16'; tmp.mkdir()
        for rel,src in files.items():
            out=tmp/rel; out.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,out)
            if sha(src)!=sha(out):
                raise RuntimeError('Copy hash mismatch: '+rel)
        (tmp/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (tmp/'.gitignore').write_text('__pycache__/\n.pytest_cache/\n*.pyc\n*.pt\n*.pth\n*.safetensors\n',encoding='utf-8')
        paths = sorted([*files,'manifest.json','.gitignore','git_paths.txt'])
        (tmp/'git_paths.txt').write_text(''.join('part_C/week16/'+x+'\n' for x in paths),encoding='utf-8')
        if dest.exists():
            raise SystemExit('Week16 appeared during collection; refusing overwrite.')
        tmp.rename(dest)
    print(f'SUCCESS: {dest} ({len(paths)} files). Actual result JSON checks passed.')
    print('No existing source files changed; no Git staging, commit or push performed.')
    print('Review README.md, manifest.json and git_paths.txt before staging.')

if __name__=='__main__':
    main()
