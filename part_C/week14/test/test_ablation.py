"""Regression tests for Part C x Part D controlled ablation; no raw dataset needed."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ablation_core import (
    parse_chunk_source, prepare_combined, policies, select_policy,
    verify_partc_reference, evaluate_selection, summarize_chunks,
)
from line_kv_compressor_position import build_position_rows
from line_kv_compressor import compress_kv


def fixture_inputs():
    contents = [
        'database pool overloaded',
        'worker failed with error code 12',
        'client retrying request',
        'warning high request latency',
        'heartbeat ok',
        'retry request complete',
    ]
    ids = list(range(100, 106))
    # Deliberately nonuniform token cost (whole line selection matters).
    costs = [2, 4, 2, 3, 2, 3]
    token_map = []
    for lid, cost in zip(ids, costs):
        for _ in range(cost):
            token_map.append({'token_idx': len(token_map), 'line_id': lid})
    source = {
        lid: {'user': 'node-a', 'component': ('worker' if lid % 2 else 'db'), 'content': content}
        for lid, content in zip(ids, contents)
    }
    # Full parent window has extra earlier+later logs not in this chunk.
    rows = [{'line_id': str(lid), 'node': 'node-a', 'timestamp': str(3600 + lid)}
            for lid in [98, 99, *ids, 106, 107]]
    positions = {x['line_id']: x for x in build_position_rows(rows)}
    return token_map, source, positions


def test_source_parser_uses_clean_message_not_labels():
    text = ('1133737200 2005.12.04 tbird-sm1 Dec 4 15:00:00 '
            'src@tbird-sm1 ib_sm.x[24904]: [abc.c:145]: No topology change\n'
            '1133737201 2005.12.04 badmin1 Dec 4 15:00:01 '
            'src@badmin1 crond[30152]: (root) CMD (/tmp/run)\n')
    got = parse_chunk_source(text, 500)
    assert list(got) == [500, 501]
    assert got[500]['user'] == 'tbird-sm1'
    assert got[500]['component'] == 'ib_sm.x[24904]'
    assert got[500]['content'].startswith('[abc.c:145]')
    assert 'label' not in got[500]


def test_parent_position_no_chunk_reset():
    tokens, source, positions = fixture_inputs()
    prepared = prepare_combined(tokens, source, positions)
    # rank of first chunk line is 2 of 10 parent-hour node logs.
    assert prepared['features'][100]['position'] == pytest.approx(2 / 9)
    assert prepared['features'][100]['position_front'] == pytest.approx(7 / 9)
    assert len(prepared['groups']) == 6


def test_part_c_existing_selector_exact_baseline():
    tokens, source, positions = fixture_inputs()
    prepared = prepare_combined(tokens, source, positions)
    for ratio in [0.25, 0.5, 0.75, 1.0]:
        verify_partc_reference(prepared, keep_ratio=ratio, seed=0)
        verify_partc_reference(prepared, keep_ratio=ratio, seed=77)


def test_single_added_feature_no_old_coefficients_changed():
    c = policies(position_gain=.2, distance_gain=.1)
    assert c['A1_plus_identifier'] == {'structure': .5, 'identifier': .5}
    assert c['A2_plus_position'] == {
        'structure': .5, 'identifier': .5, 'position_front': .2,
    }
    assert c['A3_plus_anchor_distance'] == {
        'structure': .5, 'identifier': .5, 'position_front': .2,
        'anchor_distance': .1,
    }
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    a = select_policy(p, c['A1_plus_identifier'])
    b = select_policy(p, c['A2_plus_position'])
    d = select_policy(p, c['A3_plus_anchor_distance'])
    for lid in p['groups']:
        f = p['features'][lid]
        assert b.scores[lid]['score'] - a.scores[lid]['score'] == pytest.approx(.2 * f['position_front'])
        assert d.scores[lid]['score'] - b.scores[lid]['score'] == pytest.approx(.1 * f['anchor_distance'])


def test_shared_selection_budget_and_determinism():
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    for name, coeff in policies().items():
        a = select_policy(p, coeff, keep_ratio=.5, seed=7)
        b = select_policy(p, coeff, keep_ratio=.5, seed=7)
        assert a == b, name
        assert a.used_tokens <= a.budget_tokens == len(tokens) // 2
        assert a.protected_line_ids == []
        assert a.kept_token_indices == sorted(set(a.kept_token_indices))
        assert set(a.selected_line_ids) <= set(p['groups'])


def test_labels_never_affect_selection():
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    c = policies()['A2_plus_position']
    selected = select_policy(p, c, seed=42)
    ev1 = evaluate_selection(selected, p, {101, 103})
    ev2 = evaluate_selection(selected, p, {100, 104})
    assert ev1['metrics']['overall_alert']['total'] == 2
    assert ev2['metrics']['overall_alert']['total'] == 2
    assert select_policy(p, c, seed=42) == selected


def test_hardcases_empty_denominator_is_not_zero():
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    selection = select_policy(p, {'position_front': 1}, keep_ratio=.5)
    # Both 101 and 103 contain keyword anchors; no non-keyword positive.
    ev = evaluate_selection(selection, p, {101, 103})
    assert ev['metrics']['non_keyword_anchor_alert']['total'] == 0
    assert ev['metrics']['non_keyword_anchor_alert']['recall'] is None
    rows = [{'method': 'p', 'evaluation': ev}]
    summary = summarize_chunks(rows)[0]
    assert summary['metrics']['non_keyword_anchor_alert']['micro_recall'] is None
    assert summary['metrics']['overall_alert']['total'] == 2


def test_absent_attention_not_fabricated():
    assert 'A4_plus_attention' not in policies(has_attention=False)
    assert 'A4_plus_attention' in policies(has_attention=True)
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    with pytest.raises(ValueError, match='알 수 없는 점수 성분|점수 성분'):
        select_policy(p, {'fake_attention': 1.0})


def test_invalid_positions_or_metadata_fail():
    tokens, source, positions = fixture_inputs()
    broken = dict(positions)
    del broken[100]
    with pytest.raises(ValueError, match='누락'):
        prepare_combined(tokens, source, broken)
    broken = {k: dict(v) for k, v in positions.items()}
    broken[100]['node'] = 'wrong'
    with pytest.raises(ValueError, match='노드 불일치'):
        prepare_combined(tokens, source, broken)


def test_existing_legacy_kv_compress_reusable():
    torch = pytest.importorskip('torch')
    tokens, source, positions = fixture_inputs()
    p = prepare_combined(tokens, source, positions)
    selection = select_policy(p, policies()['A2_plus_position'], keep_ratio=.5)
    data = torch.arange(len(tokens)*2).view(1, 1, len(tokens), 2).float()
    result = compress_kv(((data, data + 100),), selection)
    assert torch.equal(result[0][0], data[:, :, selection.kept_token_indices])
    assert result[0][0].shape[2] == selection.used_tokens


def test_runner_end_to_end_without_real_dataset(tmp_path, monkeypatch):
    """Check file adapter -> Part C features -> Part D position -> ablation -> labels."""
    import csv
    import json
    from types import SimpleNamespace
    import run_ablation

    chunks_dir = tmp_path/'chunks'
    chunks_dir.mkdir()
    lines = [
        '1133737200 2005.12.04 h1 Dec 4 15:00:00 src@h1 worker[1]: retry started\n',
        '1133737201 2005.12.04 h1 Dec 4 15:00:01 src@h1 worker[1]: ERROR connection failed\n',
        '1133737202 2005.12.04 h1 Dec 4 15:00:02 src@h1 worker[1]: normal ok\n',
        '1133737203 2005.12.04 h1 Dec 4 15:00:03 src@h1 worker[1]: warning retry limit\n',
    ]
    meta = chunks_dir/'window_314927_metadata.csv'
    with meta.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['chunk', 'start_line','end_line','log_count','token_count','alert_count','alerts'])
        w.writeheader()
        w.writerow(dict(chunk='chunk13', start_line=0, end_line=3, log_count=4,
                        token_count=8, alert_count=2, alerts='{"1":"A","3":"B"}'))
    output = tmp_path/'out'
    def fake_make_inputs(_chunks, working, *, window_id, chunk_index, model):
        working.mkdir(parents=True)
        token_map = [{'token_idx':i, 'line_id':i//2} for i in range(8)]
        payload = dict(window_idx=chunk_index, text=''.join(lines),
                       token_map=token_map, input_ids=list(range(8)))
        token_file = working/'token.jsonl'
        token_file.write_text(json.dumps(payload)+'\n', encoding='utf-8')
        rows = build_position_rows([
            {'line_id': str(i), 'timestamp': str(1133737200+i), 'node':'h1'}
            for i in range(4)
        ])
        pos_file = working/'positions.csv'
        with pos_file.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f, fieldnames=['line_id','node','grid_id_1h','rank','n','position'])
            w.writeheader();w.writerows(rows)
        labels_file=working/'alerts.csv'
        with labels_file.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['line_id','is_alert'])
            w.writeheader();w.writerows([{'line_id':i,'is_alert':int(i in [1,3])} for i in range(4)])
        return {'token_map_jsonl':str(token_file),'positions_csv':str(pos_file),
                'alert_labels_csv':str(labels_file)}
    monkeypatch.setattr(run_ablation, 'make_inputs', fake_make_inputs)
    args=SimpleNamespace(
        chunks_dir=chunks_dir, output_dir=output, window_id=314927,
        model='fake', keep_ratio=0.5, distance_scale=1024,
        seed=0, position_gain=.2, distance_gain=.2, attention_gain=.2,
        attention_template=None, save_selections=True,
    )
    rows, manifest = run_ablation.experiment_chunk(13,args)
    assert manifest['partc_reference_verified'] is True
    assert manifest['alert_count']==2
    assert manifest['anchor_count']==2
    assert any(x['method']=='A2_plus_position' for x in rows)
    assert all(x['evaluation']['budget_tokens']==4 for x in rows)
    assert (output/'selections/chunk13_A2_plus_position.json').is_file()


def test_source_parser_preserves_short_lines_and_line_ids():
    # Chunk12-style line with component but an empty message, then a short
    # alternative header. The parser must keep their global IDs unchanged.
    text = (
        '1133737200 2005.12.04 tbird-sm1 Dec 4 15:00:00 src@tbird-sm1 worker[1]: ok\n'
        '1133737201 2005.12.04 tbird-sm1 Dec 4 15:00:01 src@tbird-sm1 worker[1]:\n'
        '1133737202 2005.12.04 tbird-sm1 ERROR failed\n'
    )
    issues = []
    parsed = parse_chunk_source(text, 200, nonstandard_lines=issues)
    assert list(parsed) == [200, 201, 202]
    assert parsed[200]['content'] == 'ok'
    assert parsed[201]['component'] == 'worker[1]'
    assert parsed[201]['content'] == ''
    assert parsed[202]['component'] == ''
    assert parsed[202]['content'] == 'ERROR failed'
    assert [r['line_id'] for r in issues] == [201, 202]
    assert [r['local_line'] for r in issues] == [1, 2]


def test_source_parser_rejects_missing_base_fields():
    with pytest.raises(ValueError, match='기본 필드 부족'):
        parse_chunk_source('1133737200 just-date\n', 0)
