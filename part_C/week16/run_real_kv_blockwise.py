"""Part C + Part D: REAL Qwen 8K KV compression with blockwise attention.

Run from repository root:
  python part_C/week15_integration/run_real_kv_blockwise.py --policy A4_plus_attention

Pipeline:
  - exact text->token->original global line/position mapping (Week14)
  - Qwen2.5 SDPA incremental prefill with a REAL DynamicCache
  - capture real rotary Q at Qwen attention layer inputs (CPU offloaded)
  - Part D-inspired query-blockwise causal QK attention scoring (NO dense N*N)
  - normalize token->line attention, add to anchored Part C & Part D position
  - choose WHOLE lines under the same token budget (A1...A4)
  - physically index_select real K/V at all layers for chosen policy
  - 1-token sparse-KV continuation smoke test (NOT quality evaluation)

Attention is an aggregation of real per-layer/head Q/K probabilities; unlike
kvpress ObservedAttention the *selection* is shared across layers and at line level.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (HERE, ROOT / 'part_C/week14', ROOT / 'part_C/src'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from ablation_core import policies, select_policy, evaluate_selection
from blockwise_attention import QueryCapture, reduce_layer_scores, attach_attention_to_lines
from data_bridge import (
    load_parent_and_positions, prepare_subchunk, cache_statistics,
    compress_dynamic_cache, memory_info,
)

POLICIES = ['A1_plus_identifier', 'A2_plus_position',
            'A3_plus_anchor_distance', 'A4_plus_attention']


def read_alert_labels(path: Path, candidate_ids: set[int]) -> set[int]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'line_id', 'is_alert'}.issubset(reader.fieldnames or []):
            raise ValueError('Alert CSV needs line_id and is_alert fields')
        return {int(row['line_id']) for row in reader
                if int(row['is_alert']) == 1 and int(row['line_id']) in candidate_ids}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--window-id', type=int, default=314927)
    p.add_argument('--parent-chunk', type=int, default=13)
    p.add_argument('--sub-index', type=int, default=0)
    p.add_argument('--subchunk-path', type=Path)
    p.add_argument('--start-line-id', type=int)
    p.add_argument('--chunks-dir', type=Path, default=ROOT/'Part_A/week6/thunderbird/chunks')
    p.add_argument('--positions-csv', type=Path)
    p.add_argument('--prepared-dir', type=Path, default=ROOT/'part_C/week14/output/prepared')
    p.add_argument('--alert-labels', type=Path, default=None,
                   help='Optional eval-only label CSV. Never used to select tokens.')
    p.add_argument('--policy', choices=POLICIES, default='A4_plus_attention',
                   help='One selected policy is physically applied to the REAL KV; other rows are offline.')
    p.add_argument('--keep-ratio', type=float, default=0.5)
    p.add_argument('--position-gain', type=float, default=0.2)
    p.add_argument('--distance-gain', type=float, default=0.2)
    p.add_argument('--attention-gain', type=float, default=0.2)
    p.add_argument('--distance-scale', type=float, default=1024.)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['auto','mps','cuda','cpu'], default='auto')
    p.add_argument('--prefill-step', type=int, default=256)
    p.add_argument('--block-size', type=int, default=128,
                   help='Attention query block; lower to reduce scoring peak memory.')
    p.add_argument('--query-limit', type=int, default=0,
                   help='0=ALL queries (ObservedAttention-style); >0=last N queries (approximation).')
    p.add_argument('--max-tokens', type=int, default=8192)
    p.add_argument('--output', type=Path, default=HERE/'output/real_kv_blockwise.json')
    a = p.parse_args(argv)
    if any(not math.isfinite(x) or x < 0 for x in (a.position_gain,a.distance_gain,a.attention_gain)):
        p.error('feature weights must be finite nonnegative numbers')
    if not math.isfinite(a.keep_ratio) or not 0 < a.keep_ratio < 1:
        p.error('keep-ratio must lie in (0,1)')
    if min(a.prefill_step,a.block_size,a.max_tokens) < 1 or a.query_limit < 0:
        p.error('prefill-step/block-size/max-tokens must be positive; query-limit >= 0')
    if a.subchunk_path is None:
        a.subchunk_path = ROOT / (f'Part_A/week6/thunderbird/subchunks/'
                                  f'window_{a.window_id}_chunk{a.parent_chunk}_sub{a.sub_index}.txt')
    return a


def main(argv=None) -> None:
    a = parse_args(argv)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

    if not a.subchunk_path.is_file():
        raise FileNotFoundError(f'Cannot find real subchunk: {a.subchunk_path}')
    text = a.subchunk_path.read_text(encoding='utf8')
    parent, first_id, positions, posfile = load_parent_and_positions(
        a.chunks_dir, a.parent_chunk, a.window_id, a.positions_csv,
        prepared_dir=a.prepared_dir)
    tokenizer = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    ids, prepared, line_meta = prepare_subchunk(
        tokenizer, text, parent, first_id, positions,
        start_line_id=a.start_line_id, distance_scale=a.distance_scale)
    n = len(ids)
    if n > a.max_tokens:
        raise ValueError(f'Input {n} tokens > limit {a.max_tokens}; no silent truncation')
    print(f'[1/6] {a.subchunk_path.name}: {n:,} tokens, '
          f'{line_meta["lines"]} lines, {line_meta["anchors"]} keyword anchors', flush=True)

    if a.device == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        dev = a.device
    if dev == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('This PyTorch build has no MPS')
    if dev == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('This PyTorch build has no CUDA')
    dtype = torch.float16 if dev in ('mps','cuda') else torch.float32
    print(f'[2/6] Loading REAL model {a.model} on {dev} ({dtype})...',flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=dtype, attn_implementation='sdpa', low_cpu_mem_usage=True
    ).to(dev).eval()
    if model.config.model_type != 'qwen2':
        raise RuntimeError(f'Only Qwen2/Qwen2.5 modules supported, got {model.config.model_type}')
    attn_modules = [layer.self_attn for layer in model.model.layers]
    if len(attn_modules) != model.config.num_hidden_layers:
        raise RuntimeError('Qwen attention layer count mismatch')
    cache = DynamicCache(config=model.config)
    input_ids = torch.tensor(ids, dtype=torch.long,device=dev)[None,:]
    next_id = None

    # Capture Q and REAL KV together, but don't materialize forward attentions.
    # Q has an ~1.1GiB CPU/unified-memory footprint for 8K/3B full mode.
    print(f'[3/6] SDPA prefill {n:,} tokens in steps of {a.prefill_step}; '
          'capturing true rotary Q onto CPU...',flush=True)
    capture = QueryCapture(attn_modules, query_limit=a.query_limit)
    with torch.inference_mode():
        with capture:
            for start in range(0,n,a.prefill_step):
                end = min(start+a.prefill_step,n)
                out = model(
                    input_ids=input_ids[:,start:end],
                    attention_mask=torch.ones((1,end),device=dev,dtype=torch.long),
                    cache_position=torch.arange(start,end,device=dev,dtype=torch.long),
                    past_key_values=cache, use_cache=True,
                    output_attentions=False, logits_to_keep=1,
                )
                if end == n:
                    next_id = int(out.logits[0,-1].argmax().item())
                del out
                print(f'    prefill {end:,}/{n:,}; {memory_info(dev)}',flush=True)
        cache_bytes, cache_shapes = cache_statistics(cache)
        if len(cache_shapes) != len(attn_modules) or any(s[2]!=n for s in cache_shapes):
            raise RuntimeError(f'Actual KV cache shape invalid: {cache_shapes[:1]}')
        print(f'    REAL KV shape={cache_shapes[0]} size={cache_bytes/2**20:.1f} MiB',flush=True)

        print(f'[4/6] Part D-inspired BLOCKWISE Attention, block={a.block_size}; '
              f'queries={"ALL" if a.query_limit==0 else "LAST "+str(a.query_limit)}',flush=True)
        token_scores = reduce_layer_scores(
            capture,cache,block_size=a.block_size,query_limit=a.query_limit,
            progress=lambda i,total: print(f'    scored layer {i}/{total}; {memory_info(dev)}',
                                           flush=True) if i%6==0 or i==total else None,
        )
        prepared = attach_attention_to_lines(prepared,token_scores)

        attention_values = [
            f["attention"] for f in prepared["features"].values()
        ]
        raw_values = [
            f["attention_raw"] for f in prepared["features"].values()
        ]

        print("\n===== Attention 진단 =====")
        print(f"원점수 범위: {min(raw_values):.8f} ~ {max(raw_values):.8f}")
        print(f"정규화 범위: {min(attention_values):.4f} ~ {max(attention_values):.4f}")
        print(f"정규화 평균: {sum(attention_values)/len(attention_values):.4f}")
        print(f"서로 다른 점수 개수: {len(set(attention_values))}")

        del token_scores, capture
        print('    Attention combined into per-line scores (no Alert labels)',flush=True)

        print('[5/6] Common Part C + D ablation selector (same candidates, budget, ties)',flush=True)
        coeffs = policies(position_gain=a.position_gain,distance_gain=a.distance_gain,
                          attention_gain=a.attention_gain,has_attention=True)
        summaries = {}
        sel_target = None
        candidate_ids = set(prepared['groups'])
        alerts = read_alert_labels(a.alert_labels,candidate_ids) if a.alert_labels else None
        for name in POLICIES:
            selection = select_policy(prepared,coeffs[name],keep_ratio=a.keep_ratio,seed=a.seed)
            m = evaluate_selection(selection,prepared,alerts)['metrics'] if alerts is not None else None
            summaries[name] = {
                'kept_tokens':len(selection.kept_token_indices),
                'kept_lines':len(selection.selected_line_ids),
                'selected_line_ids':selection.selected_line_ids,
                'overall_alert':m['overall_alert'] if m else None,
                'middle_original_hour_alert':m['middle_original_hour_alert'] if m else None,
                'non_keyword_anchor_alert':m['non_keyword_anchor_alert'] if m else None,
            }
            if name == a.policy:
                sel_target=selection
            out_label = (f' | Alert {m["overall_alert"]["kept"]}/{m["overall_alert"]["total"]}'
                         if m is not None else '')
            print(f'    {name}: {len(selection.kept_token_indices):,}/{n:,} '
                  f'tokens; {len(selection.selected_line_ids)} lines{out_label}', flush=True)
        keep = sel_target.kept_token_indices
        if not keep:
            raise RuntimeError('Selected 0 KV tokens')
        if next_id is None:
            raise RuntimeError('Missing prefill next-token ID')
        before,after = compress_dynamic_cache(cache,keep,expected_length=n)
        new_n = cache.get_seq_length()
        if new_n != len(keep):
            raise RuntimeError('Physical KV cache not compressed as expected')
        print(f'    PHYSICAL K/V compressed with {a.policy}: '
              f'{before/2**20:.1f} -> {after/2**20:.1f} MiB',flush=True)

        print('[6/6] 1-token continuation using compressed REAL KV...',flush=True)
        out = model(
            input_ids=torch.tensor([[next_id]],device=dev,dtype=torch.long),
            attention_mask=torch.ones((1,new_n+1),device=dev,dtype=torch.long),
            cache_position=torch.tensor([new_n],device=dev,dtype=torch.long),
            position_ids=torch.tensor([[n]],device=dev,dtype=torch.long),
            past_key_values=cache, use_cache=True,
            logits_to_keep=1, output_attentions=False,
        )
        finite = bool(torch.isfinite(out.logits).all().item())
        new_id = int(out.logits[0,-1].argmax().item()) if finite else None
        decoded_cache_n = cache.get_seq_length()
        del out
        if not finite or decoded_cache_n!=new_n+1:
            raise RuntimeError(f'Compressed-cache decode failed: '
                               f'finite={finite}; cache={decoded_cache_n} expected={new_n+1}')

    result = {
        'model':a.model,'device':dev,'source':str(a.subchunk_path),
        'window_id':a.window_id,'parent_chunk':a.parent_chunk,
        'original_tokens':n,'prefill_step':a.prefill_step,
        'attention_block_size':a.block_size,'attention_query_limit':a.query_limit,
        'attention_mode':'all_queries_exact_causal_math' if not a.query_limit else 'last_queries_approximation',
        'attention_feature':'layers/KVheads mean; token-to-line mean; line minmax',
        'position_csv':str(posfile),'line_metadata':line_meta,
        'policy_compressed':a.policy,'keep_ratio':a.keep_ratio,
        'position_gain':a.position_gain,'distance_gain':a.distance_gain,
        'attention_gain':a.attention_gain,'ablation':summaries,
        'original_kv_shape':cache_shapes[0],'num_layers':len(cache_shapes),
        'kv_before_bytes':before,'kv_after_bytes':after,
        'physical_cache_reduction':1-after/before,
        'physical_keep_tokens':new_n,'decode_cache_length':decoded_cache_n,
        'decode_ok':finite,
        'first_generated_token':tokenizer.decode([next_id]),
        'next_generated_token':tokenizer.decode([new_id]),
        'notes':[
            'Real Qwen prefill + blockwise true QK attention + line-level ablation + real K/V index_select.',
            'Token scores use FP32 recomputation and differ numerically from model SDPA.',
            'Not identical to original per-head/per-layer ObservedAttention compression.',
            'Physical decode is a one-token smoke test, not validated generate()/RCA quality.',
            'Original RoPE on retained K; compact physical cache_position and original new token position_ids.',
            'No label leakage: labels used only after selection if --alert-labels is provided.',
        ]
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(f'✅ REAL model/cache/blockwise attention/physical K/V/decode success. '
          f'Result: {a.output}',flush=True)


if __name__ == '__main__':
    main()
