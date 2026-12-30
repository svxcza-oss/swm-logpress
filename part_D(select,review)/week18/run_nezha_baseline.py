# ============================================================
#  Nezha 베이스라인 러너  (ObservedAttention + H2O, 블록와이즈)
# ------------------------------------------------------------
#  하는 일:
#   - Part_B/nezha_logcause 의 "18개 ≤128K 케이스"를 하나씩 읽어서
#   - ObservedAttention · H2O 블록와이즈 압축을 돌리고
#   - 각 (케이스 × 방법 × 압축률) 마다 "남긴 줄 ID 목록(selected_line_ids)"을
#     JSON 으로 홈 폴더(~/results)에 저장한다.
#
#  왜 줄 ID 목록을 저장하나?
#   - 나중에 1층평가(recall·층화·McNemar)는 전부 "어느 원인 줄이 살았나"로
#     계산된다. 줄 ID 목록만 있으면 GPU 다시 안 돌리고 CPU로 다 뽑는다.
#   - (= 줄 단위가 '원본', 보존율 %는 거기서 '파생')
#
#  엔진(블록와이즈 score/compress)은 네 week15 검증본을 '그대로' 복사해 둔 것.
#  (eager == 블록와이즈, week16/blockwise정당성.md 에서 검증됨)
#  새로 만든 건 '데이터 읽기 + 케이스 루프 + 저장' 뿐.
# ============================================================

import sys, json, math, gc, csv
from pathlib import Path

# repo 루트를 import 경로에 추가 (Part_A.week11.common.* 쓰려고)
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformers.models.llama.modeling_llama import repeat_kv
from kvpress import ObservedAttentionPress
from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import get_query_states

from Part_A.week11.common.line_mapping import build_token_line_mapping
from Part_A.week11.common.evaluator import evaluate_line_retention

# ============================================================
# 0. 설정  (여기만 바꾸면 됨)
# ============================================================
MODEL_NAME   = "Qwen/Qwen2.5-7B-Instruct"
DATA_ROOT    = REPO / "Part_B" / "nezha_logcause"
OUT_PATH     = Path.home() / "results" / "nezha_baseline.json"   # ← 홈(~)에 저장 (서버 꺼져도 안 지워짐)
COMPRESSION  = [0.5, 0.7, 0.9]
TOKEN_LIMIT  = 128_000          # 이 이하 = "통째로" 돌릴 18개 (초과 7개는 장문연구로 따로)
BLOCK_SIZE   = 1024             # 메모리 손잡이 (작을수록 메모리 적게/느리게)

# YaRN: Qwen2.5-7B 는 기본 32K → 128K 로 늘림.
# 18개 전부 같은 설정으로 돌려 '모델 조건 일관성'을 맞춘다.
# (단점: 32K 미만 작은 케이스엔 YaRN 이 살짝 불리할 수 있음 — 이건 선택이고, 네가 설명할 포인트)
USE_YARN     = True


# ============================================================
# 1. 엔진 (네 week15 블록와이즈 '그대로')
# ============================================================
class TrackingObservedAttentionPress(ObservedAttentionPress):
    block_size = BLOCK_SIZE

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        batch_size, num_kv_heads, k_len, head_dim = keys.shape
        if self.compression_ratio == 0:
            indices = torch.arange(k_len, device=keys.device).view(1, 1, k_len).expand(batch_size, num_kv_heads, k_len)
            self.layers[module.layer_idx] = indices.detach().cpu()
            return keys, values
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        n_kept = int(k_len * (1 - self.compression_ratio))
        indices = scores.topk(n_kept, dim=-1).indices
        self.layers[module.layer_idx] = indices.detach().cpu()
        gather_indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        keys = keys.gather(2, gather_indices).contiguous()
        values = values.gather(2, gather_indices).contiguous()
        return keys, values

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        bsz, num_kv_heads, k_len, head_dim = keys.shape
        num_heads = module.config.num_attention_heads
        groups = num_heads // num_kv_heads
        cos, sin = kwargs["position_embeddings"]
        q = get_query_states(module, hidden_states, (cos, sin))
        k = repeat_kv(keys, groups)
        N = q.shape[2]
        scale = 1.0 / math.sqrt(head_dim)
        acc = torch.zeros(bsz, num_heads, k_len, device=keys.device, dtype=torch.float32)
        k_pos = torch.arange(k_len, device=keys.device).view(1, 1, 1, -1)
        for s in range(0, N, self.block_size):
            e = min(s + self.block_size, N)
            qb = q[:, :, s:e, :]
            logits = torch.matmul(qb, k.transpose(2, 3)) * scale
            q_pos = torch.arange(s, e, device=keys.device).view(1, 1, -1, 1)
            logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            acc += probs.sum(dim=2)
            del logits, probs
        n_tokens_in_sum = torch.arange(k_len, 0, -1, device=acc.device, dtype=acc.dtype)
        scores = acc / n_tokens_in_sum
        scores = scores.view(bsz, num_kv_heads, -1, k_len).mean(2)
        return scores.to(keys.dtype)


class TrackingH2OPress(ScorerPress):
    block_size = BLOCK_SIZE

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        batch_size, num_kv_heads, k_len, head_dim = keys.shape
        assert batch_size == 1
        if self.compression_ratio == 0:
            indices = torch.arange(k_len, device=keys.device).view(1, 1, k_len).expand(batch_size, num_kv_heads, k_len)
            self.layers[module.layer_idx] = indices.detach().cpu()
            return keys, values
        n_kept = int(k_len * (1 - self.compression_ratio))
        if n_kept < 2:
            raise ValueError("H2O 보존 토큰 예산이 너무 작습니다.")
        hh_size = n_kept // 2
        recent_size = n_kept - hh_size
        hh = self._hh_score_blockwise(module, hidden_states, keys, kwargs)
        select_hh = hh[:, : k_len - recent_size]
        _, keep_topk = torch.topk(select_hh, hh_size, dim=-1)
        keep_topk = keep_topk.sort().values
        keep_recent = torch.arange(k_len - recent_size, k_len, device=hh.device).repeat(num_kv_heads, 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)
        self.layers[module.layer_idx] = keep_idx.unsqueeze(0).detach().cpu()
        gather_indices = keep_idx.unsqueeze(0).unsqueeze(-1).expand(batch_size, num_kv_heads, n_kept, head_dim)
        keys = keys.gather(2, gather_indices).contiguous()
        values = values.gather(2, gather_indices).contiguous()
        return keys, values

    def _hh_score_blockwise(self, module, hidden_states, keys, kwargs):
        bsz, num_kv_heads, k_len, head_dim = keys.shape
        num_heads = module.config.num_attention_heads
        groups = num_heads // num_kv_heads
        cos, sin = kwargs["position_embeddings"]
        q = get_query_states(module, hidden_states, (cos, sin))
        k = repeat_kv(keys, groups)
        N = q.shape[2]
        scale = 1.0 / math.sqrt(head_dim)
        acc = torch.zeros(bsz, num_heads, k_len, device=keys.device, dtype=torch.float32)
        k_pos = torch.arange(k_len, device=keys.device).view(1, 1, 1, -1)
        for s in range(0, N, self.block_size):
            e = min(s + self.block_size, N)
            qb = q[:, :, s:e, :]
            logits = torch.matmul(qb, k.transpose(2, 3)) * scale
            q_pos = torch.arange(s, e, device=keys.device).view(1, 1, -1, 1)
            logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            acc += probs.sum(dim=2)
            del logits, probs
        hh = acc.view(bsz, num_kv_heads, -1, k_len).sum(2).squeeze(0)
        return hh


PRESSES = {"ObservedAttention": TrackingObservedAttentionPress, "H2O": TrackingH2OPress}


# ============================================================
# 2. 데이터 읽기 (새로 만든 연결부)
# ============================================================
def pick_cases():
    """full/manifest.csv 의 토큰 수가 TOKEN_LIMIT 이하인 케이스만 고른다 → 18개."""
    chosen, skipped = [], []
    for case_dir in sorted(DATA_ROOT.iterdir()):
        man = case_dir / "full" / "manifest.csv"
        if not man.is_file():
            continue
        row = next(csv.DictReader(open(man, encoding="utf-8")))
        tokens = int(row["tokens"])
        service = row.get("service") or row.get("input", "").split("/")[0]
        rec = {"case": case_dir.name, "service": service, "tokens": tokens, "dir": case_dir}
        (chosen if tokens <= TOKEN_LIMIT else skipped).append(rec)
    return chosen, skipped


def load_case(rec):
    """input.txt(줄들) + labels.proxy.csv(원인 줄) 읽기."""
    svc_dir = rec["dir"] / "full" / rec["service"]
    text = (svc_dir / "input.txt").read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    cause = []
    with open(svc_dir / "labels.proxy.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["is_alert"] == "1":
                cause.append(int(r["line_id"]))
    return text, lines, cause


# ============================================================
# 3. 메인
# ============================================================
def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cases, skipped = pick_cases()
    print(f"▶ 돌릴 케이스 {len(cases)}개 (≤{TOKEN_LIMIT} 토큰) / 제외(장문) {len(skipped)}개")
    for c in cases:   print(f"   [run ] {c['case']}  ({c['tokens']} tok)")
    for c in skipped: print(f"   [skip] {c['case']}  ({c['tokens']} tok) → 장문 연구로 따로")

    print(f"\n▶ 모델 로딩: {MODEL_NAME}  (YaRN={USE_YARN})")
    config = AutoConfig.from_pretrained(MODEL_NAME)
    if USE_YARN:
        config.rope_scaling = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        config.max_position_embeddings = 131072
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, config=config, attn_implementation="sdpa", dtype=torch.float16
    ).to("cuda").eval()

    results = []
    for ci, rec in enumerate(cases, 1):
        text, lines, cause = load_case(rec)
        cause_set = set(cause)   # ★ retention 이 집합(&) 연산이라 set 필수
        inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offset_mapping = inputs.pop("offset_mapping")
        token_to_line, line_to_tokens = build_token_line_mapping(lines, offset_mapping)
        inputs = inputs.to("cuda")
        print(f"\n[{ci}/{len(cases)}] {rec['case']}  줄 {len(lines)} · 토큰 {inputs['input_ids'].shape[1]} · 원인줄 {len(cause)}")

        for mname, PressCls in PRESSES.items():
            for ratio in COMPRESSION:
                press = PressCls(ratio); press.layers = {}
                with torch.no_grad():
                    with press(model):
                        model(**inputs, use_cache=True)
                _, top_k_lines, retained, retention = evaluate_line_retention(
                    press.layers, line_to_tokens, cause_set, 1 - ratio
                )
                results.append({
                    "case": rec["case"], "service": rec["service"],
                    "baseline": mname, "compression": ratio,
                    "n_lines": len(lines), "n_cause": len(cause),
                    "retained_cause": len(retained),
                    "recall": (len(retained) / len(cause)) if cause else None,
                    "selected_line_ids": sorted(int(x) for x in top_k_lines),
                })
                print(f"    {mname:17} c={ratio}  남긴줄 {len(top_k_lines):6}  원인보존 {len(retained)}/{len(cause)}")
                del press; gc.collect(); torch.cuda.empty_cache()

        # 케이스 하나 끝날 때마다 저장 (중간에 끊겨도 여기까지는 보존)
        json.dump({"results": results}, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n✅ 완료 → {OUT_PATH}  (총 {len(results)} 레코드)")


if __name__ == "__main__":
    main()
