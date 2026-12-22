# 3층 -- 출력 충실(원본과 같게 판단하나) + RCA 조연(week6/k지선다.ipybn) + layer3 골격(KV압축 forward)

# | ① log-probability | **"점"** | 정답 토큰 한 개의 확신 |
# | ② perplexity | **"평균"** | 시퀀스 전체의 평균 품질 |
# | ③ KL divergence | **"분포 전체"** | 출력 분포 전체의 모양 |

# 순수 출력충실도만 측정한다
"""

지표 출처(공신력):
  - log-prob / perplexity : HuggingFace Transformers "Perplexity of fixed-length models"
      (perplexity = 평균 음의 로그우도의 지수 = cross-entropy의 지수)
      https://huggingface.co/docs/transformers/perplexity
  - KL(원본‖압축)         : Hinton, Vinyals, Dean 2015, "Distilling the Knowledge in a
      Neural Network" — 교사(원본) 분포와 학생(압축) 분포를 D_KL(p^teacher ‖ p^student)로 정렬.
      원본=교사, 압축본=학생 으로 그대로 대응.  https://arxiv.org/abs/1503.02531

────────────────────────────────────────────────────────────────────
코드 유래 (어디서 끌어왔나)
  [표준·외부 공신력]
    · log-prob / perplexity 정의 ...... HuggingFace Transformers "Perplexity" 문서
    · KL(원본‖압축) = 증류 손실 ........ Hinton·Vinyals·Dean 2015 (교사=원본/학생=압축)
    · log_softmax·gather·kl 수식 ....... torch.nn.functional (표준 연산)
  [팀 내부 코드 — 그대로 가져옴]
    · RCA K지선다 문제생성 ............. week6 k지선다.ipynb → kjisun_week6.py 로 그대로 import
                                        (build_question / make_distractors 호출, 코드 안 고침)
    · KV 압축 훅 대상 .................. part_C ablation_core.select_policy / run_real_kv_blockwise (A·C)
    · 입력·라벨 데이터 ................. Part_B/week17 (manifest·chunks·incident.json·proxy)
  [표준 라이브러리 — 그대로]
    · perplexity·logprob = F.cross_entropy(=HF .loss),  KL = F.kl_div (torch 표준)
  [이번에 새로 작성 — 연결/글루]
    · week17→week6 df 브리지(_bridge_df), teacher-forcing forward, 압축 3모드,
      RCA 정답률 집계(logits argmax), 32K청크 케이스화, 통합, self-test
────────────────────────────────────────────────────────────────────

압축 모드(compress):
  - "none"       : 원본(전체 로그)
  - "keep_lines" : 텍스트 압축 — 1층이 고른 line_id 만 컨텍스트로. ★지금 바로 실행 가능★
  - "kv"         : KV 캐시 압축 — A·C 훅(build_prompt_cache). 가장 충실하나 압축기 연결 필요.

실행:
  python layer3_full.py --self-test     # 모델 없이 지표/채점 수식 검증 (CPU, 다운로드 없음)
  python layer3_full.py                  # 실제 평가 (모델 로딩 필요)
"""

from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass
from pathlib import Path
try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
 
 
# ── 지표 3개: torch/HF 내장 그대로 (직접 구현한 수식 아님) ──
def answer_logprob(logits, answer_ids):
    s = -F.cross_entropy(logits.float(), answer_ids, reduction="sum")
    m = -F.cross_entropy(logits.float(), answer_ids, reduction="mean")
    return s.item(), m.item()
 
def perplexity(logits, answer_ids):
    return math.exp(F.cross_entropy(logits.float(), answer_ids).item())
 
def kl_full_vs_comp(logits_full, logits_comp):
    logp_full = F.log_softmax(logits_full.float(), dim=-1)   # 교사(원본)
    logp_comp = F.log_softmax(logits_comp.float(), dim=-1)   # 학생(압축)
    return F.kl_div(logp_comp, logp_full, log_target=True, reduction="batchmean").item()
 
 
# ── teacher-forcing: 이어쓰기(continuation) 위치 logits ──
#    context 는 압축, 이어쓰기(tail)는 그 뒤에 붙여 예측.
@torch.no_grad() if torch else (lambda f: f)
def answer_position_logits(model, context_ids, tail_ids, compress):
    A = tail_ids.shape[-1]
    if compress in ("none", "keep_lines"):
        ids = torch.cat([context_ids, tail_ids], dim=-1).unsqueeze(0)
        logits = model(input_ids=ids, use_cache=False).logits[0]
        C = context_ids.shape[-1]
        return logits[C - 1:C - 1 + A, :]
    elif compress == "kv":
        pkv = build_prompt_cache(model, context_ids, compress=True)   # ← A·C 훅
        out = model(input_ids=tail_ids.unsqueeze(0), past_key_values=pkv, use_cache=True)
        return out.logits[0][-A - 1:-1, :]
    raise ValueError(compress)
 
@torch.no_grad() if torch else (lambda f: f)
def build_prompt_cache(model, context_ids, compress: bool):
    pkv = model(input_ids=context_ids.unsqueeze(0), use_cache=True).past_key_values
    if not compress:
        return pkv
    # part_C ablation_core.select_policy / run_real_kv_blockwise (A·C)
    raise NotImplementedError("KV 압축 캐시 = 압축기(A·C) 연결 지점")
 
 
# ── 케이스 = 충실도(라벨 없음): context + 이어쓸 continuation ──
@dataclass
class Case:
    name: str
    context_lines: list     # [(line_id, text), ...]
    keep_ids: set           # 1층이 고른 line_id (keep_lines 모드)
    cont_text: str          # 이어쓰기(예측 대상) 로그
 
@dataclass
class CaseResult:
    logprob_full: float; logprob_comp: float
    ppl_full: float;     ppl_comp: float
    kl: float
 
def eval_case(model, tok, case: Case) -> CaseResult:
    def ctx_ids(compress):
        lines = case.context_lines if compress != "keep_lines" \
                else [(l, t) for (l, t) in case.context_lines if l in case.keep_ids]
        text = "\n".join(t for _, t in lines)
        return torch.tensor(tok(text, add_special_tokens=False)["input_ids"])
    tail = torch.tensor(tok("\n" + case.cont_text, add_special_tokens=False)["input_ids"])
    lf = answer_position_logits(model, ctx_ids("none"),       tail, "none")
    lc = answer_position_logits(model, ctx_ids(COMPRESS_MODE), tail, COMPRESS_MODE)
    lpf, _ = answer_logprob(lf, tail); lpc, _ = answer_logprob(lc, tail)
    return CaseResult(lpf, lpc, perplexity(lf, tail), perplexity(lc, tail),
                      kl_full_vs_comp(lf, lc))
 
def summarize(rs: list[CaseResult]) -> dict:
    n = len(rs); m = lambda f: sum(f(r) for r in rs) / n
    return {"n": n,
            "logprob_full": m(lambda r: r.logprob_full),
            "logprob_comp": m(lambda r: r.logprob_comp),
            "logprob_drop": m(lambda r: r.logprob_full - r.logprob_comp),  # 0에 가까울수록 보존
            "ppl_full": m(lambda r: r.ppl_full), "ppl_comp": m(lambda r: r.ppl_comp),
            "KL_full_vs_comp": m(lambda r: r.kl)}                          # 0에 가까울수록 동일
 
 
# ── 데이터/모델 로딩 ──
def find_week17():
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "Part_B" / "week17").exists():
            return p / "Part_B" / "week17"
    return None
 
def load_cases(tok, cont_lines=3, selections: dict | None = None):
    import csv
    w = find_week17()
    if w is None: raise FileNotFoundError("Part_B/week17 못 찾음")
    man = list(csv.DictReader(open(w / "chunks32k" / "03_labels" / "manifest.csv", encoding="utf-8-sig")))
    best = {}
    for m in man:
        inc = m["incident"]
        if inc not in best or int(m["candidate_count"]) > int(best[inc]["candidate_count"]):
            best[inc] = m
    cases = []
    for inc, m in sorted(best.items()):
        txt = (w / "chunks32k" / m["input"]).read_text(encoding="utf-8").splitlines()
        prox = list(csv.DictReader(open(w / "chunks32k" / m["proxy"], encoding="utf-8-sig")))
        rows = [(int(prox[i]["line_id"]), txt[i]) for i in range(min(len(txt), len(prox)))]
        if len(rows) <= cont_lines: continue
        ctx, cont = rows[:-cont_lines], rows[-cont_lines:]
        key = f"{inc}/{m['chunk']}"
        keep = set(selections.get(key, [])) if selections else set(l for l, _ in ctx)
        cases.append(Case(key, ctx, keep, "\n".join(t for _, t in cont)))
    return cases
 
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen2.5-7B-Instruct"
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
    return model, tok
 
COMPRESS_MODE = "keep_lines"
 
 
# ── self-test (모델 없이 지표 검증) ──
def self_test():
    assert torch is not None, "torch 필요"
    import numpy as np
    V = 50; torch.manual_seed(0); lg = torch.randn(4, V); ans = torch.tensor([1, 2, 3, 4])
    lp = torch.log_softmax(lg.float(), -1).numpy()
    nll = -np.mean([lp[i, ans[i]] for i in range(4)])
    assert abs(perplexity(lg, ans) - math.exp(nll)) < 1e-5, "perplexity 불일치"
    assert abs(kl_full_vs_comp(lg, lg)) < 1e-6, "동일분포 KL≠0"
    assert kl_full_vs_comp(lg, torch.randn(4, V)) >= -1e-6, "KL 음수"
    s, _ = answer_logprob(lg, ans)
    assert abs(s - sum(lp[i, ans[i]] for i in range(4))) < 1e-4, "logprob 불일치"
    print("self-test 통과 ✅  (perplexity=exp(NLL), KL(동일)=0, KL≥0, logprob) — 전부 torch 내장")
 
def main():
    global COMPRESS_MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", default=COMPRESS_MODE, choices=["none", "keep_lines", "kv"])
    ap.add_argument("--selections", default=None)
    a = ap.parse_args()
    if a.self_test: self_test(); return
    COMPRESS_MODE = a.mode
    sel = json.load(open(a.selections)) if a.selections else None
    model, tok = load_model()
    results = [eval_case(model, tok, c) for c in load_cases(tok, selections=sel)]
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2))
 
if __name__ == "__main__":
    main()
 
