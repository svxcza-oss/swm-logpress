#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RCA 조연 평가 (3층과 분리)  ·  서비스 K지선다

하는 일: 압축 vs 원본 KV로 'K지선다 RCA 정답률'을 비교. "보존이 헛되지 않았다" 최소 확인용.

채점: 자유생성+regex 대신, 보기 번호 토큰의 log-prob argmax (= 모델의 선택). 생성 호출 없음.

실행:  python rca_eval.py --self-test
       python rca_eval.py --mode keep_lines --selections selections.json
"""
from __future__ import annotations
import argparse, json, sys
from dataclasses import dataclass
from pathlib import Path
try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer3_full as L3          # forward·KV훅·모델로딩·데이터경로 재사용
import kjisun_week6 as kj         # week6 K지선다 코드 그대로


def choice_from_logits(row, option_token_ids):
    logp = F.log_softmax(row.float(), dim=-1)
    scores = [logp[t].item() for t in option_token_ids]
    return max(range(len(scores)), key=lambda i: scores[i])

@torch.no_grad() if torch else (lambda f: f)
def last_pos_logits(model, context_ids, question_ids, compress):
    if compress in ("none", "keep_lines"):
        ids = torch.cat([context_ids, question_ids]).unsqueeze(0)
        return model(input_ids=ids, use_cache=False).logits[0][-1]
    elif compress == "kv":
        pkv = L3.build_prompt_cache(model, context_ids, compress=True)   # ← A·C 훅
        return model(input_ids=question_ids.unsqueeze(0), past_key_values=pkv,
                     use_cache=True).logits[0][-1]
    raise ValueError(compress)


def _bridge_df(txt_lines, proxy_rows):
    recs = []
    for i, pr in enumerate(proxy_rows):
        if i >= len(txt_lines): break
        p = txt_lines[i].split()
        svc = p[1] if len(p) >= 2 else ""
        msg = " ".join(p[4:]) if len(p) >= 5 else ""
        recs.append({"line_id": int(pr["line_id"]), "service": svc,
                     "event": msg, "msg": msg, "is_alert": pr["is_alert"] == "1"})
    import pandas as pd
    return pd.DataFrame(recs).set_index("line_id")


@dataclass
class RcaCase:
    name: str
    context_lines: list
    keep_ids: set
    question: str
    correct_idx: int
    n_options: int

def load_rca_cases(k=4, seed=42, selections=None):
    import csv
    w = L3.find_week17()
    if w is None: raise FileNotFoundError("Part_B/week17 못 찾음")
    man = list(csv.DictReader(open(w / "chunks32k" / "03_labels" / "manifest.csv", encoding="utf-8-sig")))
    best = {}
    for m in man:
        inc = m["incident"]
        if inc not in best or int(m["candidate_count"]) > int(best[inc]["candidate_count"]):
            best[inc] = m
    cases = []
    for inc, m in sorted(best.items()):
        inj = json.load(open(w / "full" / inc / "incident.json"))
        cause = inj["inject_pod"].split("-")[0]
        txt = (w / "chunks32k" / m["input"]).read_text(encoding="utf-8").splitlines()
        prox = list(csv.DictReader(open(w / "chunks32k" / m["proxy"], encoding="utf-8-sig")))
        df = _bridge_df(txt, prox)
        cand = df[(df.service == cause) & (df.is_alert)]
        pool = cand if len(cand) else df[df.service == cause]
        if len(pool) == 0:
            print(f"  ⚠ [{inc}] 원인 서비스 '{cause}' 없음 — 건너뜀"); continue
        cause_pattern = pool["event"].value_counts().index[0]
        q = kj.build_question(df, cause, cause_pattern, k=k, seed=seed)   # ★week6 그대로★
        opts = q["options"]
        question = ("다음 로그에서 장애의 근본 원인(서비스 : 이벤트)을 고르세요. 번호만 답하세요.\n"
                    + "\n".join(f"{i+1}. {o}" for i, o in enumerate(opts)) + "\n정답 번호:")
        rows = [(int(prox[i]["line_id"]), txt[i]) for i in range(min(len(txt), len(prox)))]
        key = f"{inc}/{m['chunk']}"
        keep = set(selections.get(key, [])) if selections else set(l for l, _ in rows)
        cases.append(RcaCase(key, rows, keep, question, q["correct_idx"], len(opts)))
    return cases


def eval_rca(model, tok, case: RcaCase, mode):
    def ctx_ids(compress):
        lines = case.context_lines if compress != "keep_lines" \
                else [(l, t) for (l, t) in case.context_lines if l in case.keep_ids]
        return torch.tensor(tok("\n".join(t for _, t in lines), add_special_tokens=False)["input_ids"])
    q_ids = torch.tensor(tok(case.question, add_special_tokens=False)["input_ids"])
    opt_tok = [tok(str(i + 1), add_special_tokens=False)["input_ids"][0] for i in range(case.n_options)]
    cf = choice_from_logits(last_pos_logits(model, ctx_ids("none"), q_ids, "none"), opt_tok)
    cc = choice_from_logits(last_pos_logits(model, ctx_ids(mode),  q_ids, mode),  opt_tok)
    return int(cf == case.correct_idx), int(cc == case.correct_idx)


def self_test():
    assert torch is not None
    V = 60; row = torch.full((V,), -9.0); opts = [10, 11, 12, 13]; row[12] = 5.0
    assert choice_from_logits(row, opts) == 2, "채점 오류"
    cs = load_rca_cases()
    print(f"self-test 통과 ✅  채점 로직 OK · 케이스 {len(cs)}개 생성(week6 build_question)")
    for c in cs:
        print(f"  [{c.name}] 보기 {c.n_options}개, 정답idx={c.correct_idx}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", default="keep_lines", choices=["none", "keep_lines", "kv"])
    ap.add_argument("--selections", default=None)
    a = ap.parse_args()
    if a.self_test: self_test(); return
    sel = json.load(open(a.selections)) if a.selections else None
    model, tok = L3.load_model()
    cases = load_rca_cases(selections=sel)
    rs = [eval_rca(model, tok, c, a.mode) for c in cases]
    n = len(rs)
    print(json.dumps({"n": n,
                      "rca_acc_full": sum(f for f, _ in rs) / n,
                      "rca_acc_comp": sum(c for _, c in rs) / n,
                      "acc_drop": sum(f - c for f, c in rs) / n}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()