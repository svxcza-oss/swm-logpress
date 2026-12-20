"""Week16 A4-Full | 기존 LogPress 선택기로 전체 Query의 기여도만 평가.
실행: 저장소 루트에서 .venv/bin/python ~/Downloads/A4_full.py
기존 결과는 읽기 전용. 캐시가 없을 때만 7B 모델을 1회 실행한다.
"""
from pathlib import Path
import argparse, csv, hashlib, html, json, math, os, subprocess, sys, tempfile, zipfile
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"]="1"
import torch

ROOT=Path.cwd()
C=ROOT/"part_C"
W=[C/"week16",C/"week14"]
DATA=ROOT/"Part_A/week6/thunderbird/chunks"
MODEL="Qwen/Qwen2.5-7B-Instruct"
N,START=32727,5589
A3,A4="A3_plus_anchor_distance","A4_plus_attention"
# 압축률 -> (기존 파일, 실제 보존 토큰, 선택 줄, 보존 Alert)
REF={50:("7b_fp16_32k",16357,115,54),70:("7b_fp16_32k_c70",9803,69,30),90:("7b_fp16_32k_c90",3245,23,11)}

def check(ok,msg):
    if not ok: raise ValueError(msg)

def csv_out(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def locate(paths):
    return next((p for p in paths if p.is_file()),None)

# 1. 캐시는 압축된 KV가 아니라 Layer별 [1, Query Head, Key 위치] 누적 점수다.
def checked_acc(saved,identity):
    meta=saved["meta"]
    for k,v in identity.items():
        check(meta.get(k)==v, f"cache {k} mismatch")
    acc=saved["acc"]
    check(len(acc)==28,"layer count")
    for i,x in enumerate(acc):
        check(x.shape==(1,28,N) and x.dtype==torch.float32,f"layer {i} shape/dtype")
        check(torch.isfinite(x).all() and x.min()>=0,f"layer {i} invalid")
        check((x.sum(-1)-N).abs().max()<=.1+2e-4*N,f"layer {i} attention mass")
    return acc

# 2. causal mask 때문에 0번 Key는 N번, 마지막 Key는 1번 관측된다.
# Grouped Query Attention의 head 묶음과 layer 평균 순서를 LogPress와 맞춘다.
def full_scores(acc,kv_heads=4):
    _,heads,n=acc[0].shape
    denom=torch.arange(n,0,-1,dtype=torch.float32)
    total=torch.zeros(n,dtype=torch.float32)
    for x in acc:
        observed=x/denom
        per_kv=observed.reshape(1,kv_heads,heads//kv_heads,n).mean(2)
        total+=per_kv.mean((0,1))
    return total/len(acc)

# 3. 캐시가 없으면 아래 Part D V2의 Q 복원 / causal 누적 함수로 재계산한다.
def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def project_q(module, hidden, position):
    b, t, _ = hidden.shape
    h, d = module.config.num_attention_heads, module.head_dim
    q = module.q_proj(hidden).view(b, t, h, d).transpose(1, 2)
    cos, sin = position
    return q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)


def accumulate(q, keys, acc, start, block):
    """FP32 causal QK and softmax, grouped by KV head (no repeated K)."""
    b, h, t, d = q.shape
    _, kvh, n, kd = keys.shape
    assert b == 1 and d == kd and h % kvh == 0 and n == start + t
    g = h // kvh
    # B=1. bmm over KV heads instead of materializing H copies of K.
    k = keys[0].to(torch.float32)
    scale = 1 / math.sqrt(d)
    kp = torch.arange(n, device=q.device).view(1, 1, 1, n)
    for s in range(0, t, block):
        e = min(s + block, t)
        # Keys later than the final query of this block cannot contribute.
        end = start + e
        qb = q[0, :, s:e, :].to(torch.float32).reshape(kvh, g*(e-s), d)
        logits = torch.bmm(qb * scale, k[:, :end, :].transpose(1,2))
        logits = logits.reshape(1,h,e-s,end)
        qp = torch.arange(start+s, end, device=q.device).view(1, 1, -1, 1)
        logits.masked_fill_(kp[..., :end] > qp, -torch.inf)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        acc[:, :, :end].add_(probs.sum(dim=2))
        del qb, logits, probs


def check_mass(acc, seen):
    # Softmax gives one unit of mass per query per head. NaN/Inf also
    # propagates into these sums. Copy only small head-level totals to CPU.
    mass = torch.stack([x[:, :, :seen].sum(dim=-1) for x in acc]).cpu()
    bad = ~torch.isfinite(mass) | ((mass - seen).abs() > (0.1 + 2e-4*seen))
    if bad.any():
        layer, batch, head = bad.nonzero()[0].tolist()
        raise RuntimeError(f'Invalid attention accumulation at tokens={seen}, layer={layer}, query_head={head}, mass={mass[layer,batch,head].item()} (expected {seen}). Stopping early; no retention reported.')


@torch.inference_mode()
def rebuild(ids,identity,dest):
    from transformers import AutoModelForCausalLM, DynamicCache
    check(torch.backends.mps.is_available(),"재계산에는 MPS가 필요합니다.")
    print("유효한 캐시 없음. 7B FP16 MPS prefill 1회 시작",flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float16,
        attn_implementation="sdpa",low_cpu_mem_usage=True,local_files_only=True).to("mps").eval()
    modules=[layer.self_attn for layer in model.model.layers]
    cfg=model.config
    check((len(modules),cfg.num_attention_heads,cfg.num_key_value_heads)==(28,28,4),"model")
    cache=DynamicCache(config=cfg)
    acc=[torch.zeros(1,28,N,device="mps",dtype=torch.float32) for _ in modules]
    seen=[0]*28
    def hook(m,args,kw,out):
        i=m.layer_idx
        h=kw["hidden_states"] if "hidden_states" in kw else args[0]
        q=project_q(m,h,kw["position_embeddings"])
        accumulate(q,cache.layers[i].keys,acc[i],seen[i],16)
        seen[i]+=q.shape[2]
    handles=[m.register_forward_hook(hook,with_kwargs=True) for m in modules]
    x=torch.tensor([ids],device="mps")
    try:
        for s in range(0,N,128):
            e=min(s+128,N)
            model(input_ids=x[:,s:e],past_key_values=cache,use_cache=True,logits_to_keep=1,
                  output_attentions=False,cache_position=torch.arange(s,e,device="mps"),
                  attention_mask=torch.ones(1,e,device="mps",dtype=torch.long))
            check(seen==[e]*28,"hook length")
            check_mass(acc,e)
            torch.mps.synchronize()
            torch.mps.empty_cache()
            if e%2048==0 or e==N: print(f"prefill {e}/{N}",flush=True)
    finally:
        for h in handles: h.remove()
    saved=dict(meta=identity,acc=[x.cpu() for x in acc])
    checked_acc(saved,identity)
    torch.save(saved,dest)
    return saved

def get_cache(args,identity,ids,out):
    name="partd_baseline_32k_v2.scores.pt"
    paths=[ROOT.parent/"logpress-baseline-mps.MAN2Uf/output"/name]
    for pattern in ("logpress-baseline-*/output/","a4-full-*/"):
        paths.extend(sorted(ROOT.parent.glob(pattern+name)))
    paths.extend(w/"output"/name for w in W)
    for p in dict.fromkeys([args.cache] if args.cache else paths):
        if not p.is_file(): continue
        try:
            saved=torch.load(p,map_location="cpu",weights_only=True)
            checked_acc(saved,identity)
            print("검증된 캐시 재사용",p,flush=True)
            return saved,p,True
        except Exception as e:
            print("캐시 제외",p,e,flush=True)
    check(not args.cache_only and not args.cache,"캐시 경로 또는 메타데이터 확인 필요")
    p=out/name
    return rebuild(ids,identity,p),p,False

# 4. 기존 A3와 A4-512는 저장된 라인 ID를 읽는다. 모델 재실행은 없다.
def references(prepared,select_policy,pol):
    refs={}
    for rate,(file,used,count,hits) in REF.items():
        path=locate([w/"output"/(file+".json") for w in W])
        check(path is not None,f"기존 참조 파일 누락: {file}.json")
        d=json.loads(path.read_text(encoding="utf8"))
        keep=(100-rate)/100
        check(d["original_tokens"]==N and d["keep_ratio"]==keep and d["decode_ok"]
              and d["physical_keep_tokens"]==used and d["model"]==MODEL
              and d["attention_query_limit"]==512 and d["prefill_step"]==128
              and d["attention_block_size"]==32 and d["policy_compressed"]==A4
              and all(d[k]==.2 for k in ("position_gain","distance_gain","attention_gain")),path)
        old=[set(map(int,d["ablation"][k]["selected_line_ids"])) for k in (A3,A4)]
        ref=select_policy(prepared,pol[A3],keep_ratio=keep,seed=0)
        check(set(ref.selected_line_ids)==old[0]==old[1] and len(old[0])==count
              and len(ref.kept_token_indices)==used,f"A3/512 reference mismatch {rate}")
        refs[rate]=old
    return refs

# 5. 기존 전체 라인 선택기를 그대로 호출한다. 이 지점까지 Alert는 읽지 않는다.
def choose(prepared,pol,select_policy):
    return {rate:select_policy(prepared,pol[A4],keep_ratio=(100-rate)/100,seed=0)
            for rate in REF}

def labels():
    with (DATA/"window_314927_metadata.csv").open(encoding="utf-8-sig",newline="") as f:
        item=next(x for x in csv.DictReader(f) if x["chunk"]=="chunk13")
    gt=set(map(int,json.loads(item["alerts"])))
    check(len(gt)==54 and gt<=set(range(START,START+289)),"metadata")
    return gt

def idstr(s): return ", ".join(map(str,sorted(s))) or "없음"

# 6. 총 보존율과 별개로 새로 선택된 라인 / 제외된 라인 / Alert 교체를 확인한다.
def report(out,prepared,refs,new,gt,lines,run):
    results=[]
    comparisons=[]
    f=prepared["features"]
    groups=prepared["groups"]
    flags={i:{} for i in groups}
    page=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Week16 · A4-Full</title><style>body{max-width:930px;margin:32px auto;padding:0 16px;color:#142e46;background:#f3f6fa;font:16px/1.65 -apple-system,sans-serif}
section{background:white;padding:20px;border:1px solid #d9e0eb;border-radius:14px;margin:18px 0}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #e4e9ef}tr:last-child{color:#006854;font-weight:bold}
summary{cursor:pointer;color:#15568b}code{overflow-wrap:anywhere;white-space:pre-wrap}h2{margin:0 0 10px}</style>
<h1>전체 Query가 바꾼 선택</h1><p>Thunderbird 314927 · Chunk 13 · Qwen2.5-7B-Instruct<br>32,727 토큰 · 289줄 · Alert 54줄 · Attention 가중치 0.2</p>''']
    for rate in REF:
        base,tail=refs[rate]
        full=set(new[rate].selected_line_ids)
        check(len(base & gt)==REF[rate][3],"reference Alert mismatch")
        check(full<=set(groups) and sum(len(groups[i]) for i in full)==len(new[rate].kept_token_indices)
              <=int(N*((100-rate)/100)),"budget")
        page.append(f'<section><h2>압축률 {rate}%</h2><table><tr><th>조건</th><th>토큰</th><th>줄</th><th>Alert</th><th>보존율</th></tr>')
        for name,s in (("A3",base),("A4-512",tail),("A4-Full",full)):
            kept=sum(len(groups[i]) for i in s)
            hits=len(s & gt)
            pct=100*hits/len(gt)
            results.append(dict(compression_pct=rate,policy=name,kept_tokens=kept,lines=len(s),
                kept_alerts=hits,alerts=len(gt),recall_pct=round(pct,6),alert_ids=idstr(s & gt),selected_ids=idstr(s)))
            page.append(f'<tr><td>{name}</td><td>{kept:,}</td><td>{len(s)}</td><td>{hits}/54</td><td>{pct:.2f}%</td></tr>')
            for i in groups: flags[i][f'{name}_{rate}']=int(i in s)
        plus,minus=full-tail,tail-full
        delta=100*(len(plus & gt)-len(minus & gt))/len(gt)
        jac=len(full&tail)/len(full|tail)
        comparisons.append(dict(compression_pct=rate,full_minus_512_pp=round(delta,6),same_lines=full==tail,
            same_alerts=(full & gt)==(tail & gt),jaccard=jac,added=idstr(plus),dropped=idstr(minus),
            added_alerts=idstr(plus & gt),dropped_alerts=idstr(minus & gt)))
        print(f"{rate}% | A4-Full {len(full & gt)}/54 ({100*len(full & gt)/54:.2f}%) | {delta:+.2f}%p | +{len(plus)} -{len(minus)} | Jaccard {jac:.4f}")
        page.append(f'</table><p>Full − 512　{delta:+.2f}%p　·　전체 라인 Jaccard {jac:.4f}<br>추가 Alert　{idstr(plus & gt)}<br>제외 Alert　{idstr(minus & gt)}</p>')
        for title,s in (("추가",plus),("제외",minus),("Full 보존 Alert",full & gt)):
            page.append(f'<details><summary>{title} {len(s)}줄</summary>')
            for i in sorted(s):
                page.append(f'<p><b>#{i} {"Alert" if i in gt else ""}</b> <code>{html.escape(lines[i-START])}</code></p>')
            page.append('</details>')
        page.append('</section>')
    features=[]
    # 같은 동점 처리로 A3에서 Full로의 순위 이동도 기록한다.
    weights={"structure":.5,"identifier":.5,"position_front":.2,"anchor_distance":.2}
    def ranks(values):
        order=sorted(groups,key=lambda i:(-values[i],sha(f"0:{i}".encode())))
        return {i:j for j,i in enumerate(order,1)}
    old_rank=ranks({i:sum(w*f[i][k] for k,w in weights.items()) for i in groups})
    full_rank=ranks({i:new[50].scores[i]["score"] for i in groups})
    moved=sum(old_rank[i]!=full_rank[i] for i in groups)
    page.append(f"<p>A3 대비 A4-Full 순위가 이동한 라인 {moved}/{len(groups)}개. 세부 순위는 line_scores.csv에서 확인할 수 있다.</p>")
    for i in sorted(groups):
        a=new[50].scores[i]
        features.append(dict(line_id=i,alert=int(i in gt),tokens=len(groups[i]),attention_raw=f[i]["attention_raw"],
          attention_normalized=f[i]["attention"],a3_rank=old_rank[i],full_rank=full_rank[i],attention_bonus=.2*f[i]["attention"],full_score=a["score"],**flags[i]))
    csv_out(out/"retention.csv",results)
    csv_out(out/"changes.csv",comparisons)
    csv_out(out/"line_scores.csv",features)
    (out/"run.json").write_text(json.dumps(run,indent=2),encoding="utf8")
    page.append('<p>A3와 A4-512는 기존 ID가 동일해 한 번만 차이를 표시했다. Full은 V2의 누적 점수를 LogPress로 변환한 오프라인 선택이다. 512와 Full의 블록 크기는 각각 32와 16이며 수치 반올림이 다를 수 있다. 실제 KV 압축 또는 생성 품질 실험은 포함하지 않는다.</p></html>')
    (out/"report.html").write_text("".join(page),encoding="utf8")
    with zipfile.ZipFile(out/"A4_comparison.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in ["report.html","retention.csv","changes.csv","line_scores.csv","run.json"]: z.write(out/name,name)
    print(out/"A4_comparison.zip",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--cache-only",action="store_true")
    args=parser.parse_args()
    sys.path[:0]=[str(x) for x in [*W,C/"src",ROOT]]
    from data_bridge import load_parent_and_positions,prepare_subchunk
    from ablation_core import policies,select_policy
    from blockwise_attention import attach_attention_to_lines
    from transformers import AutoTokenizer
    pos=locate([w/"output/window_314927_positions.csv" for w in W])
    text,first,positions,posfile=load_parent_and_positions(DATA,13,314927,pos,prepared_dir=C/"week14/output/prepared")
    check(first==START and len(text.splitlines())==289,"Week16 chunk13")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True,local_files_only=True)
    ids,prepared,_=prepare_subchunk(tokenizer,text,text,first,positions,start_line_id=first,distance_scale=1024.)
    check(len(ids)==N and len(prepared["groups"])==289,"token/line mismatch")
    pol=policies(position_gain=.2,distance_gain=.2,attention_gain=.2,has_attention=True)
    refs=references(prepared,select_policy,pol)
    print("A3 · A4-512 기준 3개 압축률 라인 일치",flush=True)
    out=Path(tempfile.mkdtemp(prefix="a4-full-",dir=ROOT.parent))
    identity=dict(version=2,model=MODEL,input_sha256=sha(text.encode()),tokens=N,start_line_id=START,
        query_mode="all_queries",qk_dtype="float32",h=28,kvh=4,dtype="torch.float16",
        prefill_step=128,block_size=16,scoring_device="mps")
    saved,p,reused=get_cache(args,identity,ids,out)
    scores=full_scores(saved["acc"])
    prepared=attach_attention_to_lines(prepared,scores)
    selected=choose(prepared,pol,select_policy)
    run=dict(cache_identity=identity,reused_cache=reused,cache_sha256=sha(p.read_bytes()),
        position_sha256=sha(posfile.read_bytes()),seed=0,attention_gain=.2,physical_kv_test=False)
    report(out,prepared,refs,selected,labels(),text.splitlines(),run)
    if sys.platform=="darwin":
        subprocess.run(["open",str(out/"report.html")],check=False)
        subprocess.run(["open","-R",str(out/"A4_comparison.zip")],check=False)

if __name__=="__main__": main()
