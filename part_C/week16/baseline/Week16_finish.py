"""From swm-logpress root: .venv/bin/python ~/Downloads/Week16_finish.py
Reproduce the Week11 line projection on the Week16 input. No git operations.
"""
import csv, hashlib, json, os, re, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode=True
ROOT=Path.cwd()
W=ROOT/'part_C/week16'
DATA=ROOT/'Part_A/week6/thunderbird/chunks'
N,START,WINDOW=32727,5589,64
MODEL='Qwen/Qwen2.5-7B-Instruct'
RATES=(50,70,90)
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def inputs():
    from transformers import AutoTokenizer
    from Part_A.week11.common.line_mapping import build_token_line_mapping
    from data_bridge import build_token_map
    txt=(DATA/'window_314927_chunk13.txt').read_text(encoding='utf8')
    check(sha(txt.encode())=='ac7ce3e3be774d3b4fb180d5e152bc897e8af14e23495b349eb0cca8f64ae612','Chunk13 본문 SHA-256 불일치')
    meta=next(r for r in csvrows(DATA/'window_314927_metadata.csv') if r['chunk']=='chunk13')
    gt=set(map(int,json.loads(meta['alerts'])))
    labels=csvrows(W/'output/chunk13_alert_labels.csv')
    check(len(labels)==289 and {int(r['line_id']):int(r['is_alert']) for r in labels}==
          {i:int(i in gt) for i in range(START,START+289)} and len(gt)==54 and min(gt)>=START and max(gt)<START+289,'Alert 라벨 확인 필요')
    tok=AutoTokenizer.from_pretrained(MODEL,use_fast=True,local_files_only=True)
    lines=txt.splitlines(True)
    ids,mapping=build_token_map(txt,list(range(START,START+289)),tok)
    enc=tok(txt,add_special_tokens=False,return_offsets_mapping=True,return_tensors='pt',truncation=False)
    _,groups=build_token_line_mapping(lines,enc['offset_mapping'])
    check(len(lines)==289 and len(ids)==N and ids==enc['input_ids'][0].tolist() and
          sha(str(ids).encode())=='e7ccbb84abbdc686153e7cae4678203ee5176df18d58c923f755aa3fcce4b0a4','토큰 불일치')
    check([(i+START,j) for i,g in enumerate(groups) for j in g]==[(m['line_id'],m['token_idx']) for m in mapping],'Week11 / LogPress 매핑 불일치')
    return ids,groups,gt

def snap_scores(ids):
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache
    from run_partd_baselines_mps_v2 import project_q, accumulate
    check(torch.backends.mps.is_available(),'Apple Silicon MPS가 필요합니다.')
    print('Qwen 7B FP16 로드 중',flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float16,attn_implementation='sdpa',
          low_cpu_mem_usage=True,local_files_only=True).to('mps').eval()
    cfg=model.config
    check((cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads)==(28,28,4),'Qwen 구성 오류')
    cache=DynamicCache(config=cfg)
    scores={}
    def hook(module,args,kwargs,out):
        i=module.layer_idx
        hidden=kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        q=project_q(module,hidden,kwargs['position_embeddings'])
        keys=cache.layers[i].keys
        check(q.shape[2]>=WINDOW and keys.shape[2]==N and i not in scores,'마지막 64개 Query 확인 실패')
        acc=torch.zeros((1,28,N),device='mps',dtype=torch.float32)
        # Only the last 64 queries. V2 applies causal masking before softmax.
        accumulate(q[:,:,-WINDOW:,:],keys,acc,N-WINDOW,16)
        acc=acc.cpu()
        check(torch.isfinite(acc).all().item() and (acc.sum(-1)-WINDOW).abs().max().item()<0.01,'비정상 attention')
        hist=acc[:,:,:-WINDOW]/WINDOW
        scores[i]=torch.nn.functional.avg_pool1d(hist,5,stride=1,padding=2).reshape(1,4,7,N-WINDOW).mean(2)
    x=torch.tensor([ids],device='mps')
    handles=[]
    try:
        with torch.inference_mode():
            for s in range(0,N,128):
                e=min(s+128,N)
                # 32,727 % 128 = 87. This step contains the entire observation window.
                if e==N:
                    handles=[l.self_attn.register_forward_hook(hook,with_kwargs=True) for l in model.model.layers]
                model(input_ids=x[:,s:e],past_key_values=cache,use_cache=True,logits_to_keep=1,
                      output_attentions=False,cache_position=torch.arange(s,e,device='mps'),
                      attention_mask=torch.ones((1,e),device='mps',dtype=torch.long))
                torch.mps.synchronize()
                torch.mps.empty_cache()
                if e%2048==0 or e==N:print('Prefill',e,'/',N,flush=True)
    finally:
        for h in handles:h.remove()
    check(set(scores)==set(range(28)),'레이어 누락')
    return scores

def evaluate(groups,gt,scores=None):
    import torch
    from Part_A.week11.common.evaluator import evaluate_line_retention
    result={}
    for rate,target in zip(RATES,(144,86,28)):
        k=N*(100-rate)//100
        if scores is None:
            idx=torch.cat([torch.arange(4),torch.arange(N-k+4,N)])
            tracks={l:idx.view(1,1,-1).expand(1,4,k) for l in range(28)}
        else:
            tail=torch.arange(N-WINDOW,N).view(1,1,-1).expand(1,4,-1)
            tracks={l:torch.cat([scores[l].topk(k-WINDOW,dim=-1).indices,tail],dim=-1) for l in range(28)}
        for ix in tracks.values():
            check(tuple(ix.shape)==(1,4,k) and ix.min()>=0 and ix.max()<N and
                  all(row.unique().numel()==k for row in ix[0]),'KV 예산 오류')
        _,top,kept,rec=evaluate_line_retention(tracks,groups,{i-START for i in gt},(100-rate)/100)
        selected=sorted(int(i)+START for i in top)
        hits=sorted(set(selected)&gt)
        check(len(set(selected))==len(selected)==target and hits==sorted(i+START for i in kept)
              and abs(rec-len(hits)/54)<1e-8,'평가 결과 불일치')
        result[rate]=dict(per_head_tokens=k,selected_global_ids=selected,alert_ids=hits,recall=len(hits)/54)
        print('StreamingLLM' if scores is None else 'SnapKV',rate,len(hits),'/54',f'{rec:.2%}',hits,flush=True)
    if scores is None:check([len(v['alert_ids']) for v in result.values()]==[25,16,6],'StreamingLLM 교차 검증 실패')
    return result

def report(old,stream,snap):
    check('### 예비 결과' in old and '## 6. 결론' in old and '## 7.' in old,'README 구조가 다릅니다.')
    a,b=old.split('### 예비 결과',1)
    table,c=b.split('## 6. 결론',1)
    check('| ObservedAttention | 17/54' in table and '| H2O | 18/54' in table and '| LogPress A4 | 54/54' in table,'기존 결과 확인 필요')
    def line(label,vals):return '| '+label+' | '+' | '.join(vals)+' |'
    def counts(rows):return [len(rows[r]['alert_ids']) for r in RATES]
    def items(label,rows):return line(label,[f'{z}/54 ({z/54:.2%})' for z in counts(rows)])
    table=re.sub(r'^\| (StreamingLLM|SnapKV) \|.*\n','',table,flags=re.M)
    table=table.replace('| LogPress A3 |',items('StreamingLLM',stream)+'\n'+
          (items('SnapKV',snap) if snap else line('SnapKV',['미측정']*3))+'\n| LogPress A3 |')
    table=table.replace('두 방법 공통','측정한 방법 공통')
    best=list(map(max,zip([18,11,5],counts(stream),counts(snap) if snap else [0]*3)))
    for key,vals in [('LogPress / 최고 Baseline recall 비율',[f'{x/y:.2f}배' for x,y in zip([54,30,11],best)]),
                     ('최고 Baseline 대비 차이',[f'{100*(x-y)/54:+.2f}%p' for x,y in zip([54,30,11],best)])]:
        check('| '+key+' |' in table,key)
        table=re.sub(r'^\| '+re.escape(key)+r' \|.*$',line(key,vals),table,flags=re.M)
    table=table.split('<!-- extra16 -->')[0].rstrip()
    table+='\n\n<!-- extra16 -->\n### 추가 측정 방법과 Alert 라인 ID\n\n'
    table+='StreamingLLM은 처음 4개 토큰과 나머지 예산만큼의 마지막 토큰을 유지한다. Week 11 평가기가 레이어와 KV 헤드별 토큰 생존 비율을 라인별로 평균 내고 상위 144, 86, 28줄을 선택한다. 동점이면 앞 라인이 우선이다.\n\n'
    if snap:
        table+='SnapKV는 Qwen2.5-7B-Instruct FP16으로 128토큰씩 SDPA Prefill을 수행했다. 마지막 64개 Query의 causal 확률을 FP32로 16개씩 재계산하고 이전 Key에 대한 평균에 폭 5의 평균 풀링과 GQA 평균을 적용했다. 마지막 64개 토큰은 유지했다. 두 추가 방식 모두 선택 인덱스 기준으로 평가했다.\n\n[결과와 선택 ID](output/week16_extra.json) / [재현 코드](baseline/Week16_finish.py)\n\n저장소 루트에서 `.venv/bin/python part_C/week16/baseline/Week16_finish.py` 실행. 기존 manifest는 최초 배포 시점의 기록이다.\n\n'
    else:
        table+='기존 분할 파일 5개를 순서대로 복원하고 Qwen 토크나이저의 BPE 규칙으로 32,727토큰을 확인했다. 아래 비교는 측정한 세 베이스라인 기준이다.\n\n'
    for name,rows in [('StreamingLLM',stream),('SnapKV',snap)]:
        if rows:
            table+=f'<details>\n<summary>{name} 압축률별 Alert ID</summary>\n\n'
            for r in RATES:table+=f"- **{r}%**  "+(', '.join(map(str,rows[r]['alert_ids'])) or '없음')+'\n'
            table+='\n</details>\n\n'
    old=a+'### 예비 결과'+table+'## 6. 결론'+c
    return old.replace('두 Baseline 예비 비교 완료',('네' if snap else '세')+' Baseline 예비 비교 완료').replace('세 Baseline 예비 비교 완료','네 Baseline 예비 비교 완료' if snap else '세 Baseline 예비 비교 완료').replace('두 Blockwise Baseline 대비 Thunderbird Chunk13에서 긍정적인 예비 Alert 보존율을 확인했다.','Thunderbird Chunk13에서 베이스라인별 Alert 보존율을 비교했다.').replace('StreamingLLM·SnapKV의 동일 조건 비교, ',' ' if snap else 'SnapKV의 동일 조건 비교, ').replace('-  독립','- 독립').replace('- SnapKV의 동일 조건 비교, 독립','- 독립' if snap else '- SnapKV의 동일 조건 비교, 독립').replace('본 문서는 대화 중 실측값을 정리한 보고서이며 새 모델 실행 결과를 생성한 것이 아니다.','최초 기록 이후 추가한 측정 방법은 5절에 기재했다.')

def main():
    sys.path[:0]=[str(ROOT),str(W/'baseline'),str(W),str(ROOT/'part_C/week14')]
    md=W/'README.md'
    old=md.read_text(encoding='utf8')
    ids,groups,gt=inputs()
    stream=evaluate(groups,gt)
    report(old,stream,None)
    data={'model':MODEL,'tokens':N,'alerts':sorted(gt),'input_ids_sha256':sha(str(ids).encode()),'StreamingLLM':stream}
    temp=Path(tempfile.mkdtemp(prefix='Week16-',dir=ROOT.parent))
    print('결과 및 원본 백업',temp,flush=True)
    (temp/'README.original.md').write_text(old,encoding='utf8')
    (temp/'README.streaming.md').write_text(report(old,stream,None),encoding='utf8')
    (temp/'streaming.json').write_text(json.dumps(data,indent=2))
    snap=evaluate(groups,gt,snap_scores(ids))
    data['SnapKV']=snap
    new=report(old,stream,snap)
    outputs={W/'baseline/Week16_finish.py':Path(__file__).read_bytes(),
             W/'output/week16_extra.json':(json.dumps(data,indent=2)+'\n').encode(),md:new.encode()}
    for p,x in outputs.items():
        (temp/p.name).write_bytes(x)
    check(md.read_text(encoding='utf8')==old,'실행 중 README 변경됨. 백업 폴더를 확인하세요.')
    for p,x in outputs.items():
        if p!=md and p.exists():check(p.read_bytes()==x,f'기존 결과와 다름. 백업 폴더에서 비교하세요. {p}')
    for p,x in outputs.items():
        if p.exists() and p.read_bytes()==x: continue
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:f.write(x)
        os.chmod(f.name,0o644)
        os.replace(f.name,p)
    print('완료',md)
    for row in new.split('### 예비 결과')[1].splitlines():
        if row.startswith('|'): print(row)

if __name__=='__main__':main()
