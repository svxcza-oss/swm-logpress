"""Thunderbird 개발 6개 창. 오프라인 선택만 비교한다."""
import csv,hashlib,json,os,sys,zipfile,platform
from pathlib import Path
from itertools import accumulate
D=Path(__file__).resolve().parent
ROOT=Path.cwd()
CACHE=Path(os.environ.get('W18_CACHE',Path.home()/'Library/Caches/LogPress-W18'))
RATES=(50,70,90)
MODEL='Qwen/Qwen2.5-7B-Instruct'
W=(.5,.5,.2,.2)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
def check(ok,msg):
    if not ok:raise ValueError(msg)
def ids(s):return ' '.join(map(str,sorted(s)))
def a3(rows,k):
    def order(r):
        return -sum(x*y for x,y in zip(r[2:6],W)),sha(f'0:{r[0]}'.encode())
    chosen=set()
    for r in sorted(rows,key=order):
        if r[1]<=k:
            k-=r[1]
            chosen.add(r[0])
    return chosen
def project(rows,ratios,c):
    # Week11 Top-K with stable original line order for ties
    ranked=sorted(rows,key=lambda r:(-ratios[r[0]],r[0]))
    return {r[0] for r in ranked[:len(rows)*(100-c)//100]}
def streaming(rows,n,k):
    end=0;ratios={}
    for i,c,*_ in rows:
        start,end=end,end+c
        ratios[i]=(max(0,min(end,4)-start)+max(0,end-max(start,n-k+4)))/c
    return ratios
def snap_ratios(scores,rows,n,k):
    import torch
    tail=torch.arange(n-64,n).expand(1,4,64)
    from Part_A.week11.common.line_score import calculate_line_scores
    tracks={}
    for i in range(28):
        ix=torch.cat((scores[i].topk(k-64,dim=-1).indices,tail),dim=-1)[0]
        check(ix.shape==(4,k) and all(len(x.unique())==k for x in ix),'SnapKV 예산')
        tracks[i]=ix.unsqueeze(0)
    groups=[];s=0
    for r in rows:
        groups.append(list(range(s,s+r[1])));s+=r[1]
    values=calculate_line_scores(tracks,groups)
    return {r[0]:v for r,v in zip(rows,values)}
def evaluate(m,snap=None):
    rows=m['rows'];n=int(m['tokens']);truth={r[0] for r in rows if r[6]}
    check(sum(r[1] for r in rows)==n and len(truth)==int(m['alerts']),'입력 검증')
    check([r[0] for r in rows]==list(range(int(m['start']),int(m['end'])+1)),'라인 ID')
    for c in RATES:
        k=n*(100-c)//100
        chosen=a3(rows,k)
        check(ids(chosen)==m['ref'][str(c)],'이전 A3 결과와 불일치')
        policies={'LogPress A3':{r[0]:int(r[0] in chosen) for r in rows},'StreamingLLM':streaming(rows,n,k)}
        if snap is not None:policies['SnapKV']=snap[str(c)]
        for method,ratios in policies.items():
            sel=chosen if method=='LogPress A3' else project(rows,ratios,c)
            check(set(ratios)=={r[0] for r in rows} and all(0<=v<=1 for v in ratios.values()),'생존율 범위')
            used=round(sum(r[1]*ratios[r[0]] for r in rows))
            check(used<=k and (method=='LogPress A3' or used==k),'예산')
            hit=sel&truth
            rec=dict(window=m['window'],method=method,compression=c,tokens=n,budget=k,used=used,lines=len(sel),hits=len(hit),alerts=len(truth),
                     survival_sum=sum(ratios[i] for i in sorted(truth)),selected=ids(sel),kept=ids(hit),lost=ids(truth-sel))
            for key,j in [('nonerror',7),('middle',8)]:
                g={r[0] for r in rows if r[6] and r[j]}
                rec[key+'_n']=len(g);rec[key+'_hits']=len(sel&g)
            yield rec
def report(records,folder):
    folder.mkdir(exist_ok=True)
    with (folder/'lines.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    methods=list(dict.fromkeys(r['method'] for r in records))
    lines=['# Thunderbird 개발셋 보존율','',f'6개 시간창 · 196,427토큰 · Alert 139줄 · {len(records)}개 조건. 압축률은 제거한 비율이다.',
           '','기존 Week16 방식의 예비 비교다. A3는 완전한 줄을 선택하고 두 베이스라인은 토큰 생존율을 상위 K줄로 환산한다. 이 차이 때문에 아래 첫 표만으로 우위를 판정할 수 없다.',
           '','[선택·보존·소실 ID](lines.csv) · [방법](README.md)','']
    if 'SnapKV' not in methods:lines+=['**SnapKV 개발셋 측정 전**. 미측정값은 집계하지 않았다.','']
    def table(title,key,den,window=None):
        lines.extend(['## '+title,'','| 압축기 | 50% | 70% | 90% |','|---|---:|---:|---:|'])
        for method in methods:
            cells=[method]
            for c in RATES:
                a=[r for r in records if r['method']==method and r['compression']==c and (window is None or r['window']==window)]
                h=sum(r[key] for r in a);n=sum(r[den] for r in a)
                cells.append(('' if key=='survival_sum' else f'{h}/{n} · ')+f'{h/n:.2%}' if n else 'N/A')
            lines.append('| '+' | '.join(cells)+' |')
        lines.append('')
    table('전체 Alert 보존율','hits','alerts')
    lines.extend(['아래 공통 보조 지표는 각 Alert 줄의 토큰 생존 비율을 Layer와 KV Head에 걸쳐 평균한 뒤 139줄에 동일한 가중치를 준다. 줄 단위 Recall과 별도다.',''])
    table('Alert 토큰 평균 생존율','survival_sum','alerts')
    table('중간 위치 Alert','middle_hits','middle_n')
    table('비ERROR Alert · 한 줄이므로 일반화 불가','nonerror_hits','nonerror_n')
    for window in dict.fromkeys(r['window'] for r in records):table('시간창 '+window,'hits','alerts',window)
    if folder!=D:lines=[s.replace('(README.md)','(../README.md)') for s in lines]
    (folder/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print('\n'.join(lines[:23]))
def main():
    data=read(D/'dev.json');out=[]
    if '--offline' in sys.argv:
        for m in data:out.extend(evaluate(m))
        return report(out,D/'offline')
    import torch,transformers
    from snap import snap_scores
    from prepare import chunk
    from extract import ensure
    import extract
    sys.path[:0]=[str(ROOT/'part_C/week16'),str(ROOT)]
    CACHE.mkdir(parents=True,exist_ok=True)
    candidates=[Path.home()/'Downloads/TB_repeat/windows.zip',*Path.home().glob('Downloads/TB_repeat*/windows.zip'),CACHE/'windows.zip']
    extract.Z=next((p for p in candidates if p.is_file()),CACHE/'windows.zip')
    if 'TB_WINDOWS' in os.environ:extract.Z=Path(os.environ['TB_WINDOWS']).expanduser()
    ensure()
    check(torch.backends.mps.is_available(),'MPS 필요')
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,local_files_only=True,use_fast=True)
    meta=dict(model=MODEL,device='mps',torch=str(torch.__version__),transformers=transformers.__version__,os=platform.platform(),
              files={p.name:sha(p.read_bytes()) for p in sorted(D.glob('*.py'))+[D/'dev.json']})
    key=sha(json.dumps(meta,sort_keys=True).encode())[:16]
    model=None
    with zipfile.ZipFile(extract.Z) as z:
        for j,m in enumerate(data,1):
            w=int(m['window']);print(j,'/ 6',w,flush=True)
            b=z.read(f'{w}.log')
            check(sha(b)==m['source'],'원본 해시 불일치')
            tokens,p,g,non,digest=chunk(w,b,tok)
            check(digest==m['input_sha256'] and sha(str(tokens).encode())==m['token_hash'],'토큰 불일치')
            for i,c,*rest in m['rows']:
                f=p['features'][i]
                check(c==len(p['groups'][i]) and rest[:4]==[f[k] for k in ['structure','identifier','position_front','anchor_distance']] and
                      (i in g)==bool(rest[4]) and (i in non)==bool(rest[5]) and bool(rest[6])==(f['position'] is not None and .25<=f['position']<=.75),'특징 불일치')
            file=CACHE/f'{key}_{w}.json'
            if not file.exists():
                if model is None:
                    model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float16,attn_implementation='sdpa',low_cpu_mem_usage=True,local_files_only=True).to('mps').eval()
                scores=snap_scores(tokens,model);n=len(tokens)
                ratios={str(c):snap_ratios(scores,m['rows'],n,n*(100-c)//100) for c in RATES}
                tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(ratios,allow_nan=False));tmp.replace(file)
                del scores
            ratios={c:{int(i):x for i,x in v.items()} for c,v in read(file).items()}
            out.extend(evaluate(m,ratios))
    check(len(out)==54,'측정 누락')
    report(out,D)
    (D/'run.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
