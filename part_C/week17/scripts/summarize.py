"""Rebuild GitHub Markdown only from validated result files. No model required."""
from pathlib import Path
import hashlib,csv,json,math
folder=Path(__file__).resolve().parents[1]
def read(name):
    with (folder/'results'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(ok,m):
    if not ok:raise ValueError(m)
def ids(s):return set() if s=='없음' else set(map(int,s.split(',')))
def show(s):return ', '.join(map(str,sorted(s))) or '없음'
def build():
    d=json.loads((folder/'results/run.json').read_text())
    m=d['cache_identity']
    check(m['tokens']==32727 and m['query_mode']=='all_queries' and m['model']=='Qwen/Qwen2.5-7B-Instruct' and m['block_size']==16 and m['prefill_step']==128 and m['qk_dtype']=='float32' and d['attention_gain']==.2 and d['seed']==0,'run.json')
    lines=read('line_scores.csv')
    actual={int(r['line_id']):r for r in lines}
    gt={i for i,r in actual.items() if int(r['alert'])}
    check(len(lines)==289 and set(actual)==set(range(5589,5878)) and len(gt)==54 and sum(int(r['tokens']) for r in lines)==32727,'input')
    results=read('retention.csv')
    delta=read('changes.csv')
    check(len(results)==9 and len(delta)==3,'row count')
    moved=sum(r['a3_rank']!=r['full_rank'] for r in lines)
    md=['# Thunderbird · 전체 Query가 LogPress의 선택을 바꿨는가?','',
        'Qwen2.5-7B-Instruct · FP16 · MPS　|　Window 314927 / Chunk 13　|　32,727토큰 · 289줄 · Alert 54개','',
        '[보존율 및 ID](results/retention.csv) · [선택 변화](results/changes.csv) · [라인 점수](results/line_scores.csv) · [실행 설정](results/run.json)','',
        '## 압축률별 Alert 보존율','',
        '| 압축률 | A3 | A4-512 | A4-Full | Full − 512 |','|---|---:|---:|---:|---:|']
    details=[]
    same=0
    for rate,(cost,count,hits) in zip((50,70,90),[(16357,115,54),(9803,69,30),(3245,23,11)]):
        groups=[]
        cells=[]
        for policy in ('A3','A4-512','A4-Full'):
            x,=[r for r in results if int(r['compression_pct'])==rate and r['policy']==policy]
            s={i for i,r in actual.items() if int(r[f'{policy}_{rate}'])}
            h=len(gt&s)
            used=sum(int(actual[i]['tokens']) for i in s)
            check(s==ids(x['selected_ids']) and gt&s==ids(x['alert_ids']) and len(s)==int(x['lines']) and h==int(x['kept_alerts']) and int(x['alerts'])==54 and abs(float(x['recall_pct'])-100*h/54)<.00001 and used==int(x['kept_tokens'])<=32727*(100-rate)//100,policy)
            if policy!='A4-Full':check((used,len(s),h)==(cost,count,hits),policy)
            groups.append(s)
            cells.append(f'{h}/54 ({100*h/54:.2f}%)')
        a,t,f=groups
        check(a==t,'A3/512')
        same+=int(t==f)
        plus=f-t
        minus=t-f
        j=len(t&f)/len(t|f)
        diff=100*(len(f & gt)-hits)/54
        y,=[r for r in delta if int(r['compression_pct'])==rate]
        check(ids(y['added'])==plus and ids(y['dropped'])==minus and ids(y['added_alerts'])==plus & gt and ids(y['dropped_alerts'])==minus & gt and math.isclose(float(y['jaccard']),j) and abs(float(y['full_minus_512_pp'])-diff)<.00001,'changes')
        md.append(f"| {rate}% | "+" | ".join(cells)+f" | {diff:+.2f}%p |")
        details += [f'### 압축률 {rate}%','',f'전체 선택 라인 {len(t)} → {len(f)}개 · Jaccard {j:.4f} · Alert ID {"일치" if (t & gt)==(f & gt) else "변경"}','',
          f'- 새로 보존한 Alert　{show(plus & gt)}',f'- 제외된 Alert　{show(minus & gt)}','',
          '<details><summary>전체 라인 ID 차이와 Full의 보존 Alert 보기</summary>','',f'- 추가　{show(plus)}',f'- 제외　{show(minus)}',f'- Full 보존 Alert　{show(f & gt)}','','</details>','']
    md+=['',f'세 압축률 중 **{same}개**에서 A4-512와 A4-Full의 전체 선택 ID가 일치했다. A3에서 A4-Full로 바꿨을 때 전체 289줄 중 **{moved}줄**의 점수 순위가 이동했다.','',
         '## A4-512와 A4-Full의 라인 차이','',*details,'## 계산과 해석','',
         '1. A3는 구조와 식별자 각 0.5, 위치와 앵커 거리 각 0.2를 더한다. A4는 여기에 정규화한 Attention 점수의 0.2배를 더한다.',
         '2. 512는 마지막 512개 Query, Full은 전체 Query에서 각 Key가 받은 확률을 집계한다. Full은 누적합을 해당 Key를 볼 수 있는 Query 수로 나눈 뒤 Head·Layer와 라인별로 평균을 내고 Min-Max 정규화한다.',
         '3. 토큰 예산 안에서 점수가 높은 줄부터 통째로 선택한다. 선택 후 Alert 54개 중 남은 비율을 계산한다. Jaccard는 두 선택 ID 집합의 교집합 크기를 합집합 크기로 나눈 값이다.','',
         'Full은 저장된 점수로 라인을 선택한 오프라인 평가다. Full의 물리적 KV 압축이나 디코딩을 검증하지 않았다. 계산 블록 크기도 512는 32, Full은 16으로 달라 반올림 영향이 가능하다. 단일 청크에서 얻은 결과이며 실제 RCA 정확도는 측정하지 않았다.','',
         '## 재현','',
         '저장소 루트에서 기존 Week16 가상환경, 원본 Chunk13과 metadata, 위치 CSV, Week14 또는 Week16의 세 압축률별 JSON 및 모델 토크나이저가 필요하다. [A4_full.py](scripts/A4_full.py)가 Part C 선택기와 기존 참조 결과를 사용한다. [512 계산 코드](scripts/reference/blockwise_attention.py)와 [기존 실행부](scripts/reference/run_real_kv_blockwise.py)는 검토용 사본이다. Full 재계산에 필요한 Part D V2 누적 함수는 A4_full.py에 포함돼 있다.','',
         '```bash','python week17/retention/scripts/summarize.py  # 저장된 데이터로 표만 다시 작성','python week17/retention/scripts/A4_full.py --cache-only  # 기존 V2 캐시가 있을 때','```','',
         '캐시가 없다면 --cache-only를 빼고 실행한다. 이 경우 로컬에 저장된 Qwen 7B 모델을 MPS에 로드할 수 있다. 모델 가중치와 .pt 캐시는 배포하지 않는다.']
    (folder/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print('PASS Thunderbird 9 conditions')
if __name__=='__main__':build()
