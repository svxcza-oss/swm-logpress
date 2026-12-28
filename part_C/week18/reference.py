"""기존 314927 Chunk 13의 두 방법을 재계산하고 저장된 SnapKV 선택과 정답을 대조."""
from experiment import *
def main():
    base=ROOT/'part_C/week16/output'
    p=read(base/'chunk13_features.json')['prepared']
    prev=read(base/'week16_extra.json')
    gold=set(prev['alerts'])
    with (base/'chunk13_alert_labels.csv').open(encoding='utf-8-sig') as f:
        check(gold=={int(r['line_id']) for r in csv.DictReader(f) if int(r['is_alert'])},'gold')
    rows=[]
    for i in sorted(map(int,p['groups'])):
        f=p['features'][str(i)]
        rows.append([i,len(p['groups'][str(i)]),*[f[k] for k in ['structure','identifier','position_front','anchor_distance']]])
    n=sum(r[1] for r in rows)
    check(n==32727 and len(gold)==54 and len(rows)==289,'input')
    report=['# Week16 단일 청크 대조','', '314927, Chunk 13 · 32,727토큰 · 289줄 · Alert 54줄. 개발 6개 창 집계에서 제외했다.',
        'A3와 StreamingLLM은 저장된 특징과 토큰 수로 재계산했다. SnapKV는 Week16의 저장된 선택 ID를 라벨과 다시 대조했다. 신규 모델 실행 결과와 구분한다.','',
        '| 제거율 | A3 | StreamingLLM | SnapKV |','|---|---:|---:|---:|']
    details=[]
    for c,suffix in zip(RATES,['','_c70','_c90']):
        k=n*(100-c)//100
        a=a3(rows,k);st=project(rows,streaming(rows,n,k),c)
        check(a==set(read(base/('7b_fp16_32k'+suffix+'.json'))['ablation']['A3_plus_anchor_distance']['selected_line_ids']),'A3')
        check(st==set(prev['StreamingLLM'][str(c)]['selected_global_ids']),'stream')
        sn=set(prev['SnapKV'][str(c)]['selected_global_ids'])
        check(sn&gold==set(prev['SnapKV'][str(c)]['alert_ids']),'snap')
        cells=[str(c)+'%']
        for method,sel in zip(('A3','StreamingLLM','SnapKV'),[a,st,sn]):
            hits=len(gold&sel);cells.append(f'{hits}/54 ({hits/54:.2%})')
            details.append(f'- {c}% {method} · '+ids(gold&sel))
        report.append('| '+' | '.join(cells)+' |')
    (D/'REFERENCE.md').write_text('\n'.join(report+['','## 보존 Alert ID','']+details)+'\n',encoding='utf8')
if __name__=='__main__':main()
