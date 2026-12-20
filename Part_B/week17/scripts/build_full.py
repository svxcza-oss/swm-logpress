"""장애별 단일 입력 재생성. 32K 결과와의 비교는 --compare 옵션 사용."""
import argparse, csv, importlib, tempfile
from pathlib import Path
from tokenizers import Tokenizer
from common import HERE, TIMES, DAY, MODEL, read_json, write_json, write_csv, digest, check
split=importlib.import_module('01_split_traces').split

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def compare(old,case,rows,labels):
    mapping=read(old/'03_labels'/case/'line_map.csv')
    check(len(mapping)==len(rows),'line count')
    seen=set()
    reordered=0
    j=0
    for m in read(old/'03_labels/manifest.csv'):
        if m['incident']!=case:continue
        txt=old/m['input']
        check(digest(txt)==m['sha256'],txt)
        lines=txt.read_text(encoding='utf8').splitlines()
        proxies=read(old/m['proxy'])
        check(len(lines)==len(proxies)==int(m['lines']),m)
        for local,(line,proxy) in enumerate(zip(lines,proxies)):
            rec=mapping[j]
            i=int(rec['original_index'])
            check(rec['chunk']==m['chunk'] and int(rec['local_line_id'])==local and
                  rec['line_id']==proxy['line_id'] and i not in seen and
                  all(rec[k]==v for k,v in rows[i].items() if k!='text') and
                  line==rows[i]['text'] and int(proxy['is_alert'])==labels[i]['is_alert'],i)
            seen.add(i)
            reordered+=int(i!=j)
            j+=1
    check(seen==set(range(len(rows))),case)
    print(case,'32K 전체 행 및 라벨 일치. 단순 연결과 순번이 다른 행',reordered)

def build(a,tmp,target):
    base=a.nezha/'rca_data'/DAY
    faults=read_json(base/f'{DAY}-fault_list.json')
    tok=Tokenizer.from_file(str(a.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    summary=[]
    for case,clock in TIMES.items():
        incident,=[x for group in faults.values() for x in group if x['inject_time']==DAY+' '+clock
                   and x['inject_type']=='exception' and x['inject_pod'].startswith(case+'-')]
        src=tmp/case
        split(base,incident,src)
        rows=[r for item in read(src/'trace_index.csv') for r in read(src/item['file'])]
        rows.sort(key=lambda r:int(r['original_index']))
        check([int(r['original_index']) for r in rows]==list(range(len(rows))),case)
        times=[int(r['timestamp_ns']) for r in rows]
        check(times==sorted(times),case)
        dest=target/case
        dest.mkdir()
        f=dest/'input.txt'
        f.write_bytes(''.join(r['text']+'\n' for r in rows).encode())
        text=f.read_text(encoding='utf8')
        check(text.splitlines()==[r['text'] for r in rows],case)
        n=len(tok.encode(text,add_special_tokens=False).ids)
        # 정답 후보는 입력 저장 후에만 읽는다.
        ds,=[x for x in read_json(a.candidates)['incidents'] if x['incident']==incident]
        cand={f"{x['csv_file']}:{x['csv_row_index']}":x for x in ds['evidence_candidates']}
        check(len(cand)==len(ds['evidence_candidates']),case)
        matched=set()
        labels=[]
        mapping=[]
        for i,r in enumerate(rows):
            hits=set(r['sources'].split('|'))&cand.keys()
            for key in hits:
                c=cand[key]
                check(key not in matched and c['trace_id']==r['trace_id'] and
                      str(c['timestamp_ns'])==r['timestamp_ns'] and c['message_pattern'] in r['text'],key)
                matched.add(key)
            labels.append(dict(line_id=i,is_alert=int(bool(hits))))
            mapping.append(dict(line_id=i,**{k:v for k,v in r.items() if k!='text'}))
        check(matched==cand.keys(),case)
        if a.compare:compare(a.compare,case,rows,labels)
        write_csv(dest/'labels.proxy.csv',labels)
        write_csv(dest/'line_map.csv',mapping)
        write_json(dest/'incident.json',incident)
        summary.append(dict(incident=case,inject_utc=incident['inject_time'],lines=len(rows),tokens=n,
                    traces=len({r['trace_id'] for r in rows}),start_line_id=0,
                    within_60s=sum(int(r['within_60s']) for r in rows),
                    candidate_count=sum(r['is_alert'] for r in labels),input=case+'/input.txt',
                    proxy=case+'/labels.proxy.csv',sha256=digest(f)))
        print(case,n,'tokens',summary[-1]['candidate_count'],'candidates')
    write_csv(target/'manifest.csv',summary)
    write_json(target/'tokenizer_info.json',dict(model=MODEL,sha256=digest(a.tokenizer),add_special_tokens=False,truncation=False))
    (target/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(target)}\n' for p in sorted(target.rglob('*')) if p.is_file()),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--nezha',type=Path,default=Path.home()/'projects/Nezha')
    p.add_argument('--candidates',type=Path,default=Path.home()/'projects/swm-logpress/Part_B/week12/output/nezha_exception_dataset.json')
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--compare',type=Path,help='기존 nezha_steps/work/all 폴더')
    p.add_argument('--output',type=Path,default=HERE.parent/'rebuilt')
    a=p.parse_args()
    if not a.tokenizer:
        from huggingface_hub import hf_hub_download
        a.tokenizer=Path(hf_hub_download(MODEL,'tokenizer.json'))
    check(not a.output.exists(),'기존 폴더 보호. 새 --output 경로를 지정하세요.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as t:
        tmp=Path(t)
        target=tmp/'data'
        target.mkdir()
        build(a,tmp,target)
        target.rename(a.output)
