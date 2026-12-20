"""Check distributed files without external packages."""
from pathlib import Path
import csv,hashlib
root=Path(__file__).resolve().parents[1]
chunks=root/'chunks32k'
full=root/'full'
def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def check(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for row in (full/'SHA256SUMS').read_text().splitlines():
    h,p=row.split('  ',1)
    check(digest(full/p)==h,p)
ms=rows(chunks/'03_labels/manifest.csv')
check(len(ms)==79,'manifest')
gid=0
for case in rows(full/'manifest.csv'):
    name=case['incident']
    labels=rows(full/case['proxy'])
    lines=(full/case['input']).read_text().splitlines()
    src=rows(full/name/'line_map.csv')
    mapping=rows(chunks/'03_labels'/name/'line_map.csv')
    n=len(lines)
    check(n==len(src)==len(labels)==len(mapping)==int(case['lines']),name)
    check(all(int(src[i]['timestamp_ns'])<=int(src[i+1]['timestamp_ns']) for i in range(n-1)),name)
    seen=set()
    owners={}
    tokens=0
    j=0
    for m in ms:
        if m['incident']!=name:continue
        p=chunks/m['input']
        x=p.read_text().splitlines()
        y=rows(chunks/m['proxy'])
        check(digest(p)==m['sha256'] and len(x)==len(y)==int(m['lines']) and int(m['tokens'])<=32000,p)
        check(gid==int(m['start_line_id']) and sum(int(v['is_alert']) for v in y)==int(m['candidate_count']),p)
        tokens+=int(m['tokens'])
        for k,(t,l) in enumerate(zip(x,y)):
            r=mapping[j]
            i=int(r['original_index'])
            check(i not in seen and 0<=i<n and t==lines[i] and l['is_alert']==labels[i]['is_alert'],gid)
            check(int(labels[i]['line_id'])==i and int(l['line_id'])==gid==int(r['line_id']),gid)
            check(r['chunk']==m['chunk'] and int(r['local_line_id'])==k and all(r[key]==v for key,v in src[i].items() if key!='line_id'),gid)
            check(owners.setdefault(r['trace_id'],m['chunk'])==m['chunk'],gid)
            seen.add(i)
            j+=1
            gid+=1
    check(len(seen)==n and len(owners)==int(case['traces']) and tokens==int(case['tokens']),name)
    check(sum(int(l['is_alert']) for l in labels)==int(case['candidate_count']),name)
    print('PASS',name,n,tokens)
check(gid==77166,gid)
