from collections import defaultdict
import hashlib
def sha(b):return hashlib.sha256(b).hexdigest()
def chunk(w,b,tok):
    from ablation_core import parse_chunk_source,prepare_combined
    from data_bridge import build_token_map
    from window_extractor import detect_level
    nodes=defaultdict(list)
    lines=[]
    truth=set()
    for i,row in enumerate(b.decode('utf8').split('\n')[:-1]):
        label,txt=row.split(None,1)
        if label!='-':truth.add(i)
        ts,_,node=txt.split()[:3]
        assert int(ts)//3600==w
        nodes[node].append((int(ts),i))
        lines.append(txt+'\n')
    pos={}
    for node,group in nodes.items():
        for rank,(_,i) in enumerate(sorted(group)):
            pos[i]=dict(node=node,position=rank/(len(group)-1) if len(group)>1 else None)
    # 사전에 정한 중앙 행부터 앞으로 읽고 라인 경계에서만 종료
    start=len(lines)//2
    lo,hi=start,min(start+2048,len(lines))+1
    while lo+1<hi:
        j=(lo+hi)//2
        if len(tok(''.join(lines[start:j]),add_special_tokens=False,truncation=False,verbose=False)['input_ids'])<=32768:lo=j
        else:hi=j
    text=''.join(lines[start:lo])
    ids,mapping=build_token_map(text,list(range(start,lo)),tok)
    if not 30000<=len(ids)<=32768:raise ValueError(f'{w} 청크 길이 {len(ids)} 확인 필요')
    src=parse_chunk_source(text,start)
    p=prepare_combined(mapping,src,pos,distance_scale=1024)
    non={i for i in src if detect_level(src[i]['content'])['level']!='ERROR'}
    return ids,p,truth&set(src),non,sha(text.encode())
