"""한 번의 순차 읽기로 개발용 6개 창만 저장한다. 원본은 읽기 전용."""
from pathlib import Path
import csv,sys,os,gzip,tarfile,subprocess,hashlib,zipfile,shutil
from contextlib import contextmanager
D=Path(__file__).resolve().parent
P={int(r['window']):r for r in csv.DictReader((D/'plan.csv').open()) if r['split']=='dev'}
Z=Path(os.getenv('W18_CACHE',D))/'windows.zip'
URL='https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1'
def locate():
    if os.getenv('TB_RAW'):return Path(os.environ['TB_RAW']).expanduser()
    for base in [D,Path.home()/'Downloads',Path.home()/'projects',Path.home()/'Desktop',Path.home()/'Documents']:
        for root,dirs,files in os.walk(base):
            dirs[:]=[s for s in dirs if not s.startswith('.') and s!='node_modules']
            for f in files:
                if f.lower() in ('thunderbird.log','thunderbird.tar.gz','thunderbird.log.gz','thunderbird.tgz'):
                    return Path(root)/f
    if '--download' not in sys.argv:sys.exit('Thunderbird 원본이 없습니다. TB_RAW 경로를 지정하거나 --download 옵션을 사용하세요.')
    dest=Z.parent/'Thunderbird.tar.gz'
    print('원본 없음. LogHub Thunderbird 압축본 다운로드',flush=True)
    tmp=dest.with_suffix('.partial')
    subprocess.run(['curl','-fL','--retry','3','-C','-','-o',str(tmp),URL],check=True)
    tmp.replace(dest)
    return dest
@contextmanager
def stream(p):
    if p.name.lower().endswith(('.tar.gz','.tgz')):
        with tarfile.open(p,'r|gz') as t:
            for m in t:
                if m.isfile() and Path(m.name).name.lower()=='thunderbird.log':
                    with t.extractfile(m) as f:yield f
                    return
        raise ValueError('Thunderbird.log 없음')
    else:
        with (gzip.open if p.suffix=='.gz' else open)(p,'rb') as f:yield f
def verify(w,rows):
    n=sum(r.split(None,1)[0]!=b'-' for r in rows)
    if (len(rows),n)!=(int(P[w]['logs']),int(P[w]['alerts'])):
        raise ValueError(f'{w} 실제 행/Alert {len(rows)}/{n}, 기존 집계 {P[w]}와 다름. 데이터 버전 및 파싱 확인 필요')
def extract(p):
    print('원본',p,flush=True)
    rows={w:[] for w in P}
    with stream(p) as f:
        for i,line in enumerate(f,1):
            if i%5000000==0:print(i,'행 검사',flush=True)
            a=line.split(None,2)
            if len(a)==3 and a[1].isdigit():
                w=int(a[1])//3600
                if w in rows:rows[w].append(line.rstrip(b'\r\n')+b'\n')
    tmp=Z.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',8) as z:
        for w,v in rows.items():
            verify(w,v)
            z.writestr(f'{w}.log',b''.join(v))
    tmp.replace(Z)
def ensure():
    if not Z.exists():extract(locate())
    with zipfile.ZipFile(Z) as z:
        for w in P:verify(w,z.read(f'{w}.log').splitlines())
    print('개발용 6개 창의 행 수 및 Alert 수 일치',Z)
if __name__=='__main__':ensure()
