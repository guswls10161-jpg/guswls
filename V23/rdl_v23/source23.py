"""Only convert the ten verified ATPlace input files, never execute third-party programs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from boards22 import *
import urllib.request,concurrent.futures as cf
SOURCE=H/'atplace'
PIN='fe3dbfdaf78dc0ddeac3a2cfc3a85ff0971f88df'
BASE=f'https://raw.githubusercontent.com/PKU-IDEA/ATPlace_pub/{PIN}/'
def read_file(name):
    dest=SOURCE/name
    if dest.exists():return dest.read_bytes()
    dest.parent.mkdir(parents=True,exist_ok=True)
    for trial in range(3):
        try:
            with urllib.request.urlopen(BASE+name,timeout=25) as res:b=res.read(2_000_001)
            assert len(b)<2_000_001
            dest.write_bytes(b)
            return b
        except OSError:
            if trial==2:raise
            time.sleep(2)
def make(item):
    case=item['case']
    rel=f'cases/{case}/{case}.nets'
    content=read_file(rel)
    digest=hashlib.sha256(content).hexdigest()
    assert digest==item['nets_sha256']
    pts=[]
    for row in content.decode().splitlines():
        p=row.split()
        if p and p[0]=='NetDegree':assert p[-1]=='2'
        if len(p)==5 and p[2]==':':
            assert all(v.startswith('%') for v in p[3:])
            pts.append([.5+float(v[1:])/100 for v in p[3:]])
    assert len(pts)==int(item['pins']) and 0<=np.min(pts)<=np.max(pts)<=1
    assert len(set(map(tuple,pts)))==int(item['unique_xy'])
    return dict(id=case,split='train' if int(case[4:])<=8 else 'test',source=BASE+rel,sha256=digest,points=pts)
if __name__=='__main__':
    lic=read_file('LICENSE')
    assert b'MIT License' in lic
    src=H.parent/'research/v22_external_models/atplace_cases.csv'
    with src.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with cf.ThreadPoolExecutor(4) as pool:profs=list(pool.map(make,rows))
    assert len(profs)==10 and sum(len(r['points']) for r in profs)==107800
    save(SOURCE/'profiles.json',profs)
    save(SOURCE/'index.json',dict(commit=PIN,license_sha=sha(SOURCE/'LICENSE'),reference_sha=sha(src),profiles_sha=sha(SOURCE/'profiles.json'),
         sources=[{k:v for k,v in row.items() if k!='points'} for row in profs]))
    print('ATPlace verified',[(r['id'],len(r['points'])) for r in profs])
