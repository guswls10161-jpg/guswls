"""Regenerate signal positions on a template grid, keeping all routing rules and dummy occupancy."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H/'engine')]
import run
from run import save,get,sha
import random,math,io,csv,hashlib,re,time
import numpy as np
from functools import lru_cache

def source(root,b):
    return root/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)/'problem'
def rows(d):
    with (d/'micro_bump.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def active(t):return [r for r in t if r['group']!='dummy']
def xy(r):return int(r['micro_x']),int(r['micro_y'])
def digest(t):
    return hashlib.sha256(repr(sorted(xy(r) for r in active(t))).encode()).hexdigest()
@lru_cache(None)
def template(b):
    src=source(H.parent,b)
    yaml=(src/f'input_{b}.yaml').read_text(encoding='utf-8-sig')
    shape=np.array([int(re.search(r'^  '+k+r':\s+(\d+)',yaml,re.M)[1])//48 for k in ('W','H')])
    grid=np.indices(shape+1).reshape(2,-1).T
    tab=rows(src)
    assert len(tab) in (len(active(tab)),len(grid))
    if len(tab)==len(grid): assert {xy(r) for r in tab}==set(map(tuple,grid*48))
    return shape,grid,tab,active(tab)
@lru_cache(None)
def originals():return {digest(rows(source(H.parent,b))) for b in run.BOARDS}
@lru_cache(None)
def external():return get(H/'atplace/profiles.json')
def layout(key,seed,kind,genes,b='small_1',ext=None,parent=None):
    assert re.fullmatch('[a-zA-Z0-9_-]+',key) and len(genes)==6 and all(0<=x<=5 for x in genes)
    shape,grid,tab,live=template(b)
    rng=np.random.default_rng(seed)
    g,e,c,a,o,d=np.array(genes)/5.
    n=len(live)
    k=round((8-3*c+2*g)*(n/100)**.85)
    rnd=rng.uniform(size=(k,2))
    prof=None
    if ext is not None:
        prof=external()[ext]
        assert prof['split']==('test' if key.startswith('z') else 'transfer' if key.startswith('x') else 'train')
        p=np.asarray(prof['points'],float)
        assert p.ndim==2 and p.shape[1]==2 and p.min()>=0 and p.max()<=1
        rnd=p[rng.choice(len(p),k,replace=False)]
    if kind=='islands' or kind=='external':
        z=rnd
    elif kind=='bands':
        z=rnd.copy()
        z[:,0]=np.clip(.14+.72*(np.arange(k)%3)/2+.055*(rnd[:,0]-.5),0,1)
    elif kind=='border':
        z=rnd.copy()
        z[np.arange(k),np.arange(k)%2]=np.where(np.arange(k)%4<2,.06,.94)
    elif kind=='ring':
        theta=(np.arange(k)+.35*rnd[:,0])*2*np.pi/k
        z=.5+np.c_[np.sin(theta),np.cos(theta)]*(.29+.19*rnd[:,1:])
    elif kind=='diagonal':
        z=np.c_[rnd[:,0],.05+.9*rnd[:,0]+.12*(rnd[:,1]-.5)]
    elif kind=='checker':
        a1=int(math.ceil(math.sqrt(k)))
        z=(np.c_[np.arange(k)%a1,np.arange(k)//a1]+.25+.5*rnd)/a1
    else:raise ValueError(kind)
    z=.5+np.sign(z-.5)*(.5*np.abs(2*z-1)**(1.25-.7*e))*(.83+.15*g-.12*o)
    centers=np.clip(z*shape,4,shape-4)
    # Distribute signals across staggered sublattices. A density digit controls the
    # fraction of interleaved odd sites, rather than changing the bump pitch.
    ok=np.all((grid>=2)&(grid<=shape-2),axis=1)
    pool=grid[ok]
    use=np.zeros(len(pool),bool)
    idx=rng.permutation(np.arange(n)%k)
    picked=np.empty((n,2),int)
    for j,ctr in enumerate(centers):
        inds=np.flatnonzero(idx==j)
        parity=(pool.sum(axis=1)+j)%2
        stretch=1.+a*1.5
        weights=np.array([stretch,1/stretch])[::(-1 if j%2 else 1)]
        err=np.sum(((pool-ctr)*weights)**2,axis=1)
        odd=rng.random(len(pool))>(.03+.25*d)
        err+=parity*odd*1000.+rng.random(len(pool))*(5+14*(1-c))
        err[use]=np.inf
        win=np.argpartition(err,len(inds))[:len(inds)]
        use[win]=True
        picked[inds]=pool[win]
    order=np.argsort((picked[:,1]+picked[:,0]*.2)*(1-o)+o*rng.random(n)*shape[1])
    placed=picked[order]*48
    assert len(set(map(tuple,placed)))==len(live)
    free=sorted(set(map(tuple,grid*48))-set(map(tuple,placed))) if len(tab)>n else []
    dest=source(H/'corpus'/key,b)
    for tries in range(5):
        try:
            dest.mkdir(exist_ok=True,parents=True)
            break
        except PermissionError:
            if tries==4:raise
            time.sleep(.08*2**tries)
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(tab[0]),lineterminator='\n')
    w.writeheader()
    for r,p in zip(live+[q for q in tab if q['group']=='dummy'],list(placed)+free,strict=True):
        w.writerow(dict(r,micro_x=p[0],micro_y=p[1]))
    raw={}
    for name in (f'input_{b}.yaml','micro_bump.csv','C4_candidate.csv'):
        blob=s.getvalue().encode() if name=='micro_bump.csv' else (source(H.parent,b)/name).read_bytes()
        path=dest/name
        if not path.exists():path.write_bytes(blob)
        assert path.read_bytes()==blob
        raw[name]=sha(path)
    sig=digest(rows(dest))
    assert sig not in originals()
    meta=dict(key=key,seed=seed,kind=kind,genes=list(map(int,genes)),alias=b,n=n,raw=raw,signature=sig,
        external=prof and {x:prof[x] for x in ('id','source','sha256')},ext=ext,parent=parent)
    out=H/'corpus'/key/'meta.json'
    if out.exists():assert get(out)==meta
    else:save(out,meta)
    return key
