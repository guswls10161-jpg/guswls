"""V23. Regenerate all public prefixes from the three original inputs. No use of archived routes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab22 import *
from collections import Counter

def public():
    ks=[]
    for b in run.BOARDS:
        k='p'+b
        src=source(H.parent,b)
        d=source(H/'corpus'/k,b)
        d.mkdir(parents=True,exist_ok=True)
        raw={}
        for fn in (f'input_{b}.yaml','micro_bump.csv','C4_candidate.csv'):
            if not (d/fn).exists():shutil.copyfile(src/fn,d/fn)
            raw[fn]=sha(d/fn)
            assert raw[fn]==sha(src/fn)
        meta=dict(key=k,kind='public',alias=b,n=len(active(rows(d))),raw=raw,signature=digest(rows(d)))
        dst=H/'corpus'/k/'meta.json'
        if not dst.exists():save(dst,meta)
        assert get(dst)==meta
        ks.append(k)
    save(H/'lists/public.json',ks)
    return list(reversed(ks))

def locked(phase,keys):
    dst=H/f'lists/{phase}.json'
    if dst.exists():assert get(dst)==keys
    else:save(dst,keys)
    seen=set(originals())
    seen.update(get(p)['signature'] for p in (H.parent/'rdl_v22/corpus').glob('*/meta.json'))
    pairs={}
    for p in (H/'corpus').glob('*/meta.json'):
        m=get(p)
        if m['kind']=='public':continue
        sig=m['signature']
        assert sig not in seen,m
        if sig in pairs:
            a,b=pairs[sig],m['key']
            # An unchanged layout for an identical paired seed is a real null effect.
            assert a.startswith('t') and a[:2]==b[:2] and abs(int(a[2:])-int(b[2:]))==50,(a,b)
        pairs[sig]=m['key']
    return keys

def tests():
    ks=[]
    for j in range(30):
        t=j%5
        typ=['ring','checker','diagonal','external','external'][t]
        ext=8+(t==4) if t>2 else None
        b=('medium_' if j>=25 else 'small_')+str(1+(j%3))
        genes=[random.Random(2300100+j*9+i).randrange(6) for i in range(6)]
        ks.append(layout('z%03d'%j,233101+j,typ,genes,b,ext))
    return locked('test',ks)
def work(ks,jobs):
    parallel(prepare,ks,jobs)
    print(Counter(get(paths(k)[0]/'result.json')['status'] for k in ks),flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    ks=public() if stage=='public' else tests() if stage=='test' else get(H/f'lists/{stage}.json')
    work(ks,int(sys.argv[2]))
