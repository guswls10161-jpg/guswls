from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contest23 import *
from collections import Counter
from boards22 import originals,rows,digest,external
from concurrent.futures import ProcessPoolExecutor

def geom(k):
    from arcs import score17 as validator
    root,m,f=paths(k)
    b=m['alias']
    inputs=source(root,b)
    assert all(sha(inputs/n)==h for n,h in m['raw'].items())
    assert digest(rows(inputs))==m['signature']
    result=get(root/'result.json')
    status=result['status']
    assert status in ('no_candidate','routed','not_lifted','mip_limit')
    out=dict(status=status,signature=m['signature'],kind=m['kind'],board=b,origin=m.get('external'))
    if status!='routed':return out
    # No competition reference exists for synthetic geometry. Directly run the
    # independent raw polygon/segment checks without assigning a benchmark score.
    config,=inputs.glob('*.yaml')
    w,h,counts,limits=validator.parameters(config)
    terms={};micro=set();sites=set()
    for r in rows(inputs):
        coord=validator.point([int(r['micro_x']),int(r['micro_y'])],w,h)
        assert coord not in micro
        micro.add(coord)
        if r['group']!='dummy':
            key=r['group']+'_'+r['micro_id']
            assert key not in terms
            terms[key]=coord
    assert Counter(k.split('_')[0] for k in terms)==counts
    with (inputs/'C4_candidate.csv').open(encoding='utf-8-sig',newline='') as file:
        for r in csv.DictReader(file):
            coord=validator.point([int(r['C4_x']),int(r['C4_y'])],w,h)
            assert coord not in sites
            sites.add(coord)
    route=f/'route.json'
    a=validator.polylines(validator.parse(route.read_bytes()),w,h,terms,micro,sites,limits)
    physical=get(f/'physical.json')
    assert physical['route_sha']==sha(route)
    for key in ('objective','objective_n','objective_q'):
        assert a[key]==physical['witness'][key]
    assert abs(float(a['objective'])-result['obj'])<1e-6
    return dict(out,route=sha(route),objective=a['objective'],nets=a['nets'])

def check():
    groups={}
    train=external()
    assert sha(H/'atplace/profiles.json')==get(H/'atplace/index.json')['profiles_sha']
    for r in train:assert r['sha256']==sha(H/'atplace/cases'/r['id']/(r['id']+'.nets'))
    decision=get(H/'external/decision.json')
    transfer=get(H/'lists/transfer_sources.json')
    assert sha(H/'external/followup/profiles.json')==transfer['file']
    for n in [1,2]:
        for tag in ['g','c']:
            ids=decision['cases'] if tag=='g' else list(range(1,9))
            q=H/'qwen'/('nogemma' if tag=='c' else '')
            design=get(q/f'design{n-1}.json')
            ks=sum([suite(f'{tag}{n}_{j}') for j in [0,24,36,200]],[])
            assert len(set(ks))==68
            for i,key in enumerate(ks):
                r,m,f=paths(key)
                idx=i if i<48 else i-48
                a=(idx+3*(n-1))%12 if i<48 else idx%12
                assert m['genes']==design[a]['genes']
                case=ids[(idx+2*(n-1))%len(ids)]-1
                assert m['ext']==case and train[case]['split']=='train'
                assert m['external']['sha256']==train[case]['sha256']
            assert all(v['board'] in ks for v in get(q/f'feedback{n}.json'))
            groups[tag+str(n)]=ks
        for x,y in zip(groups['g'+str(n)],groups['c'+str(n)]):
            a,b=paths(x)[1],paths(y)[1]
            assert (a['seed'],a['kind'],a['alias'])==(b['seed'],b['kind'],b['alias'])
    for name in ['test','scale','transfer']:
        groups[name]=suite(name)
        for k in groups[name]:
            m=paths(k)[1]
            if m.get('external'):
                idx=m['ext']
                if name=='test':
                    assert idx in [8,9] and train[idx]['split']=='test'
                    assert m['external']['sha256']==train[idx]['sha256']
                else:
                    assert name=='transfer' and m['external']['sha256']==transfer['profiles'][idx]['sha256']
                    assert transfer['profiles'][idx]['arm']==('gemma' if k.startswith('x0') else 'fixed')
    allk=sum(groups.values(),[])
    assert len(set(allk))==len(allk)==330
    with ProcessPoolExecutor(4) as pool: data=dict(zip(allk,pool.map(geom,allk)))
    previous=set(originals())
    previous.update(get(f)['signature'] for f in (H.parent/'rdl_v22/corpus').glob('*/meta.json'))
    seen={};same=[]
    for k,m in data.items():
        sig=m['signature']
        assert sig not in previous
        if sig in seen:
            old=seen[sig]
            assert k.startswith('t') and k[:2]==old[:2] and abs(int(k[2:])-int(old[2:]))==50
            same.append([k,old])
        seen[sig]=k
    report=dict(groups={name:dict(Counter(data[k]['status'] for k in ks)) for name,ks in groups.items()},
        identical_paired=same,records=len(allk),unique=len(seen),checked=sum('route' in m for m in data.values()),
        exact_test_train_overlap=0,boards=data)
    pin(H/'results/synthetic_validation.json',report)
    print({k:v for k,v in report.items() if k not in ['boards','identical_paired']})
if __name__=='__main__':check()
