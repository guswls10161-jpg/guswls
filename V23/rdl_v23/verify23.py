"""Independent integer certificate recomputation (no solver) and cryptographic integrity checks for V23."""
from pathlib import Path
import sys, os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contest23 import *
from decimal import Decimal
import zipfile
from functools import lru_cache
OUT=H/'results'
def sig(folder):
    return {x.relative_to(folder).as_posix():sha(x) for x in sorted(folder.rglob('*')) if x.is_file()}
def recheck(job):
    phase,k,rec,quick=job
    folder=dest(phase,k,rec['id'])
    dst=H/'review'/phase/k/(rec['id']+'.json')
    root,m,f=paths(k)
    assert get(folder/'result.json')==rec
    for name,check in m['raw'].items():assert sha(source(root,m['alias'])/name)==check
    for name in ['plan_0.json','partition.z','prefix.json']:
        assert sha(folder/name)==sha(f/name)
    if rec['status']!='certified':
        assert rec['status']=='open'
        return 0
    assert sha(folder/'route.json')==rec['route']==sha(srcfolder(k,rec['id'])/'route.json')
    assert rec['full'] and rec['guided']==0
    if rec['policy'] is not None:assert get(folder/'policy.json')==rec['policy']
    before=sig(folder)
    assert before['audit.json']==rec['audit_sha']
    if quick and dst.exists():
        saved=get(dst)
        assert saved['files']==before and saved['key']==k and saved['id']==rec['id'] and saved['full']
        return 1
    configure(k)
    import cuts20
    cuts20.HOME=H
    from hem23 import activate
    orig=get(folder/'audit.json')
    assert orig['check_s']==rec['check_s'] and get(folder/'generate.json')['gen_s']==rec['gen_s']
    assert rec['proof_s']==rec['check_s']+rec['gen_s']
    v=run.certificate.audit_cert(folder,write=False)
    assert v['full'] and not v['unresolved'] and v['raw_lb']>=v['threshold']
    assert v['witness']['objective']==rec['objective']
    for field in ('raw_lb','threshold','upper','witness','full','unresolved','counts'):
        assert orig[field]==v[field],(k,field)
    with activate(rec['mode']):
        c,t=run.proof_counts(folder,get(folder/'generate.json'),v)
    assert c['proof_lp']==rec['proof_lp'] and c['children']==rec['children'] and c['cuts']==rec['proof_cuts']
    assert before==sig(folder)
    save(dst,dict(key=k,id=rec['id'],full=True,files=before,check_s=v['check_s'],integer_lower=v['raw_lb'],required=v['threshold']))
    return 1
def geometry(k):
    from arcs import score17
    b=k[1:]
    raw=H.parent/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)
    root,m,f=paths(k)
    assert m['raw']==run.raw_inputs(b)
    res={}
    for id in ('full','math'):
        folder=root/'router'/id/b
        route=folder/'route.json'
        w=get(folder/'physical.json')['witness']
        r=score17.audit(raw,route)
        assert sha(route)==r['sha256']
        for name in ('objective','objective_n','objective_q'):assert r[name]==w[name]
        res[id]=r
    assert res['full']['objective']==res['math']['objective']
    return b,res
def checkgeo(jobs):
    from arcs import score17
    with ProcessPoolExecutor(jobs) as pool:
        public=dict(pool.map(geometry,suite('public')))
    assert len(public)==9
    score=sum(score17.WEIGHTS[b.split('_')[0]]*Decimal(r['full']['score'])/3 for b,r in public.items())
    pin(OUT/'geometry.json',dict(public=public,score=str(score),tests=score17.self_test()))
    print('public geometry',score,flush=True)
def review(phases,jobs=5,quick=True):
    tasks=[]
    for phase in phases:
        where=H/'races'/phase
        schedule=get(where/'schedule.json')
        if phase in ['official','controls','fresha','freshb','freshc','transfer','scale']:
            ids=suite('public' if phase in ('official','controls') else (phase if phase in ('transfer','scale') else 'test'))
            expected=[k for k in ids if good(k) and (phase not in ('freshb','freshc') or paths(k)[1]['alias'].startswith('small'))]
            assert sorted(expected)==sorted(g['key'] for g in schedule)
            if phase!='controls':
                from evaluate23 import choices,frozen
                lock=frozen()
            for g in schedule:
                assert g['arms']==(references(g['key']) if phase=='controls' else choices(g['key'],lock))
        spreads={}
        for g in schedule:
            k=g['key']
            r=get(evidence(phase,k))
            start=[a['start_ns'] for a in r]
            spreads[k]=(max(start)-min(start))*1e-9
            assert {a['id'] for a in g['arms']}=={a['id'] for a in r}
            for arm in g['arms']:
                a,=[x for x in r if x['id']==arm['id']]
                assert a['policy']==arm['policy'] and a['mode']==arm.get('mode','off') and a['code']==arm['code']
                tasks.append((phase,k,a,quick))
        pin(OUT/f'start_spread_{phase}.json',spreads)
    with ProcessPoolExecutor(jobs,initializer=init23,initargs=(None,)) as pool:
        reports=list(pool.map(recheck,tasks))
    hist={}
    for phase in phases:
        subset=[r for r,t in zip(reports,tasks) if t[0]==phase]
        hist[phase]=dict(total=len(subset),checked=sum(subset),open=len(subset)-sum(subset))
        pin(OUT/f'verified_{phase}.json',hist[phase])
    print(hist,flush=True)
def export():
    rows=get(H/'races/official/schedule.json')
    assert len(rows)==9 and get(OUT/'verified_official.json')['checked']>=9
    g=get(OUT/'geometry.json')
    files={}
    for k in suite('public'):
        f=dest('official',k,'full')
        assert sha(f/'route.json')==g['public'][k[1:]]['full']['sha256']
        assert sig(f)==get(H/f'review/official/{k}/full.json')['files']
        files[k[1:]+'.json']=(f/'route.json').read_bytes()
    destzip=OUT/'V23_routes.zip'
    with zipfile.ZipFile(destzip,'w') as z:
        for name,body in files.items():z.writestr(zipfile.ZipInfo(name),body,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(destzip) as z:
        assert len(z.namelist())==9 and z.testzip() is None and all(z.read(name)==raw for name,raw in files.items())
    pin(OUT/'package.json',dict(score=g['score'],sha=sha(destzip),files=list(files),official_evaluation=False))
if __name__=='__main__':
    if sys.argv[1]=='geometry':checkgeo(4)
    elif sys.argv[1]=='export':export()
    else:review([v for v in sys.argv[1:] if not v.startswith('--')],int(os.getenv('V23_JOBS','5')),'--deep' not in sys.argv)
