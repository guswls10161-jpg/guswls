"""Reconstruct each V23 preference from Qwen's proposals and three fresh solver runs."""
import argparse,csv,hashlib,sys,random
from functools import lru_cache
from collections import Counter
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from protocol23 import load,save,sha,require,V,HOME
from audit23 import audit_stage


def offspring(n,i):
    pool=load(HOME/f'gen{n-1}.json')
    codes=[row['code'] for row in pool]
    chosen=[codes[i%len(pool)],codes[(i+3)%len(pool)]]
    for digit in '04':
        child=next(c[:7]+digit+c[8:] for c in chosen[:2]+codes
                   if c[:7]+digit+c[8:] not in chosen)
        chosen.append(child)
    require(len(set(chosen))==4,'duplicate treatment')
    return dict(zip(['first','second','lim2','lim8'],chosen,strict=True))


@lru_cache(None)
def profiles():
    path=V/'atplace/profiles.json'
    require(load(V/'atplace/index.json')['profiles_sha']==sha(path),'ATPlace integrity')
    return load(path)


def points_in(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def coords(rows):
    return [(int(r['micro_x']),int(r['micro_y'])) for r in rows if r['group']!='dummy']


def provenance(n,k,files):
    root=V/'corpus'/k
    meta=load(root/'meta.json')
    src=meta['external']
    i=int(k[2:])%50
    parent=meta['parent']
    policies=load(HOME/f'design{n-1}.json')
    perturb=len(k)==5
    gene=policies[(i if perturb else i+3*(n-1))%len(policies)]
    require(meta['genes']==gene['genes'],'layout policy')
    if not perturb:
        require(parent['id']==gene['id'] and meta['kind']=='external','direct layout')
        require(parent['generation']==n-1 and parent['pair']==i,'paired generation')
        require(parent['policy']==('blind' if P.NOGEMMA else 'retrieval'),'wrong prompt arm')
    cases=list(range(1,9)) if P.NOGEMMA else load(P.DECISION)['cases']
    case=cases[(i+2*(n-1))%len(cases)]
    require(1<=case<=8 and meta['ext']==case-1 and src['id']==f'Case{case}','source split')
    path=V/'atplace/cases'/src['id']/(src['id']+'.nets')
    require(sha(path)==src['sha256'],'external data hash')
    files[path.relative_to(V).as_posix()]=sha(path)
    b=meta['alias']
    srcdir=root/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)/'problem'
    for name,h in meta['raw'].items():
        path=srcdir/name
        require(sha(path)==h,'physical input hash')
        files[path.relative_to(V).as_posix()]=h
    rows=points_in(srcdir/'micro_bump.csv')
    points=sorted(coords(rows))
    require(hashlib.sha256(repr(points).encode()).hexdigest()==meta['signature'],'geometry signature')
    if perturb:
        prior=V.parent/'rdl_v22'
        require(meta['kind']=='perturb' and parent in {r['key'] for r in load(prior/'lists/fit.json')},
                'unapproved parent')
        pmeta=load(prior/'corpus'/parent/'meta.json')
        file=prior/'corpus'/parent/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)/'problem/micro_bump.csv'
        require(pmeta['alias']==b and sha(file)==pmeta['raw'][file.name],'parent hash')
        old=points_in(file)
        was=coords(old)
        now=coords(rows)
        change=meta['change']
        j=change['row']
        require([idx for idx,(x,y) in enumerate(zip(was,now,strict=True)) if x!=y]==[j],
                'unexpected physical changes')
        require(list(was[j])==change['prior'] and list(now[j])==change['new'],'pin transfer')
        profile=profiles()[case-1]
        require(profile['split']=='train' and profile['sha256']==src['sha256'],'train profile')
        rng=random.Random(meta['seed']+sum(x*6**j for j,x in enumerate(gene['genes'])))
        require(change['offset_index']==rng.randrange(len(profile['points'])),'gene->pin RNG')
    return meta


def replay(n,commit=False):
    from extend23 import install
    install()
    audit_stage(n-1)
    batch,files,_=P.labels(n)
    raw=load(HOME/f'feedback{n}.json')
    seen={}; histories={}; detail=[]
    for k in sorted({r['board'] for r in raw}):
        root=V/'corpus'/k
        meta=provenance(n,k,files)
        seen[k]=meta['external']['id']
        armmap=offspring(n,int(k[2:])%50)
        b=meta['alias']
        route=sha(root/'inputs'/b/'route.json')
        histories[k]=[]
        for suffix in ('','b','c'):
            phase=f'train{n}{suffix}'
            path=V/'races'/phase/(k+'.json')
            rows=load(path)
            files[path.relative_to(V).as_posix()]=sha(path)
            require({r['id']:r['code'] for r in rows}==armmap and len(rows)==4,'genetic origins')
            common=set()
            for row in rows:
                id_=row['id']
                folder=root/phase/id_/b
                require(load(folder/'result.json')==row,'race vs solver export')
                require(row['mode']=='off' and row['policy']==P.policy(row['code']),'solver controls')
                if row['status']!='certified':continue
                audit=load(folder/'audit.json')
                require(sha(folder/'audit.json')==row['audit_sha'],'audit hash')
                require(row['route']==route==sha(folder/'route.json'),'physical path')
                require(row['proof_s']==row['gen_s']+row['check_s'] and row['check_s']==audit['check_s'],
                        'verification time')
                require(row['full'] and not row['guided'] and audit['full']
                        and not audit['unresolved'] and audit['raw_lb']>=audit['threshold'],'proof')
                require(audit['witness']['objective']==row['objective'],'objective')
                common.add(row['objective'])
            require(len(common)==1,'no common certified value')
            histories[k].append({r['code']:r for r in rows})
    for entry,label in zip(raw,batch,strict=True):
        k=entry['board']
        require(entry['source']==seen[k],'profile mismatch')
        left,right=([r[entry[key]] for r in histories[k]] for key in ('chosen','rejected'))
        for group in (left,right):
            require(all(t['status']=='certified' for t in group),'unverified repetition')
            require(len({(r['proof_lp'],r['children'],r['route'],r['objective']) for r in group})==1,
                    'unstable proof work')
        times=[[t['proof_s'] for t in group] for group in [left,right]]
        wins=sum(x<y for x,y in zip(*times,strict=True))
        ratio=median(times[1])/median(times[0])
        require(times==entry['times'] and wins==entry['wins'] and ratio==entry['ratio'],'timing labels')
        require(wins>=2 and ratio>=1.03 and times[0][0]<times[1][0],'insufficient evidence')
        require([left[0]['proof_lp'],right[0]['proof_lp']]==entry['lp'] and entry['lp'][0]<entry['lp'][1],
                'LP work')
        require([left[0]['children'],right[0]['children']]==entry['nodes']
                and entry['nodes'][0]<=entry['nodes'][1],'child work')
        detail.append(dict(board=k,source=seen[k],fast_arm=left[0]['id'],slow_arm=right[0]['id'],
                           wins=wins,ratio=ratio,weight_prior_to_task_mix=label['weight']))
    require(max(Counter(x['board'] for x in detail).values())<=3,'per-board cap')
    result=dict(stage=n,nogemma=P.NOGEMMA,valid=True,boards=len(seen),pairs=len(detail),
        sources=dict(Counter(seen.values())),wins=dict(Counter(str(x['wins']) for x in detail)),
        fast_arms=dict(Counter(x['fast_arm'] for x in detail)),comparisons=detail,
        protocol_sha=sha(HOME/'protocol.json'),parent_audit_sha=sha(HOME/f'audit{n-1}.json'),
        input_files=files)
    target=HOME/f'lineage{n}.json'
    if commit:save(target,result)
    require(load(target)==result,'lineage changed')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=int,choices=(1,2))
    p.add_argument('--nogemma',action='store_true')
    p.add_argument('--commit',action='store_true')
    opts=p.parse_args()
    result=replay(opts.stage,opts.commit)
    print({k:v for k,v in result.items() if k not in ('comparisons','input_files')})
