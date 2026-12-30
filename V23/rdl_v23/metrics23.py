"""Paired outcome analysis. A failed attempt is never counted as an improvement."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contest23 import *
from statistics import median
from decimal import Decimal
from collections import defaultdict
from io import StringIO
OUT=H/'results'
def fmt_csv(stem,rs):
    assert rs
    OUT.mkdir(exist_ok=True)
    keys=list(dict.fromkeys(k for r in rs for k in r))
    stream=StringIO(newline='')
    w=csv.DictWriter(stream,keys,lineterminator='\n')
    w.writeheader();w.writerows(rs)
    (OUT/(stem+'.csv')).write_text(stream.getvalue(),encoding='utf-8-sig')

def ctrl_summary(which='public'):
    keys=suite(which)
    rows=[]
    for k in keys:
        r,m,f=paths(k)
        if not (r/'controls.json').exists():continue
        ctrl=get(r/'controls.json')
        assert len(ctrl['rows'])==5
        for id,v in ctrl['rows'].items():
            rows.append(dict(key=k,arm=id,attempt_limit=ctrl['attempt_limit'],**v))
    fmt_csv('routing_'+which,rows)
    summary={}
    for arm in ['math','neither','noPPO','noGNN','full']:
        matched=[r for r in rows if r['arm']==arm]
        common=[r for r in matched if all(y['valid'] for y in rows if y['key']==r['key'])]
        summary[arm]=dict(plans=len(matched),valid=sum(r['valid'] for r in matched),common=len(common),
            calls=sum(r['calls'] for r in matched),attempts=sum(r['attempts'] for r in matched),
            common_calls=sum(r['calls'] for r in common),common_attempts=sum(r['attempts'] for r in common),
            s=sum(r['seconds'] for r in matched),common_s=sum(r['seconds'] for r in common))
    save(OUT/f'routers_{which}.json',summary)
    return summary

def aggregate(label,keys,phases):
    by=defaultdict(list)
    G=get(OUT/'geometry.json')['public']
    attempted=[]
    for phase in phases:
        for item in get(H/'races'/phase/'schedule.json'):
            k=item['key']
            for r in get(evidence(phase,k)):
                attempted.append({'phase':phase,'key':k,'arm':r['id'],'status':r['status'],
                    'proof_s':r.get('proof_s'),'failed_s':r.get('failed_s'),'lp':r.get('proof_lp'),
                    'nodes':r.get('children'),'cuts':r.get('proof_cuts'),'restarts':r.get('board_restarts'),
                    'route_hash':r.get('route'),'audit_hash':r.get('audit_sha'),'mode':r['mode'],'code':r['code']})
                by[k,r['id']].append(r)
    fmt_csv(label+'_measurements',attempted)
    arms=[a['id'] for a in get(H/'races'/phases[0]/'schedule.json')[0]['arms']]
    records={}
    for k in keys:
        root,m,f=paths(k)
        b=m['alias']
        public=m['kind']=='public'
        expected=3 if label=='fresh' and b.startswith('small') else 1
        for id in arms:
            vals=by[k,id]
            s=get(root/'result.json')
            rec=dict(arm=id,key=k,board=b,family=m['kind'],status=s['status'],repeats=len(vals),expected=expected)
            records[k,id]=rec
            if not vals:
                assert not good(k)
                continue
            assert len(vals)==expected,(k,id,len(vals))
            if any(r['status']!='certified' for r in vals):
                rec.update(status='open')
                continue
            eq=all(len({r[z] for r in vals})==1 for z in ['objective','route','code','proof_lp','children','proof_cuts'])
            row=sorted(vals,key=lambda r:r['proof_s'])[len(vals)//2]
            w=get(srcfolder(k,id)/'physical.json')
            pref=get(f/'prefix.json')
            physical=w['physical_s']
            hit_s=pref['prefix_s']+physical
            assert row['route']==w['route_sha']
            rec.update(status='certified',repeat_work_equal=eq,objective=row['objective'],code=row['code'],
                hit_s=hit_s,prefix_s=pref['prefix_s'],router_s=physical,reach_lp=pref['lp'],mip_nodes=pref['mip'],
                calls=w['wire_calls'] if public else s['calls'],gen_s=row['gen_s'],check_s=row['check_s'],
                proof_s=row['proof_s'],total_s=hit_s+row['proof_s'],lp=row['proof_lp'],children=row['children'],
                cuts=row['proof_cuts'],restarts=row['board_restarts'],controller_load_s=row['controller_load_s'],
                objective_gap=0,route_sha=row['route'],audit_sha=row['audit_sha'])
            if public:
                geom=G[b]['math' if id=='math' else 'full']
                assert geom['objective']==row['objective'] and geom['sha256']==row['route']
                rec.update(reference=geom['reference'],score=geom['score'],nets=geom['nets'],bends=geom['bends'])
            for x in ['eligible','decision_changed','count_changed','rank_changed','subset_changed']:
                rec[x]=row['trace'].get(x,0)
    fmt_csv(label+'_instances',list(records.values()))
    common=[k for k in keys if all(records[k,id]['status']=='certified' for id in arms)]
    for k in common:assert len({records[k,id]['objective'] for id in arms})==1
    sums={}
    for id in arms:
        rows=[records[k,id] for k in common]
        done=[records[k,id] for k in keys if records[k,id]['status']=='certified']
        v={name:sum(r[name] for r in rows) for name in ('hit_s','prefix_s','router_s','gen_s','check_s','proof_s',
            'total_s','lp','children','cuts','calls','reach_lp','mip_nodes','restarts','eligible','count_changed','rank_changed',
            'subset_changed','decision_changed','controller_load_s')}
        v.update(certified=len(done),same_work_repeats=sum(r['repeat_work_equal'] for r in done),
                 common=len(rows),attempts=len(keys))
        if label in ['official','controls']:
            wgt={'small':Decimal('.20'),'medium':Decimal('.30'),'large':Decimal('.50')}
            v['score']=str(sum(wgt[r['board'].split('_')[0]]*Decimal(r['score'])/3 for r in done))
        sums[id]=v
    fmt_csv(label+'_summary',[dict(arm=name,**v) for name,v in sums.items()])
    failures={k:{i:records[k,i]['status'] for i in arms if records[k,i]['status']!='certified'} for k in keys if k not in common}
    pairs=[]
    contrasts=[('math','fixed'),('v22','v22lim8')] if label=='controls' else [
        ('math','full'),('fixed','full'),('v22','full'),('noGemma','full'),('frozen','full'),('noQwen','full'),
        ('noHEM','full'),('noHEM','pool'),('pool','full'),('pool','prior'),('prior','high'),('prior','full'),('high','full'),('low','full'),
        ('neutral','full'),('hand','full'),('hand','neutral')]
    for baseline,new in contrasts:
        if not common:continue
        a,b=([records[k,i] for k in common] for i in (baseline,new))
        ta=np.array([r['proof_s'] for r in a]);tb=np.array([r['proof_s'] for r in b])
        index=np.random.default_rng(23225).integers(len(ta),size=(5000,len(ta)))
        draws=100*(1-tb[index].sum(1)/ta[index].sum(1))
        delta=tb-ta
        pairs.append(dict(reference=baseline,model=new,n=len(a),wins=int((delta<0).sum()),median_diff_s=float(np.median(delta)),
            proof_saved_s=float(-delta.sum()),proof_saved_pct=float(100*(1-tb.sum()/ta.sum())),
            bootstrap_low=float(np.quantile(draws,.025)),bootstrap_high=float(np.quantile(draws,.975)),
            child_saved=sum(x['children']-y['children'] for x,y in zip(a,b)),
            lp_saved=sum(x['lp']-y['lp'] for x,y in zip(a,b)),
            identical_work=sum(all(x[z]==y[z] for z in ['lp','children','cuts','restarts']) for x,y in zip(a,b)),
            worst_key=common[delta.argmax()],worst_s=float(delta.max()),best_key=common[delta.argmin()],best_s=float(delta.min())))
    if pairs:fmt_csv(label+'_deltas',pairs)
    data=dict(summary=sums,common=common,failures=failures,pairs=pairs)
    save(OUT/(label+'.json'),data)
    print(label,{k:(v['certified'],round(v['proof_s'],2),v['lp'],v['children']) for k,v in sums.items()})
    return data
if __name__=='__main__':
    for phase in sys.argv[1:]:
        if phase.startswith('routing'):print(ctrl_summary(phase.split('_')[-1]))
        elif phase in ['controls','official']:aggregate(phase,suite('public'),[phase])
        elif phase=='fresh':aggregate(phase,suite('test'),['fresha','freshb','freshc'])
        elif phase in ['transfer','scale']:aggregate(phase,suite(phase),[phase])
        else:raise ValueError(phase)
