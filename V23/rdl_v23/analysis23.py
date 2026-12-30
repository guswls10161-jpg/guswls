from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from metrics23 import OUT,fmt_csv,get,H,sha,save
from decimal import Decimal
from collections import Counter
import csv,math
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def summarize_training():
    rows=[]
    for path,mode in [('qwen','retrieval'),('qwen/nogemma','blind')]:
        for n in range(3):
            root=H/path
            a=get(root/f'audit{n}.json')
            sel=get(H/'models/locked23.json')['stages'][mode+str(n)]['selected']
            row=dict(arm=mode,stage=n,code=sel['code'],**sel['policy'],adapter=a['adapter'],
                     seconds=a['total_s'],gpu_reserved_GiB=a['peak_gib'])
            row.update({k:item['changed'] for k,item in a['changes'].items()})
            if n>0:
                t=a['training']; w=get(root/f'weight_check{n}.json')['cumulative' if n==2 else 'incremental']
                assert t['step']==20+n*5 and w['after']==a['adapter']
                row.update(steps=t['step'],new_pairs=t['latest'],cum_pairs=t['new'],cum_boards=t['new_boards'],
                    trained_parameters=w['trainable'],changed=w['changed'],DPO_before=t['before']['new']['loss'],
                    DPO_after=t['after']['new']['loss'],pref_before=t['before']['new']['raw_preferred'],
                    pref_after=t['after']['new']['raw_preferred'])
            rows.append(row)
    fmt_csv('qwen_stages',rows)
    return rows
def historical(tag):
    new={(r['board'],r['arm']):r for r in read(OUT/(tag+'_instances.csv'))}
    checks=[]
    for ver,folder,arms in [(21,'rdl_v21/main',('fixed','math')),(22,'rdl_v22/public/inputs',('fixed','math','v22'))]:
        fn=H.parent/folder/'results/instances.csv'
        for item in read(fn):
            if item['arm'] not in arms:continue
            comp=new[item['board'],item['arm']]
            assert item['route_sha']==comp['route_sha']
            for col in ['score','reference','objective','calls','proof_lp','children','proof_cuts','mip_nodes','reach_lp']:
                actual=comp[{'proof_lp':'lp','proof_cuts':'cuts'}.get(col,col)]
                assert Decimal(actual)==Decimal(item[col]),(col,actual,item[col],tag)
            checks.append(dict(file=fn.relative_to(H.parent).as_posix(),origin=ver,arm=item['arm'],board=item['board'],
                archived_s=item['proof_s'],measured_s=comp['proof_s'],match=True))
    assert len(checks)==45
    fmt_csv('historical_'+tag,checks)
    return len(checks)
def comparisons(label):
    # Pair-specific support as a sensitivity analysis to the all-arm intersection.
    data=read(OUT/(label+'_instances.csv'))
    arms=list(dict.fromkeys(r['arm'] for r in data))
    keys=list(dict.fromkeys(r['key'] for r in data))
    rec={(r['arm'],r['key']):r for r in data}
    out=[]
    for baseline in arms:
        if baseline=='full':continue
        got=lambda arm:{k for k in keys if rec[arm,k]['status']=='certified'}
        a,b=got(baseline),got('full')
        both=[k for k in keys if k in a&b]
        row=dict(panel=label,reference=baseline,attempted=len(keys),certified_baseline=len(a),certified_v23=len(b),
            common=len(both),only_baseline=' '.join(sorted(a-b)),only_v23=' '.join(sorted(b-a)))
        if both:
            for k in both:
                x=rec[baseline,k]; y=rec['full',k]
                assert x['objective']==y['objective']
                if baseline!='math' or label!='official':assert x['route_sha']==y['route_sha']
            d=[float(rec[baseline,k]['proof_s'])-float(rec['full',k]['proof_s']) for k in both]
            base=[float(rec[baseline,k]['proof_s']) for k in both]
            loo=[100*(sum(d)-diff)/(sum(base)-t) for t,diff in zip(base,d) if sum(base)>t]
            row.update(wins=sum(x>0 for x in d),saved_s=sum(d),saved_pct=100*sum(d)/sum(base),
                saved_lp=sum(int(rec[baseline,k]['lp'])-int(rec['full',k]['lp']) for k in both),
                saved_nodes=sum(int(rec[baseline,k]['children'])-int(rec['full',k]['children']) for k in both),
                same_work=sum(all(rec[baseline,k][c]==rec['full',k][c] for c in ['lp','children','cuts','restarts']) for k in both),
                leave_one_min_pct=min(loo,default=None),leave_one_max_pct=max(loo,default=None),
                worst=both[d.index(min(d))],worst_saved=min(d),best=both[d.index(max(d))],best_saved=max(d))
        out.append(row)
    return out
def submitted():
    g=get(OUT/'geometry.json')
    rows=[]
    for r in read(OUT/'official_instances.csv'):
        if r['arm']!='full':continue
        b=r['board']
        c=get(H/'review'/'official'/r['key']/'full.json')
        geo=g['public'][b]['full']
        assert c['full'] and c['integer_lower']>=c['required'] and c['files']['route.json']==r['route_sha']==geo['sha256']
        assert r['objective_gap']=='0' and Decimal(r['objective'])==Decimal(geo['objective'])
        rows.append(dict(instance=b,nets=r['nets'],reference=r['reference'],length=geo['length'],bends=r['bends'],
            objective=r['objective'],improvement_pct=str(2*Decimal(r['score'])-100),score=r['score'],
            hit_seconds=r['hit_s'],proof_seconds=r['proof_s'],combined_seconds=r['total_s'],proof_lp=r['lp'],
            children=r['children'],cuts=r['cuts'],raw_lower=c['integer_lower'],required=c['required'],gap=0,
            route_sha256=r['route_sha']))
    assert len(rows)==9
    fmt_csv('public_v23',rows)
    return rows
def synth():
    d=get(OUT/'synthetic_validation.json')
    rows=[]
    for phase in ['fresh','scale','transfer']:
        for rec in read(OUT/(phase+'_instances.csv')):
            if rec['arm']!='full':continue
            k=rec['key']; inputs=d['boards'][k]
            if rec['status']=='certified':assert inputs['route']==rec['route_sha']
            f=get(H/'corpus'/k/'result.json')
            source=(inputs.get('origin') or {}).get('id','')
            if phase=='transfer':subset='gemma' if k.startswith('x0') else 'fixed'
            elif phase=='fresh':subset=rec['board'].split('_')[0]
            else:subset='medium'
            rows.append(dict(panel=phase,subset=subset,instance=k,template=rec['board'],family=inputs['kind'],
                origin=source,route=inputs['status'],proof=rec['status'],attempts=rec['repeats'],
                physical_wall_s=f['elapsed'],proof_s=rec.get('proof_s',''),proof_lp=rec.get('lp',''),
                children=rec.get('children',''),objective=inputs.get('objective','')))
    fmt_csv('synthetic_v23',rows)
    assert len(rows)==58
    return {label:dict(Counter(r['proof'] for r in rows if (r['panel'],r['subset'])==(a,b))) for a,b in sorted(
        {(r['panel'],r['subset']) for r in rows}) for label in [a+'_'+b]}
def checks():
    verify={k:get(OUT/f'verified_{k}.json') for k in ['controls','official','fresha','freshb','freshc','transfer','scale']}
    for phase,totals in verify.items():
        assert totals['total']==totals['checked']+totals['open']
        assert totals['total']% (4 if phase=='controls' else 14)==0
    assert verify['official']['total']==126
    reports={k:get(OUT/f'{k}.json') for k in ['official','fresh','transfer','scale']}
    assert all(len(v['summary'])==14 for v in reports.values())
    assert get(OUT/'package.json')['sha']==sha(OUT/'V23_routes.zip')
    assert get(H/'external/audit.json')['report']['status']=='PASS'
    assert get(H/'external/followup/audit.json')['report']['status']=='PASS'
    assert get(H/'hem/report23.json')['official']['complete']
    a=historical('official'); b=historical('controls')
    stages=summarize_training()
    public=submitted()
    rows=sum([comparisons(k) for k in reports],[])
    fmt_csv('contributions',rows)
    synth_summary=synth()
    times=max(get(OUT/'start_spread_official.json').values())
    summary=dict(official_history_matches=a,pilot_history_matches=b,verification=verify,public=len(public),
        public_score=get(OUT/'geometry.json')['score'],geometry_tests=get(OUT/'geometry.json')['tests']['total'],
        training=stages,synthetic=synth_summary,official_max_start_spread_s=times,lock=sha(H/'models/locked23.json'),
        routes=sha(OUT/'V23_routes.zip'))
    save(OUT/'verified.json',summary)
    print('verified',len(public),'public instances |',sum(x['checked'] for x in verify.values()),'certificates',synth_summary)
if __name__=='__main__':checks()
