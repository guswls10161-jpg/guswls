from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
"""Post-hoc diagnostic on the historical fixed rule. Never alters deployment or primary scores."""
from evaluate23 import frozen
from contest23 import *
from metrics23 import fmt_csv,OUT
from verify23 import review
import statistics
NAMES=['classicA','classicB','classicC','hierA','hierB','hierC','wide','eight','amount','order']
MODES=['off']*3+['full']*3+['pool','prior','high','low']
PHASE='repeat21'
def lock_study():
    frozen()
    pin(H/'models/repeat21.json',dict(phase=PHASE,labels=NAMES,modes=MODES,
        purpose='After observing a small timing difference between V21 and V21 with HEM, repeat three copies each. Diagnostic only, no new model selection.',
        lock=sha(H/'models/locked23.json'),observed=sha(OUT/'official.json'),source=sha(Path(__file__))))
    jobs=[]
    for k in suite('public'):
        base=references(k)[1]
        jobs.append(dict(key=k,arms=[dict(base,id=lab,mode=mode) for lab,mode in zip(NAMES,MODES)]))
    return jobs
def check():
    jobs=lock_study()
    assert get(H/f'races/{PHASE}/schedule.json')==jobs
    stats={m:[] for m in ('off','full','pool','prior','high','low')}
    for g in jobs:
        k=g['key']
        first={r['id']:r for r in get(evidence('official',k))}
        bymode={m:[] for m in stats}
        for row,cmd in zip(get(evidence(PHASE,k)),g['arms'],strict=True):
            assert row['key']==k and row['mode']==cmd['mode'] and row['id']==cmd['id'] and row['policy']==cmd['policy']
            if row['status']=='certified':assert row['route']==first['full']['route'] and row['objective']==first['full']['objective']
            bymode[row['mode']].append(row)
        for m,rows in bymode.items():
            if m in ('off','full'):
                baseline=first['fixed' if m=='off' else 'noQwen']
                assert len(rows)==3 and all(r['status']=='certified' for r in rows)
                assert all(len({r[x] for r in [baseline,*rows]})==1 for x in ['proof_lp','children','proof_cuts','route','objective'])
            summary=dict(key=k,mode=m,repetitions=len(rows),certified=sum(r['status']=='certified' for r in rows))
            if summary['certified']==len(rows):
                vals=[r['proof_s'] for r in rows]
                summary.update(median_s=statistics.median(vals),min_s=min(vals),max_s=max(vals),lp=rows[0]['proof_lp'],children=rows[0]['children'],
                    cuts=rows[0]['proof_cuts'],**{'seconds_'+chr(65+i):v for i,v in enumerate(vals)})
            stats[m].append(summary)
    review([PHASE])
    fmt_csv('repeat21_instances',sum(stats.values(),[]))
    agg={}
    for m,rows in stats.items():
        ok=[r for r in rows if 'median_s' in r]
        agg[m]=dict(certified=len(ok))
        if len(ok)==len(rows):
            names=['median_s','lp','children','cuts']+(['seconds_A','seconds_B','seconds_C'] if m in ('off','full') else [])
            agg[m].update({n:sum(r[n] for r in rows) for n in names})
    fmt_csv('repeat21_totals',[dict(mode=m,**entry) for m,entry in agg.items()])
    a,b=stats['off'],stats['full']
    base=np.array([r['median_s'] for r in a]);t=np.array([r['median_s'] for r in b])
    idx=np.random.default_rng(230345).integers(9,size=(5000,9))
    draw=100*(1-t[idx].sum(1)/base[idx].sum(1))
    report=dict(summary=agg,median_saved_pct=100*(1-t.sum()/base.sum()),wins=int((t<base).sum()),
         paired_interval=np.quantile(draw,[.025,.975]).tolist(),overlap=sum(max(u['min_s'],v['min_s'])<=min(u['max_s'],v['max_s']) for u,v in zip(a,b)),
         note='Three concurrent measurements per method on the public set. Diagnostic selected after primary study. Subject to host load and shared resources.')
    pin(OUT/'repeat21.json',report)
    print(report)
if __name__=='__main__':
    if '--check' not in sys.argv:comp(PHASE,lock_study())
    check()
