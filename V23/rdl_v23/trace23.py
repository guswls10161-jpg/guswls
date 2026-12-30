from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hashlib,json,csv
from collections import Counter
H=Path(__file__).resolve().parent
OUT=H/'results'
def get(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def one(phase,k):
    result=get(H/'races'/phase/(k+'.json'))
    results={a['id']:a for a in result}
    b=get(H/'corpus'/k/'meta.json')['alias']
    def trace(m):
        d=H/'corpus'/k/phase/m/b
        assert get(d/'result.json')==results[m]
        log=get(d/'cuts20.json')
        es=log['events']
        assert len(es)==log['cut_rounds']
        assert sum(len(e['selected']) for e in es)==log['cuts']
        return es
    def steps(events):
        return [(e['k'],e['stage'],e['batch_sha256']) for e in events]
    events=trace('full')
    base=steps(events)
    chosen=Counter(len(e['selected']) for e in events)
    row=dict(phase=phase,key=k,problem=b,status=results['full']['status'],rounds=len(events),
        selected_cuts=sum(k*v for k,v in chosen.items()),orders_sha256=digest(base))
    for i in range(1,11):row['select_'+str(i)]=chosen[i]
    for other in ('noGemma','frozen','noQwen','neutral','hand','noHEM','pool','prior','high','low'):
        ev=trace(other)
        trial=steps(ev)
        first=next((i for i,(x,y) in enumerate(zip(base,trial)) if x!=y),min(len(base),len(trial)))
        row[other+'_rounds']=len(ev)
        row[other+'_same_batches']=base==trial
        row[other+'_common_prefix']=first
        row[other+'_same_work']=all(results['full'][x]==results[other][x] for x in
          ['children','proof_lp','proof_cuts','board_restarts','objective']) if results['full']['status']==results[other]['status']=='certified' else None
        if other=='noGemma':
            row['different_raw_in_shared_prefix']=sum(x['raw']!=y['raw'] for x,y in zip(events[:first],ev[:first]))
    return row
def main():
    rows=[]
    for phase in ['official','fresha','transfer','scale']:
        for item in get(H/'races'/phase/'schedule.json'):
            rows.append(one(phase,item['key']))
    with (OUT/'cut_comparison.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for phase in ('official','fresha','transfer','scale'):
        rs=[r for r in rows if r['phase']==phase and r['rounds']]
        print(phase,'active',len(rs),'same as noGemma',sum(r['noGemma_same_batches'] for r in rs),
              'same as frozen',sum(r['frozen_same_batches'] for r in rs))
if __name__=='__main__':main()
