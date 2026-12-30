"""Produce one portable HTML page. All coordinates come from audited route JSON files."""
from pathlib import Path
import sys,csv,json,hashlib
H=Path(__file__).resolve().parent
R=H/'results'
def read(f):return json.loads(f.read_bytes())
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def traced():
    d={}
    byboard=read(R/'geometry.json')['public']
    for b,summary in byboard.items():
        path=H/f'corpus/p{b}/official/full/{b}/route.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['full']['sha256']
        netlist=read(path)
        assert len(netlist)==summary['full']['nets']
        drawing=[]
        for n in netlist:
            paths=[n[f'm{i}'] for i in range(1,5)]
            assert all(u[-1]==v[0] for u,v in zip(paths,paths[1:]))
            drawing.append([n['netname'],*paths])
        d[b]=drawing
    return d
def render():
    panels={}
    for key in ['official','fresh','transfer','scale']:
        a=read(R/f'{key}.json')
        a['raw']=rows(R/f'{key}_instances.csv')
        panels[key]=a
    assert len(panels['official']['raw'])==9*14
    data=dict(panels=panels,public=rows(R/'public_v23.csv'),routes=traced(),
        evidence=read(R/'verified.json'),factors=rows(R/'contributions.csv'),
        repeat=read(R/'repeat21.json'),routers=read(R/'routers_public.json'),hem=read(H/'hem/report23.json')['official']['total'],
        holdout={k:v for k,v in read(H/'qwen/holdout_summary.json').items() if k in
            ['total','physical','pairs','pair_boards','common_certified_stable','algebraically_different']})
    assert data['evidence']['public']==9
    template=(H/'dashboard23.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    payload=payload.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    assert template.count('__MEASURED_DATA__')==1
    dest=H/'report.html'
    dest.write_text(template.replace('__MEASURED_DATA__',payload),encoding='utf8')
    print(dest.name,dest.stat().st_size,'bytes',sum(len(x) for x in data['routes'].values()),'routes')
if __name__=='__main__':render()
