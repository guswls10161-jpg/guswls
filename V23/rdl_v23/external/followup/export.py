"""Recompute normalized via and segment distributions, preserving pre-review exclusions."""
from __future__ import annotations
from pathlib import Path
import re, sys, hashlib, json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inventory import H,E,TREES,TRACES,slug,load,save,digest,sha,ORIG
from parser23 import geometry

# Post-retrieval inspection. Keep at most one independent primary board per repository.
# These hashes are frozen AFTER looking at provenance and file type, BEFORE any solver scores.
REVIEW={
    'd08f1d58c4c6efe8790b07c016e98249f40c4fa48b3303bd97931e04d9edc611': ('esp32_fan','Main fan controller, README expressly includes board under MIT.'),
    '18407352cb5c31bc5c93804af764220f158017b8d2e7f2da5585a5155d188ca1': ('ice40_fpga','Evaluation board Rev B. Root Apache-2.0. Exclude older revision and autosave.'),
    '21d266cc0b906c60f62881e75d351daf954a71329d9ead7aadbdbb054a3bfbc8': ('tsurara_main','Main board of BSD-3-Clause hardware project. Peripheral boards kept outside the sample.'),
    '25e5e798b7fe294abdbf8c001dad46022db73b209606574c51fbfeb0086378a5': ('backplane','MIT test backplane from project. Synthetic test geometry.'),
    '393caa7f3119f6306425fb6c54b4752e10d5d200546b7dd70d2b0e3567305e37': ('lora_breakout','Standalone radio breakout, MIT.'),
    'f3a70a00a0be4e6c62149c47badb4c7820cd2cbad37609ac23dcc309da95c1df': ('urchin_main','Standalone keyboard main board. Plate and mechanical templates excluded.')
}
def checked(row):
    p=H/row['path_local']
    assert p.resolve().is_relative_to(H/'inputs')
    content=p.read_bytes()
    assert len(content)==row['size'] and sha(content)==row['sha256']
    assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==row['sha']
    return content
def package():
    assert digest(E/'decision.json')==ORIG
    keep=[]
    audit=[]
    source_pool=load(H/'protocol.json')
    for round_,fn in [('corrective','shortlist.json'),('hardware','targeted.json')]:
        for arm,rows in load(H/fn).items():
            for repo in rows:
                name=repo['name']
                assert name.lower() not in source_pool['excluded_repos']
                trace='logs/'+repo['source']+'.json'
                raw=load(H/trace)
                assert raw['arm']==arm and raw['query']==repo['query'] and any(x['name']==name for x in raw['repos'])
                idx=slug(name)
                tree=load(TREES/(idx+'.json'))
                retrieval=TREES/(idx+'_retrieval_v2.json')
                base=dict(arm=arm,stage=round_,repo=name,search=trace,query=repo['query'],license=repo['license'],tree='trees/'+idx+'.json')
                if not retrieval.exists():
                    reason='network error' if 'error' in tree else ('no recognized license text' if not tree['licenses'] else 'no supported data file in byte budget')
                    audit.append(dict(**base,reason=reason));continue
                rec=load(retrieval)
                if not rec['licenses'] or not rec['datasets']:
                    audit.append(dict(**base,reason='incomplete file package'));continue
                assert rec['repository']==name and rec['revision']==tree['tree']
                license_row=rec['licenses'][0]
                license_text=checked(license_row).decode('utf8',errors='replace')
                for row in rec['notes']:checked(row)
                for row in rec['datasets']:
                    assert any(x['sha']==row['sha'] and x['path']==row['path'] for x in tree['datasets'])
                    record=dict(**base,path=row['path'],source=row['source'],sha256=row['sha256'])
                    raw_file=checked(row)
                    try:shape=geometry(row['path'],raw_file)
                    except (ValueError,UnicodeError) as ex:
                        audit.append(dict(**record,reason=str(ex)));continue
                    record.update(method=shape['method'],n_unique=shape['n_unique'])
                    if row['sha256'] not in REVIEW:
                        why='unapproved fixture, example or ambiguous hardware terms'
                        if any(x['sha256'] in REVIEW for x in rec['datasets']):why='related revision or auxiliary board of retained project'
                        audit.append(dict(**record,reason=why));continue
                    key,review=REVIEW[row['sha256']]
                    expected={'MIT':'permission is hereby granted','Apache-2.0':'apache license','BSD-3-Clause':'redistribution and use'}
                    assert expected[repo['license']] in license_text.lower()
                    keep.append(dict(**base,**shape,id=key,split='transfer_only',source=row['source'],sha256=row['sha256'],
                        blob=row['sha'],raw=row['path_local'],revision=rec['revision'],license_url=license_row['source'],
                        license_sha256=license_row['sha256'],license_text=license_row['path_local'],review=review))
                    audit.append(dict(**record,reason='accepted',id=key))
    assert len(keep)==len(REVIEW)==len({r['repo'] for r in keep})==len({r['points_sha256'] for r in keep})
    assert set(REVIEW)=={r['sha256'] for r in keep}
    kept=sorted(keep,key=lambda r:(r['arm']!='gemma',r['id']))
    return dict(profiles=kept,scope='Post-seal external transfer only. No holdout label or solver score used in selection.'),audit
if __name__=='__main__':
    data,audit=package()
    for f,content in [('screen.json',audit),('profiles.json',data)]:
        dest=H/f
        if not dest.exists():save(dest,content)
        assert load(dest)==content
    for x in data['profiles']:print(x['arm'],x['id'],x['query'],x['method'],len(x['points']))
    print('sha256',digest(H/'profiles.json'))
