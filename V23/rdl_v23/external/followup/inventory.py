"""Screen both arms under a common deterministic repository and byte budget."""
from __future__ import annotations
import sys, re, hashlib, urllib.request as http, urllib.parse as parse, concurrent.futures as cf
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plan import H, E, ORIG, load, save, ALLOWED, TRACES, DAY, digest, pull, sha
from catalog23 import Direct

TREES=H/'trees'
RAW=H/'inputs'
for out in (TREES,RAW):out.mkdir(exist_ok=True)
INPUT=('.def','.nets','.kicad_pcb','.defok')
def choose(arm,lock):
    order=[]
    for j in (1,2,3,4):
        r=load(TRACES/f'{arm[0]}{j}.json')
        batch=[]
        for rank,v in enumerate(r['repos']):
            name=v['name'].lower()
            if v['fork'] or name in lock['excluded_repos'] or v['license'] not in lock['licenses']:continue
            if 'atplace' in name or 'openroad' in name:continue
            if not 5<=v['kb']<=600000:continue
            desc=(name+' '+v['description']).lower()
            if re.search(r'surveying|survey company|template generator|pcbnew plugin|plugin for ki[cC]ad|symbol librar|viewer for|firmware only',desc,re.I):continue
            score=0
            if re.search(r'\b(pcb|kicad|hardware|sensor|breakout|board|keyboard|controller|development|vlsi|semiconductor|chiplet|die|microcontroller|bump|placement|netlist|interposer|eda|routing)\b',desc):score+=4
            if re.search(r'pcb design|board design|kicad project|hardware design|custom pcb|open.source hardware|keyboard|development board|evaluation board|custom board|pcb for|\.kicad_pcb|benchmark|\.def\b',desc):score+=4
            if re.search(r'plugin|library|utilities|plugins|generator|parser|convert|extension|python|script|exporter|3d models|drc tool|\btools?\b|viewer|symbol|footprint|cheatsheet|firmware',desc):score-=6
            if 50<=v['kb']<=125000:score+=1
            batch.append(dict(**v,rank=rank+1,score=score,source=r['id'],query=r['query']))
        order.append(sorted(batch,key=lambda rec:(-rec['score'],rec['rank'])))
    # Interleave across the four search slots; do not let a top query crowd out the others.
    selected={}
    for k in range(lock['max_results_per_query']):
        for batch in order:
            if k<len(batch):
                row=batch[k]
                selected.setdefault(row['name'].lower(),row)
    return list(selected.values())[:lock['tree_budget_per_arm']]
def slug(name):return hashlib.sha256(name.lower().encode()).hexdigest()[:20]
def fetch_tree(name,lock):
    path=TREES/(slug(name)+'.json')
    if path.exists():return load(path)
    out=dict(repository=name,datasets=[],licenses=[],notes=[],time=DAY())
    try:
        data=pull(f'https://api.github.com/repos/{name}/git/trees/HEAD?recursive=1',out,10000000)
        out.update(tree=data['sha'],truncated=data['truncated'],files_total=len(data['tree']))
        for item in data['tree']:
            if item.get('type')!='blob' or item.get('mode') not in ('100644','100755'):continue
            f=item['path'].lower()
            if '..' in f.split('/') or chr(92) in f or f.startswith('/'):continue
            kind=None
            if re.fullmatch(r'(?:license|licence|copying)(?:\.(?:md|rst|txt))?',f) and item['size']<=100000:kind='licenses'
            elif re.fullmatch(r'readme(\.(?:md|rst|txt))?',f) and item['size']<=500000:kind='notes'
            elif (f.endswith(INPUT) and 600<=item['size']<=lock['max_file_bytes'] and
                not re.search(r'(?:^|/)(?:backup|vendor|third.?.party|thirdparty|node_modules|3rdparty|backups|external)/',f)
                and not f.endswith('-bak.kicad_pcb')):kind='datasets'
            if kind:out[kind].append({key:item[key] for key in ('path','sha','size')})
        out['datasets'].sort(key=lambda v:(-v['size'],v['path']))
        out['licenses'].sort(key=lambda v:(len(v['path']),v['path']))
    except Exception as ex:out.update(error=repr(ex))
    save(path,out)
    print(name,len(out['datasets']),len(out['licenses']),out.get('error',''),flush=True)
    return out
def pin(name,tree):
    # The /git/trees/HEAD response in this run reports the requested HEAD object ID.
    # Verify that exact immutable revision by hashing each retrieved Git blob.
    # Preserve the failed first-pass /commits comparison records for diagnosis.
    path=TREES/(slug(name)+'_commit_v2.json')
    if path.exists():return load(path)
    out=dict(repository=name,time=DAY())
    try:
        rev=tree['tree']
        assert re.fullmatch('[a-f0-9]{40}',rev)
        out['revision']=rev
    except Exception as ex:out.update(error=repr(ex))
    save(path,out)
    return out
def original(name,rev,entry,kind):
    # Save opaque data only. User-supplied filenames never control local paths.
    endpoint=f'https://raw.githubusercontent.com/{name}/{rev}/'+parse.quote(entry['path'])
    source=f'https://github.com/{name}/blob/{rev}/'+parse.quote(entry['path'])
    ending='txt' if kind in ('licenses','notes') else 'data'
    rel='inputs/'+entry['sha']+'.'+ending
    fp=RAW.parent/rel
    if fp.exists():b=fp.read_bytes()
    else:
        with http.build_opener(Direct()).open(http.Request(endpoint,headers={'User-Agent':'RDL-public-data-fit/23'}),timeout=24) as r:
            b=r.read(entry['size']+1)
    blob=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
    if len(b)!=entry['size'] or blob!=entry['sha']:raise ValueError('Git blob mismatch')
    if not fp.exists():
        with fp.open('xb') as f:f.write(b)
    return dict(**entry,sha256=sha(b),source=source,endpoint=endpoint,path_local=rel)
def acquire(args):
    name,lock=args
    dst=TREES/(slug(name)+'_retrieval_v2.json')
    if dst.exists():return load(dst)
    tree=load(TREES/(slug(name)+'.json'))
    rec=dict(repository=name,datasets=[],licenses=[],notes=[],errors=[],time=DAY())
    commit=pin(name,tree)
    if 'revision' in commit:
        rec.update(revision=commit['revision'])
        for key,maxn in [('licenses',1),('notes',1),('datasets',lock['max_input_files_per_tree'])]:
            if key=='datasets' and not rec['licenses']:break
            for f in tree[key][:maxn]:
                try:rec[key].append(original(name,commit['revision'],f,key))
                except Exception as e:rec['errors'].append({'path':f['path'],'error':repr(e)})
    else:rec['errors'].append({'error':commit.get('error')})
    save(dst,rec)
    print(name,len(rec['datasets']),rec['errors'],flush=True)
    return rec
def main():
    assert digest(E/'decision.json')==ORIG
    lock=load(H/'protocol.json')
    out=H/'shortlist.json'
    selection={arm:choose(arm,lock) for arm in ('fixed','gemma')}
    if not out.exists():save(out,selection)
    assert selection==load(out)
    repos=list(dict.fromkeys(x['name'] for rows in selection.values() for x in rows))
    with cf.ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(lambda name:fetch_tree(name,lock),repos))
        use=[(row['repository'],lock) for row in rows if row['licenses'] and row['datasets']]
        print('trees',len(repos),'sources',len(use),flush=True)
        list(pool.map(acquire,use))
    assert digest(E/'decision.json')==ORIG
if __name__=='__main__':main()
