"""CPU diagnostics of Qwen generation, ranking and training. No test or route input."""
import argparse
import graphlib
import math
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol23 import load,save,sha,require,policy,MASTER as Q
from audit23 import numerical_replay


def evaluate_training(fit):
    """Raw preference, DPO margin and contradictory labels on identical policy pairs."""
    rows=[x for x in fit['pairs'] if x['stage']]
    pairs=Counter((r['chosen'],r['rejected']) for r in rows)
    keys=sorted({tuple(sorted(x)) for x in pairs})
    reciprocal=[dict(a=k[0],b=k[1],ab=pairs[k],ba=pairs[k[::-1]],
                    boards_for_a=[r['board'] for r in rows if (r['chosen'],r['rejected'])==k],
                    boards_for_b=[r['board'] for r in rows if (r['rejected'],r['chosen'])==k])
                for k in keys if k[::-1] in pairs and k in pairs]
    unavoidable=sum(min(x['ab'],x['ba']) for x in reciprocal)
    # A strict global order must lose all minority labels on each unordered pair
    # or do worse. When majority directions are acyclic, a topological sort
    # supplies an explicit matching witness. This concerns raw accuracy only.
    graph=graphlib.TopologicalSorter()
    for a,b in sorted(pairs):
        graph.add(a);graph.add(b)
        if pairs[a,b]>pairs[b,a]:graph.add(b,a)
    try:
        order=list(graph.static_order())
    except graphlib.CycleError:
        order=None
    if order is not None:
        errors=sum(order.index(r['chosen'])>order.index(r['rejected']) for r in rows)
        require(errors==unavoidable,'strict ranking witness')
    summaries={}
    for task,left,right in [('all',0,2),('old',1,1),('latest',2,2)]:
        group=[r for r in rows if left<=r['stage']<=right]
        if not group:continue
        board_sizes=Counter(r['board'] for r in group)
        out={}
        for label in ('initial_logps','pre_logps','post_logps'):
            scores=fit[label]
            hits=Counter()
            margins=[]
            relative=[]
            for row in group:
                a,b=row['chosen'],row['rejected']
                margin=scores[a]-scores[b]
                margins.append(margin)
                relative.append(margin-(fit['initial_logps'][a]-fit['initial_logps'][b]))
                hits[row['board']]+=float(margin>0)+.5*float(margin==0)
            out[label]=dict(correct=sum(x>0 for x in margins),ties=sum(x==0 for x in margins),
                board_accuracy=math.fsum(hits[k]/n for k,n in board_sizes.items())/len(board_sizes),
                mean_log_odds=math.fsum(margins)/len(margins),
                relative_positive=sum(x>0 for x in relative),
                mean_relative_log_odds=math.fsum(relative)/len(relative))
        summaries[task]=dict(pairs=len(group),boards=len(board_sizes),scores=out)
    require(summaries['all']['scores']['post_logps']['correct']==fit['post']['new']['raw_preferred'],
            'training count disagreement')
    return dict(training_only=summaries,unique_unordered_pairs=len(keys),
                contradictory_pairs=reciprocal,unavoidable_errors_at_least=unavoidable,
                best_strict_correct=len(rows)-unavoidable if order is not None else None,
                in_sample_strict_order_witness=order)


def first_two(rank,pool):
    ordered=[r for r in rank if r['code'] in pool]
    require(len(ordered)==len(pool) and len(pool)>=2,'score coverage')
    a,b=ordered[:2]
    require(0>=a['logp']>=b['logp'] and a['policy']==policy(a['code']),'rank order')
    return dict(code=a['code'],limit=policy(a['code'])['limit'],logp=a['logp'],
                second=b['code'],margin=a['logp']-b['logp'])


def attach_evidence(path,record,sources):
    index={}
    for stage in [1,2]:
        feedback=path/f'feedback{stage}.json'
        lineage=path/f'lineage{stage}.json'
        trace=load(lineage)
        for f in (feedback,lineage):
            sources[f.relative_to(Q).as_posix()]=sha(f)
        require(trace['input_files'][feedback.relative_to(Q.parent).as_posix()]==sha(feedback),
                'timing record changed')
        rows=load(feedback)
        for i,(row,t) in enumerate(zip(rows,trace['comparisons'],strict=True)):
            require(row['board']==t['board'] and row['ratio']==t['ratio'],'mismatched board')
            index[row['board']]=index.get(row['board'],[])+[dict(stage=stage,
                feedback_row_zero_based=i,chosen='gen:'+row['chosen'],rejected='gen:'+row['rejected'],
                lp=row['lp'],children=row['nodes'],ratio=row['ratio'],proof_s=row['times'])]
    for item in record['contradictory_pairs']:
        a,b=item['a'],item['b']
        evidence=[]
        for k in item['boards_for_a']+item['boards_for_b']:
            edge=(a,b) if k in item['boards_for_a'] else (b,a)
            rows=[r for r in index[k] if (r['chosen'],r['rejected'])==edge]
            require(len(rows)==1,'exact counterexample')
            evidence.append(dict(board=k,**rows[0]))
        item['evidence']=evidence


def collect():
    folders={'retrieval':Q,'blind':Q/'nogemma'}
    codes=set(load(Q/'options.json'))
    pools={};grid={};fit={};sources={}
    for name,path in folders.items():
        ranking=load(path/'rank.json')
        train=path/'adapters/stage2/fit.json'
        for p in [train,path/'rank.json',*(path/f'gen{i}.json' for i in range(3))]:
            sources[p.relative_to(Q).as_posix()]=sha(p)
        fit[name]=evaluate_training(load(train))
        attach_evidence(path,fit[name],sources)
        for i in range(3):
            key=name+str(i)
            pools[key]={r['code'] for r in load(path/f'gen{i}.json')}
            require(len(pools[key])==8,'proposal count')
            grid[key]=ranking[f'gen{i}']
            if name=='retrieval':grid[f'plain{i}']=ranking[f'plain{i}']
    require(set.union(*pools.values())==codes,'panel changed')
    require(grid['blind0']==grid['plain0'],'mismatched initial model')
    pools['union']=codes
    matrix={p:{m:first_two(v,s) for m,v in grid.items()} for p,s in pools.items()}
    effects={}
    for name in folders:
        a,b=name+'0',name+'2'
        aa=matrix[a][a]['code'];ab=matrix[a][b]['code']
        ba=matrix[b][a]['code'];bb=matrix[b][b]['code']
        effects[name]=dict(initial=aa,final=bb,update_scores_only=ab,update_pool_only=ba,
            pool_intersection=len(pools[a]&pools[b]),initial_survived=aa in pools[b],
            final_previously_available=bb in pools[a],deployed_changed=aa!=bb,
            rank_changed_on_initial_pool=aa!=ab,rank_changed_on_final_pool=ba!=bb)
    return dict(source_sha=sources,options_sha=sha(Q/'options.json'),options=len(codes),
        training=fit,top_by_candidate_pool_then_scorer=matrix,effects=effects,
        note='Training-only diagnostics. Each column re-scores a fixed set. The diagonal '
             'is the actual deployment rule. Changes in ranking do not imply faster proofs.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--commit',action='store_true')
    args=p.parse_args()
    report=collect()
    dest=Q/'attribution.json'
    if args.commit:save(dest,report)
    require(numerical_replay(report,load(dest)),'changed attribution result')
    print(report['effects'])
