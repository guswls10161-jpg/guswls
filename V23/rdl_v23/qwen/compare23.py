"""Read-only group audits, paired common-seed contrasts and rank shifts for both Qwen arms."""
import argparse,sys,subprocess,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from protocol23 import load,save,sha,require,HOME
from audit23 import first,compare


def collect(stage,rank=False):
    require(not P.NOGEMMA,'compare23 evaluates both groups from the main qwen folder')
    control=HOME/'nogemma'
    folders={'retrieval':HOME,'blind':control}
    summary={}
    trips={}
    for group,path in folders.items():
        prog=['extend23.py',str(stage),'--audit'] if stage else ['audit23.py','0']
        subprocess.run([sys.executable,'-B','-X','utf8',str(HOME/prog[0]),*prog[1:]]
                       +(['--nogemma'] if path==control else []),check=True)
        cfg=load(path/'protocol.json')
        require(cfg['nogemma']==(group=='blind'),'group')
        require((cfg['decision_sha'] is None)==(group=='blind'),'decision')
        entries=[]
        for i in range(stage+1):
            a=load(path/f'audit{i}.json')
            t=a['training']
            row=dict(stage=i,adapter=a['adapter'],elapsed=a['total_s'],peak_gib=a['peak_gib'])
            if i:
                row.update(new_pairs=t['latest'],all_new_pairs=t['new'],boards=t['new_boards'],step=t['step'],
                           l2=t['l2'],pre=t['before']['new'],post=t['after']['new'])
            entries.append(row)
        summary[group]=entries
        trips[group]=cfg
    for k in ['initial_sha','initial_adam','initial_step','limits','opt','seed','replay_mass','temperature',
              'cut_count','design_count','layout_temperature','source_hashes']:
        require(trips['retrieval'][k]==trips['blind'][k],('unmatched protocol',k))
    require(trips['retrieval']['questions']['gen']!=trips['blind']['questions']['gen'],'no retrieval difference')
    require(trips['retrieval']['questions']['plain']==trips['blind']['questions']['gen'],'different control prompts')
    require(trips['retrieval']['questions']['designplain']==trips['blind']['questions']['design'],'different layouts')
    contrasts=[]
    def draws(folder,key,i):
        return first(load(folder/'evidence'/f'{key}{i}.json')['samples'])
    for i in range(stage+1):
        for primary,noctx in [('gen','plain'),('design','designplain')]:
            layout=primary=='design'
            a=draws(HOME,primary,i)
            b=draws(HOME,noctx,i)
            c=draws(control,primary,i)
            if not i:
                require(all(x['steps']==y['steps'] for x,y in zip(b,c,strict=True)),'stage0 control logits')
            contrasts.append(dict(stage=i,task=primary,
                prompt_only=compare(b,a,layout),weight_only_at_plain_prompt=compare(c,b,layout),
                total=compare(c,a,layout)))
    answer=dict(stage=stage,groups=summary,matched_prompts=True,contrasts=contrasts)
    if rank:
        require(stage==2,'ranking after both updates')
        blind=load(control/'rank.json')
        main=load(HOME/'rank.json')
        require(blind['gen0']==main['plain0'],'initial logits differ')
        require(all(blind[f'gen{i}']==blind[f'plain{i}'] for i in range(3)),'blind alias')
        grid={**{k:v for k,v in main.items()},**{f'blind{j}':blind[f'gen{j}'] for j in range(3)}}
        chosen={k:v[0]['code'] for k,v in grid.items()}
        effect={}
        for pair in [('gen0','gen2'),('plain0','plain2'),('blind0','blind2'),
                     ('plain0','gen0'),('plain2','gen2'),('blind2','plain2'),('blind2','gen2')]:
            scores=[{r['code']:r['logp'] for r in grid[t]} for t in pair]
            require(scores[0].keys()==scores[1].keys(),'mismatched options')
            delta=[scores[1][k]-v for k,v in scores[0].items()]
            effect['-to-'.join(pair)]=dict(before=chosen[pair[0]],after=chosen[pair[1]],
                changed=chosen[pair[0]]!=chosen[pair[1]],
                rms_logp_shift=math.sqrt(sum(x*x for x in delta)/len(delta)))
        answer.update(options_sha=sha(HOME/'options.json'),rank_changes=effect,top=chosen)
    return answer


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int,choices=(0,1,2))
    parser.add_argument('--rank',action='store_true')
    parser.add_argument('--commit',action='store_true')
    a=parser.parse_args()
    result=collect(a.stage,a.rank)
    file=HOME/(f'comparison{a.stage}'+('_rank' if a.rank else '')+'.json')
    if a.commit:save(file,result)
    if file.is_file():require(result==load(file),'comparison changed')
    print('matched control verified',[(x['stage'],x['task'],x['total']['changed'])
                                      for x in result['contrasts']],result.get('top',{}))
