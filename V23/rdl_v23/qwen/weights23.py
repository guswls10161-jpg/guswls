"""CPU verification of actual FP32 LoRA tensors, independent of reported DPO losses."""
import argparse,json,math,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from protocol23 import fit_info,stage_dir,HOME,save,load,require


def read_weights(n):
    info=fit_info(n)
    folder=stage_dir(n)
    config=load(folder/'adapter_config.json')
    assert config['r']==8 and config['lora_alpha']==16
    assert config['layers_to_transform']==[32,33,34,35]
    assert sorted(config['target_modules'])==['down_proj','o_proj','q_proj','v_proj']
    binary=(folder/'adapter_model.safetensors').read_bytes()
    size=int.from_bytes(binary[:8],'little')
    records=json.loads(binary[8:8+size])
    payload=memoryview(binary)[8+size:]
    data={}; covered=[]
    for name,entry in records.items():
        if name=='__metadata__':continue
        ident=re.fullmatch(r'base_model\.model\.model\.layers\.(3[2-5])\.(?:mlp|self_attn)\.'
                           r'(q_proj|v_proj|o_proj|down_proj)\.lora_([AB])\.weight',name)
        assert ident and entry['dtype']=='F32',name
        block,mod,side=ident.groups()
        a,b=entry['data_offsets']
        assert 0<=a<b<=len(payload)
        covered.append((a,b))
        array=np.frombuffer(payload[a:b],dtype='<f4').reshape(entry['shape'])
        assert array.shape[0 if side=='A' else 1]==8 and np.isfinite(array).all()
        data.setdefault(block+'/'+mod,{})[side]=array.astype(np.float64)
    covered.sort()
    assert len(covered)==32 and covered[0][0]==0 and covered[-1][1]==len(payload)
    assert all(x[1]==y[0] for x,y in zip(covered,covered[1:]))
    assert len(data)==16 and all(set(value)=={'A','B'} for value in data.values())
    assert sum(x.size for pair in data.values() for x in pair.values())==info['n_trainable']==1212416
    return info,data


def product_l2_sq(x,y):
    # ||XY||_F^2 = trace(X.T X Y Y.T); compute on rank dimensions only.
    return float(np.trace((x.T@x)@(y@y.T)))


def distance(from_stage,to_stage):
    prev,before=read_weights(from_stage)
    fit,after=read_weights(to_stage)
    terms={};w2=0.;delta2=0.;effective2=0.;total=0;changed=0
    for k in sorted(after):
        x0,y0=before[k]['B'],before[k]['A']
        x1,y1=after[k]['B'],after[k]['A']
        u,v=x1-x0,y1-y0
        numerator=float(np.sum(u*u)+np.sum(v*v))
        denominator=float(np.sum(x0*x0)+np.sum(y0*y0))
        # scale * ((B1-B0) A1 + B0 (A1-A0)), with scale alpha/rank = 2.
        squared=4.*product_l2_sq(np.column_stack((u,x0)),np.vstack((y1,v)))
        assert math.isfinite(squared) and squared>=0
        n=int(np.count_nonzero(u)+np.count_nonzero(v))
        terms[k]=dict(changed=n,tensor_delta_l2=round(math.sqrt(numerator),10),
                      effective_delta_l2=round(math.sqrt(squared),10))
        w2+=denominator;delta2+=numerator;effective2+=squared
        total+=u.size+v.size;changed+=n
    assert total==1212416 and 0<changed<=total and effective2>0
    diff=math.sqrt(delta2)
    if from_stage+1==to_stage:
        assert fit['pre_sha']==prev['post_sha'] and fit['pre_adam_sha']==prev['optimizer_sha']
        assert math.isclose(diff,fit['l2'],rel_tol=5e-6,abs_tol=1e-8)
    return dict(before=prev['post_sha'],after=fit['post_sha'],trainable=total,
        backbone_params=8190735360,changed=changed,tensor_delta_l2=round(diff,10),
        relative_to_adapter_l2=round(math.sqrt(delta2/w2),10),
        effective_delta_l2=round(math.sqrt(effective2),10),projections=terms)


def main():
    if not __debug__:raise RuntimeError('assertions required')
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument('stage',type=int,choices=(1,2))
    options.add_argument('--nogemma',action='store_true')
    options.add_argument('--commit',action='store_true')
    args=options.parse_args()
    n=args.stage; path=HOME/f'weight_check{n}.json'
    report=dict(valid=True,stage=n,incremental=distance(n-1,n))
    if n==2:report['cumulative']=distance(0,2)
    if args.commit:save(path,report)
    if path.is_file():require(load(path)==report,'weight delta changed')
    print({k:v for k,v in report['incremental'].items() if k!='projections'})


if __name__=='__main__':main()
