"""Qwen3-8B restricted action policy. One frozen backbone, mutable top-layer LoRA.

No model code is imported from a model repository. The tiny backend exists solely
for integration tests and stores different fingerprints from the 8B policy.
"""
from pathlib import Path
import os, time, hashlib, json, math, random
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
                  TOKENIZERS_PARALLELISM='false')
import torch
from torch.nn import functional as F
import transformers, peft
from transformers import AutoTokenizer,AutoModelForCausalLM,Qwen3Config,Qwen3ForCausalLM
from peft import LoraConfig,TaskType,get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file,save_file
BASE=Path(__file__).resolve().parents[1]/'rdl_v16/base'
META=json.loads((BASE.parent/'model_info.json').read_bytes())
REV='b968826d9c46dd6066d109eabc6255188de91218'
assert META['sha']==REV and META['id']=='Qwen/Qwen3-8B'
FILES=[r for r in META['siblings'] if r['rfilename']!='.gitattributes']
from route17 import ACTIONS

CONFIG=dict(rank=8,alpha=16,top=4,modules=['q_proj','v_proj','o_proj','down_proj'],
            lr=0.000025,beta=0.2,epochs=1,accum=4,max_grad=1.,seed=17037)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def messages(state,hints):
    actions=' '.join(f'{k}={t}.' for k,t in zip('ABCD',ACTIONS))
    return [{'role':'system','content':(
        'Set a global policy for a two-step PPO wire router. Preserve the HiGHS C4 assignment cost and '
        'all geometric constraints. Minimize wire searches through completion. Reply A, B, C or D.')},
        {'role':'user','content':actions+' Observations '+json.dumps(state,separators=(',',':'))+
          '. Related training plans from training only '+json.dumps(hints,separators=(',',':'))}]
class Policy:
    def __init__(self,tiny=False):
        start=time.perf_counter()
        self.tiny=tiny
        torch.set_num_threads(2)
        torch.manual_seed(CONFIG['seed'])
        torch.use_deterministic_algorithms(True)
        self.device='cpu' if tiny else 'cuda:0'
        self.tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
        opts=[self.tok.encode(s,add_special_tokens=False) for s in 'ABCD']
        if not (all(len(ids)==1 for ids in opts) and len(set(ids[0] for ids in opts))==4):
            raise ValueError('Action tokens must be distinct single tokens')
        self.tokens=torch.tensor([ids[0] for ids in opts],device=self.device)
        if tiny:
            cfg=Qwen3Config(vocab_size=len(self.tok),hidden_size=48,intermediate_size=80,
                     num_hidden_layers=3,num_attention_heads=3,num_key_value_heads=1,head_dim=16)
            base=Qwen3ForCausalLM(cfg)
            self.name='tiny-random-qwen3-test-only'
        else:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('Qwen3-8B BF16 requires a supported GPU')
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
            for row in FILES:
                p=BASE/row['rfilename']
                if not p.is_file() or p.stat().st_size!=row['size']:
                    raise RuntimeError('Expected read-only local 8B checkpoint')
            torch.cuda.reset_peak_memory_stats()
            base=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map={'':self.device},
                local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa')
            self.name='Qwen/Qwen3-8B'
        total=sum(p.numel() for p in base.parameters())
        layers=base.config.num_hidden_layers
        if not tiny and (base.config.model_type!='qwen3' or total!=8190735360 or layers!=36):
            raise ValueError(('Unexpected backbone',total,layers))
        base.requires_grad_(False)
        base.config.use_cache=False
        self.base=base
        cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=CONFIG['rank'],lora_alpha=CONFIG['alpha'],
            lora_dropout=0.,bias='none',target_modules=CONFIG['modules'],
            layers_to_transform=list(range(max(0,layers-CONFIG['top']),layers)))
        self.m=get_peft_model(base,cfg)
        self.m.eval()
        self.params=[(n,p) for n,p in self.m.named_parameters() if p.requires_grad]
        assert self.params and all('lora_' in n and p.dtype==torch.float32 for n,p in self.params)
        self.trainable=[p for _,p in self.params]
        self.opt=self.make_opt()
        self.encodings={}
        self.info=dict(name=self.name,revision=None if tiny else REV,backbone_params=total,
              trainable=sum(p.numel() for p in self.trainable),tensors=len(self.params),
              device='CPU' if tiny else torch.cuda.get_device_name(),torch=str(torch.__version__),
              transformers=transformers.__version__,peft=peft.__version__,config=CONFIG,
              load_s=time.perf_counter()-start)
    def make_opt(self):
        return torch.optim.AdamW(self.trainable,lr=CONFIG['lr'],betas=(.9,.95),weight_decay=.01,foreach=False)
    def _ids(self,inp):
        key=json.dumps(inp,sort_keys=True)
        if key not in self.encodings:
            ids=self.tok.apply_chat_template(messages(inp['state'],inp['hints']),enable_thinking=False,
                tokenize=True,add_generation_prompt=True)
            if len(ids)>640:raise ValueError('State exceeds bounded context')
            if len(self.encodings)>=192:self.encodings.clear()
            self.encodings[key]=torch.tensor([ids],dtype=torch.long,device=self.device)
        return self.encodings[key]
    def logits(self,inp):
        # Compute only the 4 legal logits of the final token. No teacher labels in prompts.
        h=self.base.model(input_ids=self._ids(inp),use_cache=False).last_hidden_state[0,-1,:]
        out=F.linear(h.float(),self.base.lm_head.weight.index_select(0,self.tokens).float())
        if not torch.isfinite(out).all():raise ValueError('Non-finite action scores')
        return out
    @torch.no_grad()
    def act(self,inp):
        start=time.perf_counter()
        self.m.eval()
        y=self.logits(inp)
        score=y.tolist()
        return dict(action=int(y.argmax()),logits=score,seconds=time.perf_counter()-start)
    def weights(self):
        return {k:v.detach().cpu().contiguous().clone() for k,v in
                get_peft_model_state_dict(self.m,save_embedding_layers=False).items()}
    def snapshot(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        w=self.weights()
        if not all(torch.isfinite(t).all() for t in w.values()):raise ValueError('Bad LoRA')
        save_file(w,str(folder/'adapter_model.safetensors'))
        self.m.peft_config['default'].save_pretrained(folder)
        c=folder/'adapter_config.json'
        cfg=json.loads(c.read_bytes())
        cfg.update(base_model_name_or_path=self.name,revision=None if self.tiny else REV,inference_mode=True)
        c.write_text(json.dumps(cfg,indent=2),encoding='utf8')
        states={}
        for idx,p in enumerate(self.trainable):
            for k,v in self.opt.state.get(p,{}).items():states[f'{idx}.{k}']=v.detach().cpu().clone()
        if states and not all(torch.isfinite(t).all() for t in states.values()):raise ValueError('Bad optimizer')
        save_file(states,str(folder/'adam.safetensors'))
        record=dict(model=self.name,revision=self.info['revision'],params=[n for n,_ in self.params],config=CONFIG,
            adapter=digest(folder/'adapter_model.safetensors'),optimizer=digest(folder/'adam.safetensors'))
        (folder/'hashes.json').write_text(json.dumps(record,indent=2),encoding='utf8')
        return record['adapter']
    def restore(self,folder):
        r=json.loads((folder/'hashes.json').read_bytes())
        a=folder/'adapter_model.safetensors'
        b=folder/'adam.safetensors'
        if not (r['model']==self.name and r['revision']==self.info['revision'] and r['config']==CONFIG
                and r['params']==[n for n,p in self.params] and r['adapter']==digest(a) and r['optimizer']==digest(b)):
            raise ValueError('Mismatched checkpoint or optimizer')
        w=load_file(str(a))
        set_peft_model_state_dict(self.m,w)
        actual=self.weights()
        if actual.keys()!=w.keys() or not all(torch.equal(actual[k],v) for k,v in w.items()):
            raise RuntimeError('Checkpoint round-trip mismatch')
        self.opt=self.make_opt()
        for key,v in load_file(str(b)).items():
            idx,k=key.split('.',1)
            self.opt.state[self.trainable[int(idx)]][k]=v if k=='step' else v.to(self.device)
        self.opt.zero_grad(set_to_none=True)
        self.m.eval()
        return r['adapter']
    def update(self,rows,cycle):
        if not rows:raise ValueError('No informative feedback')
        before=self.weights()
        def margin(r):
            z=self.logits(r['input'])
            return z[r['win']]-z[r['lose']]
        # Freeze the parent policy's log-odds for this batch only. No second backbone.
        start=time.perf_counter()
        self.m.eval()
        with torch.no_grad():ref=[float(margin(r)) for r in rows]
        rng=random.Random(CONFIG['seed']+cycle)
        self.m.train()
        order=list(range(len(rows)))
        losses=[];grad=[]
        for epoch in range(CONFIG['epochs']):
            rng.shuffle(order)
            for j in range(0,len(rows),CONFIG['accum']):
                group=order[j:j+CONFIG['accum']]
                self.opt.zero_grad(set_to_none=True)
                for i in group:
                    x=CONFIG['beta']*(margin(rows[i])-ref[i])
                    loss=F.softplus(-x)
                    if not math.isfinite(loss.item()):raise FloatingPointError('Loss')
                    (loss/len(group)).backward()
                    losses.append(loss.item())
                norm=torch.nn.utils.clip_grad_norm_(self.trainable,CONFIG['max_grad'],error_if_nonfinite=True)
                grad.append(float(norm))
                self.opt.step()
        self.m.eval()
        after=self.weights()
        delta=math.sqrt(sum((after[k]-v).square().sum().item() for k,v in before.items()))
        changed=sum(not torch.equal(after[k],v) for k,v in before.items())
        if not changed or not math.isfinite(delta) or delta<=0:raise RuntimeError('No valid parameter update')
        with torch.no_grad():post=[float(margin(r)) for r in rows]
        return dict(examples=len(rows),steps=len(grad),losses=losses,grad_norms=grad,
            step_counter=int(self.opt.state[self.trainable[0]]['step'].item()),
            train_margin_before=sum(ref)/len(ref),train_margin_after=sum(post)/len(post),
            l2_change=delta,changed=changed,seconds=time.perf_counter()-start,
            peak_bytes=0 if self.tiny else torch.cuda.max_memory_allocated())

