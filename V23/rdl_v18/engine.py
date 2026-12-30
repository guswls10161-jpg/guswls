"""Actual BF16 Qwen3-8B, FP32 PEFT adapters. Padded causal inputs, no label tokens after prediction point."""
from plan18 import *
from qcache import WIDTH,full,pad,casepath,torch,Policy
from policy import get_peft_model,LoraConfig,TaskType,CONFIG,REV
from peft.utils.save_and_load import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import save_file,load_file
import gc
class Q18(Policy):
    def __init__(self):
        super().__init__()
        self.initial=load_file(str(OLD/'train/initial/adapter_model.safetensors'))
        self.held=None
        self.cur=(8,4)
        self.obj=None
        self.shape=None
        self.opt=None
        self.params=None
        self.trainable=None
        self.m.eval()
    def logits(self,inp):return full(self,inp)
    def init_adapter(self,r,t):
        if self.cur!=(r,t):
            base=self.m.unload()
            assert base is self.base
            self.trainable=None
            self.params=None
            self.opt=None
            del self.m
            gc.collect()
            torch.cuda.empty_cache()
            cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=r,lora_alpha=r*2,lora_dropout=0.,bias='none',
                      target_modules=CONFIG['modules'],layers_to_transform=list(range(36-t,36)))
            self.m=get_peft_model(self.base,cfg)
            self.cur=(r,t)
        self.m.eval()
        self.params=[(n,p) for n,p in self.m.named_parameters() if p.requires_grad]
        assert all('lora_' in n and w.dtype==torch.float32 for n,w in self.params)
        self.trainable=[w for n,w in self.params]
        assert sum(w.numel() for w in self.trainable)==37888*r*t
    def setup(self,name):
        s=spec(name)
        self.init_adapter(s['rank'],s['top'])
        # Projection/layer-specific seeds. Every smaller rank is an exact row prefix of all larger ranks.
        weights=self.weights()
        for k,w in weights.items():
            if 'lora_B' in k:w.zero_()
            else:
                assert 'lora_A' in k
                gen=torch.Generator(device='cpu').manual_seed(int(key([17037,k])[:14],16))
                temp=torch.empty((64,w.shape[-1]),dtype=w.dtype)
                torch.nn.init.kaiming_uniform_(temp,a=math.sqrt(5),generator=gen)
                w.copy_(temp[:w.shape[0]])
                if k in self.initial:w[:8].copy_(self.initial[k])
        set_peft_model_state_dict(self.m,weights)
        if self.cur==(8,4):assert all(torch.equal(w,self.initial[k]) for k,w in self.weights().items())
        self.opt=torch.optim.AdamW(self.trainable,lr=s['lr'],betas=(.9,.95),weight_decay=.01,foreach=False)
        self.obj=s
    def deploy(self,path):
        t0=clock()
        cfg=read(path/'adapter_config.json')
        t=len(cfg['layers_to_transform'])
        r=cfg['r']
        assert cfg['layers_to_transform']==list(range(36-t,36)) and cfg['lora_alpha']==2*r
        assert set(CONFIG['modules'])==set(cfg['target_modules']) and cfg['revision']==REV
        self.init_adapter(r,t)
        wfile=path/'adapter_model.safetensors'
        w=load_file(str(wfile))
        set_peft_model_state_dict(self.m,w)
        got=self.weights()
        assert set(got)==set(w) and all(torch.equal(got[k],w[k]) for k in w)
        return sha(wfile),clock()-t0
    def export(self,path):
        path.mkdir(parents=True,exist_ok=True)
        w=self.weights()
        assert all(torch.isfinite(v).all() for v in w.values())
        save_file(w,str(path/'adapter_model.safetensors'))
        self.m.peft_config['default'].save_pretrained(path)
        c=read(path/'adapter_config.json')
        c.update(base_model_name_or_path=self.name,revision=REV,inference_mode=True)
        write(path/'adapter_config.json',c)
        return sha(path/'adapter_model.safetensors')
