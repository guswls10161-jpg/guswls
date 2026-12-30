"""Run exact Qwen weights below the tested memory limit. Use only the four legal vocabulary rows."""
from shared import *
from policy import (Policy as Parent,BASE,REV,CONFIG,AutoModelForCausalLM,AutoTokenizer,torch,peft,
                    transformers,LoraConfig,TaskType,get_peft_model)
CAP_GIB=14.12
class Policy(Parent):
    def __init__(self):
        start=clock()
        self.tiny=False
        self.name='Qwen/Qwen3-8B'
        self.device='cuda:0'
        torch.set_num_threads(2)
        torch.manual_seed(CONFIG['seed'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(CAP_GIB*(2**30)/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        self.tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
        ids=[self.tok.encode(c,add_special_tokens=False) for c in 'ABCD']
        assert all(len(x)==1 for x in ids)
        self.tokens=torch.tensor([x[0] for x in ids],device='cuda')
        self.base=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True,
              trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa',device_map=None)
        m=self.base
        m.requires_grad_(False)
        m.eval()
        m.config.use_cache=False
        total=sum(p.numel() for p in m.parameters())
        assert total==8190735360 and m.config.num_hidden_layers==36
        self.encodings={}
        model=m.model
        self.head=m.lm_head.weight.index_select(0,self.tokens.cpu()).float().cuda()
        assert torch.equal(self.head.cpu(),m.lm_head.weight.index_select(0,self.tokens.cpu()).float())
        # No full embedding or language-model head on GPU. Compare every decoder tensor in both directions.
        checked=0
        for layer in list(model.layers)+[model.norm,model.rotary_emb]:
            for param in layer.parameters():
                cpu=param.detach()
                assert cpu.device.type=='cpu'
                dest=cpu.cuda()
                if not torch.equal(dest.cpu(),cpu):raise RuntimeError(('device copy error',checked))
                param.data=dest
                checked+=1
            layer.cuda()
        self.verified=checked
        print('verified tensor copies',checked,'reserved GiB',round(torch.cuda.memory_reserved()/2**30,3),flush=True)
        cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,lora_dropout=0.,bias='none',
            target_modules=CONFIG['modules'],layers_to_transform=list(range(32,36)))
        self.m=get_peft_model(self.base,cfg)
        self.m.eval()
        self.params=[(n,p) for n,p in self.m.named_parameters() if p.requires_grad]
        assert all('lora_' in n and w.dtype==torch.float32 and w.is_cuda for n,w in self.params)
        self.trainable=[p for n,p in self.params]
        self.opt=self.make_opt()
        self.info=dict(name=self.name,revision=REV,backbone_params=total,verified=checked,
                       device=torch.cuda.get_device_name(0),torch=str(torch.__version__),transformers=transformers.__version__,
                       peft=peft.__version__,load_s=clock()-start,limit_gib=CAP_GIB)
    def embed(self,ids):
        x=self.base.model.embed_tokens(ids.cpu())
        return x.to(self.device)
