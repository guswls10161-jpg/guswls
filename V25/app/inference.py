"""Portable V25 local policy. Inputs are recomputed observations, never outcome tables."""
from pathlib import Path
import hashlib
import time
import json
import numpy as np

HOME = Path(__file__).resolve().parent.parent
WEIGHTS = HOME / 'weights'

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def graph(regions, path):
    """graph25.Policy.forward for a single unpadded board, using the exported FP32 tensors."""
    with np.load(path, allow_pickle=False) as archive:
        net = dict(archive)
    def linear(key, x):
        return x @ net[key+'.weight'].T + net[key+'.bias']
    def silu(x):
        return x / (1.0 + np.exp(-x))
    features = np.asarray([r['X'] for r in regions], np.float32)
    w = np.asarray([r['W'] for r in regions], np.float64)
    d = np.arange(w.shape[-1])
    w[:,d,d] = 0.
    m = (w / np.maximum(1., w.sum(-1, keepdims=True))).astype(np.float32)
    h = silu(linear('start.0',features))
    for j in (0,1):
        key = f'layers.{j}.'
        pair = np.concatenate((h,m@h),axis=-1)
        h = h + linear(key+'2',silu(linear(key+'0',pair)))
    local = linear('local',h)
    joined = np.concatenate((h.mean(-2),h.max(-2),local.mean(-2)),axis=-1)
    scores = linear('globalhead.2',silu(linear('globalhead.0',joined)))
    if scores.shape!=(6,2) or not np.isfinite(scores).all():
        raise ValueError('GNN output invalid')
    return scores

def tokenize(tok, calibration, state):
    # Exact Qwen3 non-thinking two-message template for the V25 policy.
    request = ('<|im_start|>system\n'+calibration['system']+'<|im_end|>\n'
               '<|im_start|>user\n'+calibration['user']+state+'<|im_end|>\n'
               '<|im_start|>assistant\n<think>\n\n</think>\n\n')
    return tok.encode(request,add_special_tokens=False).ids

def infer(k,folder,mode,r):
    src = folder/'regions.json'
    regions = json.loads(src.read_bytes())
    ctl = dict(board=k,round=str(r),mode=mode,observation=sha(src),device='CPU')
    start = time.perf_counter()
    order = np.argsort([-g['rank'] for g in regions],kind='stable')[:2].tolist()
    if mode in ('gnn','both'):
        gnn = WEIGHTS/'GNN'/f'r{r}.npz'
        scores = graph(regions,gnn)
        order = np.argsort(-scores.max(1),kind='stable')[:2].tolist()
        ctl.update(graph=sha(gnn.with_suffix('.pt')),npz=sha(gnn),predicted_log_gain=scores.tolist())
    ctl['region_stage_s'] = time.perf_counter()-start
    print('선택한 영역 번호 (0~5)', *order,flush=True)
    actions = ['B' if mode=='fixedB' else 'C']*2
    if mode in ('both','qwen'):
        from tokenizers import Tokenizer
        from qwen_cpu import predict
        t = time.perf_counter()
        from prepare import model_folder
        base = model_folder()
        adapter = WEIGHTS/'LoRA'/f'r{r}'
        config = json.loads((adapter/'policy.json').read_bytes())
        bias = config['calibration']
        digest = sha(adapter/'adapter_model.safetensors')
        if digest!=config['post_sha']:
            raise ValueError('LoRA 파일 불일치. python team.py --verify로 파일을 확인하세요.')
        tok = Tokenizer.from_file(str(base/'tokenizer.json'))
        if tokenize(tok,bias,bias['state'])!=bias['tokens']:
            raise ValueError('Qwen 입력 형식이 학습 시점과 다릅니다.')
        ids = [tokenize(tok,bias,regions[i]['state']) for i in order]
        ctl.update(load_s=time.perf_counter()-t,adapter=digest,model_revision=config['model']['revision'],
                   prompt_ids=ids,backend='NumPy, BF16 weights, FP32 matrix products')
        t = time.perf_counter()
        logits = predict(base,adapter,ids,bias['logits'])
        actions = ['ABC'[int(np.argmax(row))] for row in logits]
        ctl.update(logits=logits,qwen_s=time.perf_counter()-t)
    ctl['plan'] = list(zip(order,actions))
    (folder/'choices.json').write_text(json.dumps(ctl,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    print('영역별 선택',ctl['plan'],flush=True)
    return ctl
