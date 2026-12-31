# Qwen 학습 코드 발췌

실험 환경의 함수 중 1·2차 학습 표본 구성, 손실과 역전파, 3차 데이터 편입 부분이다. 상위 실험의 GPU 모델, 옵티마이저와 보관 기록을 참조하는 원문이라 단독 실행에는 적합하지 않다. 저장된 결과 검산은 [audit.py](audit.py)로 실행할 수 있다.

## 초기 학습과 이전 사례 재사용

```python
def training(which):
    """Use measured cost savings and preserve ties; STOP is valid at deployment."""
    check(which in ('r1','r2'), 'unknown training round')
    shares = {'train1':1.} if which=='r1' else {'train1':REPLAY,'train2':1.-REPLAY}
    data = {}
    for split, share in shares.items():
        batch = rows(split)
        check(set(batch).isdisjoint(data), 'round overlap')
        positive = [max(x['gains']) for x in batch.values() if max(x['gains'])>EPS]
        scale = statistics.median(positive) if positive else 1.
        group = Counter()
        for key, x in batch.items():
            g = x['gains']
            best = max(g)
            if best <= EPS:
                # All physical choices retain the incumbent at best. Prefer no extra work.
                typ, winners, regret, w = 'retain', [0], [0.,0.,0.], 1.
            else:
                typ = 'improve'
                winners = [i for i, val in enumerate(g) if best-val<=EPS]
                regret = [(best-val)/best for val in g]
                # Bound leverage of a single outlier without discarding its real advantage.
                w = max(.25,min(4.,math.sqrt(best/scale)))
            target = [float(i in winners)/len(winners) for i in range(3)]
            data[key] = dict(state=x['state'], gains=g, split=split, kind=typ,
                             target=target, regret=regret, raw=w, scale=scale)
            group[typ] += w
        for key in batch:
            row = data[key]
            typ = row['kind']
            mass = (ZERO_MASS if typ=='retain' else 1.-ZERO_MASS) if len(group)==2 else 1.
            row['weight'] = share*mass*row['raw']/group[typ]
    check(abs(sum(x['weight'] for x in data.values())-1.) < 1.e-8, 'weight check')
    return data
```

## 가중치 갱신

```python
def fit_step(a, data, target, regret, weight):
    """One full-batch AdamW step. Frozen prefix tensors were checked at capture."""
    t = V.torch
    a.opt.zero_grad(set_to_none=True)
    total = t.zeros((),device='cuda')
    pre, order = [], []
    # All examples in a microbatch have the same causal mask and rotary positions.
    # Use full single-prompt forwards at evaluation and in export parity checks.
    keys = list(data)
    width = lambda i:a.prefix[keys[i]].shape[1]
    for w, idx in groupby(sorted(range(len(keys)),key=width),key=width):
        idx = list(idx)
        for j in range(0,len(idx),MICRO):
            take = idx[j:j+MICRO]
            names = [keys[i] for i in take]
            h = t.cat([a.prefix[k] for k in names],0).to('cuda')
            for layer in a.model.layers[32:]:
                h = layer(h,**a.kwargs[w])
            at = [len(a.evidence[k]['ids'])-1 for k in names]
            y = a.model.norm(h)[list(range(len(take))),at]
            z = (V.F.linear(y.float(),a.p.head)-a.bias)[:,:3]
            lp = V.F.log_softmax(z,dim=-1)
            ce = -(lp * target[take]).sum(dim=-1)
            nr = (lp.exp() * regret[take]).sum(dim=-1)
            value = (weight[take]*(.7*ce+.3*nr)).sum()
            pre.append(z.detach())
            order.extend(names)
            total += value.detach()
            value.backward()
    norm = t.nn.utils.clip_grad_norm_(a.p.trainable,1.,error_if_nonfinite=True)
    check(norm>0 and all(x.grad is not None for x in a.p.trainable), 'no gradient')
    summary = metrics(data, dict(zip(order, t.cat(pre,0).tolist(), strict=True)))
    check(abs(float(total)-summary['loss'])<2.e-5, 'loss mismatch')
    a.opt.step()
    a.opt.zero_grad(set_to_none=True)
    return dict(step=a.count(), grad=float(norm), pre=summary)
```

## 세 번째 학습

```python
def adaptation():
    sealed = read(Q.PRED/'test.meta.json')
    check(sha(PRIMARY)==sealed['output_sha'] and sealed['input_sha']==sha(Q.path('test'))
          and sealed['stages']['r2']==metadata(BASE)['post_sha'],'v25 primary records')
    old = feedback('test')
    data = Q.training('r2')
    for x in data.values():
        total = Q.REPLAY if x['split']=='train1' else 1-Q.REPLAY
        x['weight'] *= SHARES[x['split']]/total
    inp = [json.loads(line) for line in TRAIN.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    check(len(inp)==len(old)==246 and set(x['id'] for x in inp)==set(old), 'legacy coverage')
    check(set(old).isdisjoint(data),'adapt / replay overlap')
    positive = [max(x['gains']) for x in inp if max(x['gains'])>Q.EPS]
    scale = statistics.median(positive) if positive else 1.
    norm = Counter()
    for x in inp:
        k = x['id']
        g = x['gains']
        check(x['state']==old[k]['state'] and len(g)==3 and
              all(abs(a-b)<1.e-7 for a,b in zip(g,old[k]['gains'])), ('legacy row mismatch',k))
        best = max(g)
        if best<=Q.EPS:
            kind, target, regret, w = 'retain',[1.,0.,0.],[0.,0.,0.],1.
        else:
            kind = 'improve'
            y = [float(best-v<=Q.EPS) for v in g]
            target = [v/sum(y) for v in y]
            regret = [(best-v)/best for v in g]
            w = min(4.,max(.25,math.sqrt(best/scale)))
        norm[kind]+=w
        data[k] = dict(state=x['state'],gains=g,split='adapt',kind=kind,target=target,
                       regret=regret,raw=w,scale=scale)
    for k in old:
        x = data[k]
        typ = x['kind']
        mass = (Q.ZERO_MASS if typ=='retain' else 1-Q.ZERO_MASS) if len(norm)==2 else 1.
        x['weight'] = SHARES['adapt']*mass*x['raw']/norm[typ]
    for split, share in SHARES.items():
        check(abs(sum(x['weight'] for x in data.values() if x['split']==split)-share)<1.e-8,'weight')
    return data
```
