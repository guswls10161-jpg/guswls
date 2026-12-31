import math
from collections import Counter
ALLOWED='ABC'
def check(ok,message):
    if not ok:raise ValueError(message)

def probs(z):
    m = max(z)
    u = [math.exp(v-m) for v in z]
    return [v/sum(u) for v in u]


def metrics(data, logits):
    """Independent CPU loss; all improvements and regret here are in-sample only."""
    check(set(logits)==set(data), 'logit coverage')
    loss = realized = oracle = 0.
    top = Counter()
    fit = 0
    for k, x in data.items():
        values = logits[k][:3]
        p = probs(values)
        idx = p.index(max(p))
        top[ALLOWED[idx]] += 1
        fit += int(x['target'][idx]>0)
        realized += x['gains'][idx]
        oracle += max(x['gains'])
        ce = -sum(y*math.log(max(pp,1.e-300)) for y,pp in zip(x['target'],p))
        regret = sum(y*pp for y,pp in zip(x['regret'],p))
        loss += x['weight']*(.7*ce+.3*regret)
    return dict(n=len(data),actions=top,correct=fit,loss=loss,local_gain=realized,
                local_oracle=oracle)
