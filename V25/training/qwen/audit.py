"""Recompute the reported training metrics from the archived per-action scores."""
from pathlib import Path
import hashlib, json, math
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from scores import metrics
    unseen = set(read(ROOT/'app/boards.json'))
    unseen = {board for board in unseen if board.startswith('f')}
    prior = None
    for i,expected in enumerate([294,588,834],1):
        r = f'r{i}'
        feedback = HERE / r / 'feedback.json'
        rec = read(HERE / r / 'trace.json')
        examples = read(feedback)
        check(len(examples)==expected and len(unseen)==15,'case count')
        check(not ({k.split('_')[0] for k in examples} & unseen),'held-out data in feedback')
        check(digest(feedback)==rec['feedback_sha'], 'feedback hash')
        check(digest(ROOT/'weights/LoRA'/r/'adapter_model.safetensors')==rec['post_sha'],'weight hash')
        check(prior is None or rec['pre_sha']==prior,'checkpoint lineage')
        check(rec['step']-rec['pre_step']==12 and rec['l2']>0,'update')
        for when in ('pre','post'):
            computed=metrics(examples,rec[when+'_logits'])
            for key,value in computed.items():
                target=rec[when][key]
                check(math.isclose(value,target,abs_tol=1e-8) if isinstance(value,float) else value==target,(r,when,key))
        prior=rec['post_sha']
        print(r,len(examples),'구역, 12회 갱신, 손실',round(rec['pre']['loss'],6),'→',round(rec['post']['loss'],6))
    print('LoRA 해시, 학습 이력, 평가 데이터 분리 및 손실 검산 통과')


if __name__ == '__main__':
    main()
