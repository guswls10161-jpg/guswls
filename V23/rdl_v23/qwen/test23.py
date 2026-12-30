"""CPU-only contract checks. Temporary inputs never enter a training directory."""
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from audit23 import compare,numerical_replay
from attribution23 import evaluate_training


class Contracts(unittest.TestCase):
    def test_context_free_order_bound(self):
        def analysis(arcs):
            rows=[dict(board=str(i),chosen=a,rejected=b,stage=1) for i,(a,b) in enumerate(arcs)]
            scores=dict(a=-1.,b=-2.,c=-3.)
            correct=sum(scores[x]>scores[y] for x,y in arcs)
            return evaluate_training(dict(pairs=rows,initial_logps=scores,pre_logps=scores,
                post_logps=scores,post=dict(new=dict(raw_preferred=correct))))
        acyclic=analysis(['ab','ba','bc'])
        self.assertEqual(acyclic['unavoidable_errors_at_least'],1)
        self.assertEqual(acyclic['best_strict_correct'],2)
        self.assertIsNone(analysis(['ab','bc','ca'])['best_strict_correct'])

    def test_numeric_replay(self):
        # The solver and CUDA environments use different CPython implementations of sum().
        row=dict(stage=1,board='t0201',weight=0.001541138531792864)
        self.assertTrue(numerical_replay([row],[dict(row,weight=0.0015411385317928635)]))
        for delta in (dict(stage=True),dict(board='t0202'),dict(weight=row['weight']+1.e-12),
                      dict(weight=float('nan')),dict(unknown=1)):
            self.assertFalse(numerical_replay([row],[dict(row,**delta)]))
        self.assertFalse(numerical_replay([row],[]))

    def test_replay(self):
        initial=P.fit_info(0)
        self.assertEqual(initial['step'],20)
        self.assertEqual(initial['n_trainable'],1212416)
        for kind,mode in [('cut','gen'),('layout','design')]:
            evidence=P.load(P.OLD/f'evidence/{kind}4.json')
            for row in evidence['samples']:
                for x in row['duplicates']+[row]:
                    # Use the actual V22 draw but compare our version's translation of its first digit.
                    if kind=='cut':x['policy']=P.policy(x['code'])
                    self.assertEqual(x['code'],P.verify_sample(x,mode,evidence['vocab']))
            self.assertFalse(compare(evidence['samples'],evidence['samples'],kind=='layout')['changed'])
            evidence['samples'][0]['steps'][0]['logp']+=1
            with self.assertRaises(ValueError):
                P.verify_sample(evidence['samples'][0],mode,evidence['vocab'])

    def test_limits(self):
        expected=[2,3,4,6,8,10]
        for j,k in enumerate(expected):
            self.assertEqual(P.policy(f'e+v*f-s{j}0123')['limit'],k)
        for code in ['e+e*f-s00123','e+v*f-s90123','not executable']:
            with self.assertRaises(ValueError):P.policy(code)

    def test_training_contract(self):
        with TemporaryDirectory(dir=P.HOME) as root:
            root=Path(root);dest=root/'qwen'
            with patch.multiple(P,V=root,HOME=dest):
                for n,key in [(1,'t001'),(2,'t112')]:
                    d=root/'corpus'/key
                    d.mkdir(parents=True)
                    d.joinpath('meta.json').write_text(json.dumps(dict(key=key,signature=str(n))))
                    d.joinpath('result.json').write_text(json.dumps(dict(board=key,status='routed')))
                    feed=dict(board=key,split='train',chosen='e+v*f-s40123',rejected='d-t+g*r10345',
                              fast_s=0.5,slow_s=1.)
                    P.save(dest/f'feedback{n}.json',[feed])
                    rows=[dict(id=k,code=feed[k],proof_s=feed[duration],children=0,proof_lp=1,
                               status='certified',policy=P.policy(feed[k]),key=key,route='same',
                               full=True,guided=0,objective=100.)
                          for k,duration in [('chosen','fast_s'),('rejected','slow_s')]]
                    race=root/'races'/f'train{n}'/(key+'.json')
                    race.parent.mkdir(parents=True)
                    race.write_text(json.dumps(rows))
                pairs,_=P.dataset(2)
                self.assertEqual(len(pairs),125)
                self.assertAlmostEqual(sum(t['weight'] for t in pairs),1.)
                self.assertAlmostEqual(pairs[-1]['weight'],.4)
                self.assertAlmostEqual(pairs[-2]['weight'],.4)
                scores={k:-1. for k in P.programs(pairs)}
                self.assertEqual(P.summary(pairs,scores,scores)['new']['board_count'],2)
                rows[0]['status']='timeout'
                race.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):P.dataset(2)
                rows[0].update(status='certified',proof_s=0.4)
                race.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):P.dataset(2)
                feed['board']='z003'
                dest.joinpath('feedback2.json').write_text(json.dumps([feed]))
                with self.assertRaises(ValueError):P.dataset(2)

    def test_seeds(self):
        self.assertEqual(P.seed('plain',3),P.seed('gen',3))
        self.assertEqual(P.seed('designplain',3),P.seed('design',3))
        self.assertNotEqual(P.seed('gen',3),P.seed('design',3))


if __name__=='__main__':unittest.main()
