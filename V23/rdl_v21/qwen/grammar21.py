"""Cut ranking + five loop controls. Branching is external to this policy."""
from pathlib import Path
import itertools,json,hashlib

HOME=Path(__file__).resolve().parent
V21=HOME.parent
LAB=V21.parent
V20=LAB/'rdl_v20'
OPS='+-*<>'
CUT='evsdtrgf'
FIELDS=dict(limit=[6,8,10,12,14,16],scan=[12,16,24,32,40,60],
            rounds=[20,25,30,35,40,45],patience=[2,3,4,5,6,8],switch=[1,2,3,4,5,6])
SYMBOLS=''.join(sorted(set(CUT+OPS+'012345')))
def allowed(pre):
    if len(pre)>=12:return ''
    if len(pre)>=7:return '012345'
    if len(pre)%2:return OPS
    return ''.join(c for c in CUT if c not in pre)
def expression(s):
    def op(a,c,b):
        if c in '<>':return ('max' if c=='>' else 'min')+f'({a},{b})'
        return f'({a}{c}{b})'
    return op(op(*s[:3]),s[3],op(*s[4:7]))
def compile_policy(code):
    if len(code)!=12 or any(c not in allowed(code[:i]) for i,c in enumerate(code)):
        raise ValueError(code)
    return dict(cut=expression(code[:7]),branch='q',cap=.045,legacy_branch=True,
        **{k:v[int(c)] for c,(k,v) in zip(code[7:],FIELDS.items())})
def prompt():
    return ('Write a short scoring program to minimize total verified proof seconds on RDL branch-and-cut problems. '
      'Only score cuts. Branching follows the solver. Use 4 different features, 3 operators and 5 control digits. '
      'Alternate features and operators, combine the left and right pairs by the middle operator. '
      'Operators + - * <min >max. Higher is better. '
      'Features e efficacy v violation s sparsity d inverse denominator t inverse support size r relative round '
      'g residual gap f share of fractional assignments. Control digits each 0 to 5, increasing: '
      'cut batch size, scan budget, maximum rounds, stall patience, parity spacing. Return the 12 symbols.')
def seed_for(f,i):
    assert f in (1,2,3) and 0<=i<6
    return 210301+f*10000+17*i
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,item):
    assert p.resolve().is_relative_to(HOME)
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(item,allow_nan=False,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    temp.replace(p)
def encode_original(r):
    """V20 interleaves branch and cut ranking. Explicitly discard both branch expression and cap."""
    s=r['code']
    code=s[:7]+s[14:17]+s[18:20]
    p=compile_policy(code)
    assert all(p[k]==r['policy'][k] for k in ['cut',*FIELDS])
    return code
if __name__=='__main__':
    n=0
    for fold,source in load(V20/'evolution/g2/ranking.json').items():
        for row in source:
            encode_original(row);n+=1
    print('Verified V20 round trips',n)
