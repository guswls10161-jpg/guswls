"""Independent integer audit for ASK 2027, with arbitrary polyline layers.
Adapted in V14 from research/audit/exact_straight.py without solver imports.
The public function audit(folder,solution) accepts two pathlib.Path objects.
All geometry and ratio checks use integer arithmetic. Decimal output is
for reporting and comparison with rounded reference metadata only.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal as D, getcontext
from fractions import Fraction
from pathlib import Path

getcontext().prec = 42
SQRT2 = D(2).sqrt()
WEIGHTS = {'small': D('0.2'), 'medium': D('0.3'), 'large': D('0.5')}
LAYERS = ('m1', 'm2', 'm3', 'm4')
CELL = 64
BASE = Path(__file__).resolve().parents[2]


def require(ok, *msg):
    if not ok:
        raise ValueError(' '.join(map(str,msg)))


def unique_keys(items):
    obj = dict(items)
    require(len(obj)==len(items),'duplicate JSON object key')
    return obj


def parse(raw):
    return json.loads(raw.decode('utf-8-sig'), parse_float=D, object_pairs_hook=unique_keys)


def parameters(path):
    """Read only the scalar mappings in these published input_*.yaml files."""
    stack, scalars = [], {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.split('#',1)[0].rstrip()
        if not line or line.strip().startswith('- '):
            continue
        indent = len(line)-len(line.lstrip())
        key,sep,value = line.strip().partition(':')
        require(sep and key,'unknown YAML entry',line)
        while stack and stack[-1][0]>=indent:
            stack.pop()
        if not value.strip():
            stack.append((indent,key))
            continue
        key = '.'.join([k for _,k in stack]+[key])
        require(key not in scalars,'duplicate YAML key',key)
        scalars[key] = value.strip()
    fixed = {'layout.L':4,'spec.delta':4,'spec.sc.C4':152,'spec.sc.micro':48,
             'spec.sc_via.micro':20,'spec.sc_via.C4':28,'spec.sc_via.via':12,
             'spec.sc_wire.micro':18,'spec.sc_wire.C4':26,
             'spec.sc_wire.via':10,'spec.sc_wire.wire':8,
             'placement.q':3,'placement.p':6,'eta':25}
    for key,expected in fixed.items():
        require(int(scalars[key])==expected,'unsupported rule',key)
    groups = {'G'+str(i) for i in range(1,int(scalars['signal.K'])+1)}
    counts = {g:int(scalars['signal.'+g]) for g in groups}
    require(sum(counts.values())==int(scalars['signal.N']),'YAML signal counts')
    limits = {}
    for key,value in scalars.items():
        if key.startswith(('routing.rho.','routing.sigma.')):
            k = key.rsplit('.',1)[1]
            require(k in groups or k.lower() in LAYERS,'unrecognized routing limit',key)
            if value.lower() not in ('null','~'):
                limits[k] = Fraction(value)
    require('M1' in limits and 'G1' in limits,'missing limits')
    return int(scalars['layout.W']),int(scalars['layout.H']),counts,limits


@dataclass(frozen=True)
class Length:
    """a + b*sqrt(2), with integer coefficients."""
    a: int = 0
    b: int = 0

    def __add__(self,other):
        return Length(self.a+other.a,self.b+other.b)

    def times(self,k):
        return Length(k*self.a,k*self.b)

    def __lt__(self,other):
        x,y = self.a-other.a,self.b-other.b
        if x>=0 and y>=0:
            return False
        if x<=0 and y<=0:
            return True
        return x*x<2*y*y if x>0 else x*x>2*y*y

    def decimal(self):
        return D(self.a)+D(self.b)*SQRT2


def check_ratio(a,b,limit,key):
    # a/b <= p/q iff a*q <= b*p, with b>0.
    require(not b.times(limit.numerator)<a.times(limit.denominator),'ratio',key,limit)


def fmt(d):
    return format(d,'.12f')


def point(value,w,h):
    require(type(value) is list and len(value)==2,'malformed point',value)
    for v in value:
        require(type(v) in (int,D) and 0<=v<=max(w,h) and v==int(v) and int(v)%4==0,
                'non-grid coordinate',value)
    x,y = map(int,value)
    require(x<=w and y<=h,'out-of-bounds point',value)
    return x,y


def distance(a,b):
    dx,dy = abs(a[0]-b[0]),abs(a[1]-b[1])
    require(dx or dy,'zero length',a)
    require(dx==0 or dy==0 or dx==dy,'not an octilinear edge',a,b)
    return Length(0,dx) if dx and dy else Length(dx+dy,0)


def d2(a,b):
    return (a[0]-b[0])**2 + (a[1]-b[1])**2


def point_segment(p,a,b):
    """Exact squared distance as (numerator, positive denominator)."""
    x,y = b[0]-a[0],b[1]-a[1]
    u,v = p[0]-a[0],p[1]-a[1]
    n,t = x*x+y*y,x*u+y*v
    if t<=0:
        return d2(p,a),1
    if t>=n:
        return d2(p,b),1
    return (x*v-y*u)**2,n


def orient(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def intersects(a,b,c,d):
    for i in (0,1):
        if max(a[i],b[i])<min(c[i],d[i]) or max(c[i],d[i])<min(a[i],b[i]):
            return False
    return orient(a,b,c)*orient(a,b,d)<=0 and orient(c,d,a)*orient(c,d,b)<=0


def segment_segment(a,b,c,d):
    if intersects(a,b,c,d):
        return 0,1
    # For disjoint planar segments, at least one endpoint realizes the minimum.
    x,y = point_segment(a,c,d)
    for u,v in (point_segment(b,c,d),point_segment(c,a,b),point_segment(d,a,b)):
        if u*y<x*v:
            x,y = u,v
    return x,y


def bins(a,b,pad=0):
    for i in range((min(a[0],b[0])-pad)//CELL,(max(a[0],b[0])+pad)//CELL+1):
        for j in range((min(a[1],b[1])-pad)//CELL,(max(a[1],b[1])+pad)//CELL+1):
            yield i,j


def nearby(index,a,b,r):
    for cell in bins(a,b,r):
        yield from index.get(cell,())


def clearance(squared,r,what,who,hits):
    n,d = squared
    require(n>=r*r*d,what,who,'distance^2',f'{n}/{d}','minimum',r)
    if n==r*r*d:
        hits[what] += 1


def layer_check(layer,wires,vias,bumps,hits):
    """The expanded bounding boxes contain every possible spacing violation."""
    points,holes,tracks = defaultdict(list),defaultdict(list),defaultdict(list)
    for p in bumps:
        points[(p[0]//CELL,p[1]//CELL)].append(p)
    if layer==0:
        vb,wb,label = 28,26,'C4'
    else:
        vb,wb,label = 20,18,'micro'
    for net,p in vias:
        for other,q in nearby(holes,p,p,12):
            clearance((d2(p,q),1),12,'via-via',(layer+1,net,p,other,q),hits)
        holes[(p[0]//CELL,p[1]//CELL)].append((net,p))
        if points:
            for q in nearby(points,p,p,vb):
                clearance((d2(p,q),1),vb,'via-'+label,(net,p,q),hits)
    for net,pts in wires.items():
        own = pts[0] if layer==0 else pts[-1]
        for a,b in zip(pts,pts[1:]):
            # The obstacle index stores segments, not just the last point
            # pair for each net. Nonconsecutive crossings are included.
            for other,c,d in set(nearby(tracks,a,b,8)):
                if other!=net:
                    clearance(segment_segment(a,b,c,d),8,'wire-wire',(layer+1,net,other,a,b,c,d),hits)
            for cell in bins(a,b):
                tracks[cell].append((net,a,b))
            for other,q in nearby(holes,a,b,10):
                if other!=net:
                    clearance(point_segment(q,a,b),10,'wire-via',(layer+1,net,other,q),hits)
            if points:
                for p in nearby(points,a,b,wb):
                    if p!=own:
                        clearance(point_segment(p,a,b),wb,'wire-'+label,(net,p),hits)


def trace(pts,net,key):
    """Every 4 um lattice node, including interior points, exactly once."""
    visited = {pts[0]}
    last = None
    turns = 0
    length = Length()
    for a,b in zip(pts,pts[1:]):
        length += distance(a,b)
        direction = tuple((v>u)-(v<u) for u,v in zip(a,b))
        turns += int(last is not None and direction!=last)
        last = direction
        steps = max(abs(a[k]-b[k]) for k in (0,1))//4
        for j in range(1,steps+1):
            p = (a[0]+4*j*direction[0],a[1]+4*j*direction[1])
            require(p not in visited,'revisited grid node',net,key,p)
            visited.add(p)
    return length,turns


def density(sites,candidates):
    xs,ys = sorted({x for x,y in candidates}),sorted({y for x,y in candidates})
    require(len(xs)*len(ys)==len(candidates) and min(len(xs),len(ys))>=3,'irregular C4 lattice')
    for axis in (xs,ys):
        require(all(b-a==152 for a,b in zip(axis,axis[1:])),'C4 pitch')
    peak = 0
    for i in range(len(xs)-2):
        for j in range(len(ys)-2):
            n = sum((x,y) in sites for x in xs[i:i+3] for y in ys[j:j+3])
            require(n<=6,'C4 density',xs[i],ys[j],n)
            peak = max(n,peak)
    return peak


def polylines(routes,w,h,term,micro,candidates,limits):
    require(isinstance(routes,list) and len(routes)==len(term),'net count')
    wires = [{} for _ in LAYERS]
    vias = [[] for _ in LAYERS]
    lens = [Length() for _ in LAYERS]
    used,groups,hits = set(),defaultdict(list),Counter()
    bends,segments = 0,0
    for row in routes:
        require(isinstance(row,dict) and set(row)=={'netname',*LAYERS},'route keys')
        net = row['netname']
        require(type(net) is str and net in term and net not in wires[0],'unknown/duplicate net',net)
        prev,total = None,Length()
        for j,key in enumerate(LAYERS):
            path = row[key]
            require(type(path) is list and len(path)>=2,'layer needs two or more points',net,key)
            pts = [point(p,w,h) for p in path]
            a,b = pts[0],pts[-1]
            if j==0:
                require(a in candidates and a not in used,'bad C4 assignment',net,a)
                used.add(a)
            else:
                require(a==prev,'layer discontinuity',net,key)
                vias[j-1].append((net,a))
                vias[j].append((net,a))
            wires[j][net] = pts
            length,turns = trace(pts,net,key)
            bends += turns
            segments += len(pts)-1
            total += length
            lens[j] += length
            prev = b
        require(prev==term[net],'wrong micro terminal',net)
        groups[net.split('_')[0]].append(total)
    peak = density(used,candidates)
    for j,data in enumerate(wires):
        layer_check(j,data,vias[j],candidates if j==0 else micro if j==3 else (),hits)
    total = sum(lens,Length())
    for j,key in enumerate(LAYERS):
        if key.upper() in limits:
            check_ratio(lens[j],total,limits[key.upper()],key)
    skew = {}
    for group,items in sorted(groups.items()):
        lo,hi = min(items),max(items)
        if group in limits:
            check_ratio(hi,lo,1+limits[group],group)
        skew[group] = dict(n=len(items),skew=fmt(hi.decimal()/lo.decimal()-1),
                            cap=str(limits[group]) if group in limits else None)
    return dict(nets=len(routes),segments=segments,vias=3*len(routes),bends=bends,
                peak_density=peak,axis_um=total.a,diagonal_component_um=total.b,
                length=fmt(total.decimal()),objective_n=total.a+25*bends,objective_q=total.b//4,
                objective=fmt(total.decimal()+25*bends),m1_fraction=fmt(lens[0].decimal()/total.decimal()),
                m1_limit=str(limits['M1']),groups=skew,
                at_minimum=dict(sorted(hits.items())))


def reference(folder,w,h,term):
    sol = folder/'solution'
    raw = parse((sol/'routing_result.json').read_bytes())
    length,bends = Length(),0
    require(len(raw)==len(term) and {r['netname'] for r in raw}==set(term),'reference net list')
    for row in raw:
        for key in LAYERS:
            pts = [point(p,w,h) for p in row[key]]
            last = None
            for p,q in zip(pts,pts[1:]):
                length += distance(p,q)
                direction = tuple((v>u)-(v<u) for u,v in zip(p,q))
                bends += int(last is not None and direction!=last)
                last = direction
    meta = parse((sol/'summary.json').read_bytes())['metrics']
    value = length.decimal()+25*bends
    require(meta['total_bends']==bends and abs(meta['objective']-value)<D('0.001'),
            'reference objective mismatch')
    return value,D(meta['objective'])


def audit(folder,solution):
    inputs = folder/'problem'
    cfg, = inputs.glob('*.yaml')
    w,h,counts,limits = parameters(cfg)
    term,micro,candidates = {},set(),set()
    with (inputs/'micro_bump.csv').open(encoding='utf-8-sig',newline='') as source:
        for row in csv.DictReader(source):
            p = point([int(row['micro_x']),int(row['micro_y'])],w,h)
            require(p not in micro,'duplicate micro bump',p)
            micro.add(p)
            if row['group']!='dummy':
                name = row['group']+'_'+row['micro_id']
                require(name not in term,'duplicate net in CSV',name)
                term[name] = p
    require(Counter(name.split('_')[0] for name in term)==counts,'YAML/CSV signal counts')
    with (inputs/'C4_candidate.csv').open(encoding='utf-8-sig',newline='') as source:
        for row in csv.DictReader(source):
            p = point([int(row['C4_x']),int(row['C4_y'])],w,h)
            require(p not in candidates,'duplicate C4 candidate',p)
            candidates.add(p)
    raw = solution.read_bytes()
    result = polylines(parse(raw),w,h,term,micro,candidates,limits)
    ref,published = reference(folder,w,h,term)
    obj = Length(result['objective_n'],result['diagonal_component_um']).decimal()
    result.update(reference=fmt(published),reference_recomputed=fmt(ref),
                  score=fmt(100-50*obj/published),score_recomputed_ref=fmt(100-50*obj/ref),
                  sha256=hashlib.sha256(raw).hexdigest())
    return result


def self_test():
    """Synthetic positive and negative checks. Does not write any source file."""
    from copy import deepcopy
    from random import Random
    passed, rejected = [], []
    def ok(label,condition):
        require(condition,'self-test failed',label)
        passed.append(label)
    def bad(label,token,func,*args):
        try:
            func(*args)
        except ValueError as exc:
            require(token in str(exc),'unexpected failure',label,str(exc))
            rejected.append(label)
        else:
            raise ValueError('bad input accepted: '+label)
    # Integer segment tests including an interior intersection at a non-grid point.
    ok('off-grid crossing',segment_segment((0,0),(100,100),(0,100),(100,0))[0]==0)
    ok('collinear overlap',intersects((0,0),(80,0),(40,0),(160,0)))
    ok('touch',intersects((0,0),(12,0),(12,0),(12,80)))
    ok('collinear disjoint',not intersects((0,0),(40,0),(48,0),(160,0)))
    ok('endpoint projection',point_segment((-3,4),(0,0),(64,0))==(25,1))
    n,d = point_segment((40,52),(0,0),(96,96))
    ok('diagonal distance squared',n==72*d)
    for lim in (8,10,12,18,20,26,28):
        hits = Counter()
        clearance(point_segment((36,lim),(0,0),(96,0)),lim,'min','test',hits)
        ok('boundary '+str(lim),hits['min']==1)
        bad('below '+str(lim),'minimum',clearance,
            point_segment((36,lim-1),(0,0),(96,0)),lim,'min','test',hits)
    layer_check(1,{'A':((4,60),(164,60)),'B':((40,68),(140,68))},[],(),Counter())
    ok('8 across bin boundary',True)
    bad('parallel 4 across bin boundary','wire-wire',layer_check,1,
        {'A':((4,60),(164,60)),'B':((40,64),(140,64))},[],(),Counter())
    bad('cross away from endpoints','wire-wire',layer_check,1,
        {'A':((0,0),(100,100)),'B':((0,100),(100,0))},[],(),Counter())
    bad('foreign via near middle','wire-via',layer_check,1,
        {'A':((4,60),(164,60))},[('B',(76,68))],(),Counter())
    bad('own shared vias','via-via',layer_check,1,{},[('A',(4,60)),('A',(4,68))],(),Counter())
    bad('dummy C4 near wire','wire-C4',layer_check,0,{'A':((0,0),(152,0))},[],[(0,0),(152,0)],Counter())
    bad('dummy micro near wire','wire-micro',layer_check,3,{'A':((0,0),(96,0))},[],[(48,0),(96,0)],Counter())
    # Integer arithmetic comparisons. First fraction approximates sqrt(2) from below.
    ok('near irrational comparison',Length(1393,0)<Length(0,985)<Length(1394,0))
    check_ratio(Length(12,12),Length(60,60),Fraction(1,5),'m1')
    ok('exact layer ratio',True)
    bad('layer ratio over limit','ratio',check_ratio,Length(12,13),Length(60,60),Fraction(1,5),'m1')
    check_ratio(Length(120,24),Length(100,20),Fraction(6,5),'group')
    ok('exact skew ratio',True)
    bad('skew over limit','ratio',check_ratio,Length(120,25),Length(100,20),Fraction(6,5),'group')
    candidates = {(x,y) for x in (0,152,304) for y in (0,152,304)}
    ok('density 6',density(set(sorted(candidates)[:6]),candidates)==6)
    bad('density 7','density',density,set(sorted(candidates)[:7]),candidates)
    def route(name,x):
        pts = [[x,y] for y in (0,28,40,120,144)]
        return dict(netname=name,**{key:[pts[j].copy(),pts[j+1].copy()] for j,key in enumerate(LAYERS)})
    rows = [route('G1_0001',0),route('G1_0002',152)]
    terms = {r['netname']:tuple(r['m4'][1]) for r in rows}
    def run(data):
        return polylines(data,304,304,terms,set(terms.values()),candidates,
                        {'M1':Fraction(1,5),'G1':Fraction(1,5)})
    metrics = run(rows)
    ok('complete legal fixture',metrics['axis_um']==288 and metrics['at_minimum']['via-via']==2)
    subdivided = deepcopy(rows)
    subdivided[0]['m1'].insert(1,[0,12])
    report = run(subdivided)
    ok('collinear subdivision',report['segments']==9 and not report['bends'] and report['objective_n']==288)
    bent = deepcopy(rows)
    bent[0]['m3'] = [[0,40],[12,52],[12,108],[0,120]]
    report = run(bent)
    ok('two-turn objective',report['bends']==2 and report['objective_n']==314 and report['objective_q']==6)
    bad('late wire crossing','wire-wire',layer_check,1,
        {'A':((4,32),(4,88),(124,88)),'B':((40,12),(64,12),(64,120))},[],(),Counter())
    bad('late via clearance','wire-via',layer_check,1,
        {'A':((4,32),(4,88),(124,88))},[('B',(92,96))],(),Counter())
    bad('later dummy C4','wire-C4',layer_check,0,
        {'A':((0,0),(0,60),(100,60))},[],[(0,0),(96,56)],Counter())
    bad('missing net','net count',run,rows[:1])
    bad('duplicate net','duplicate net',run,[rows[0],rows[0]])
    bad('duplicate keys','duplicate JSON',parse,b'{"m1": [], "m1": []}')
    bad('boolean coordinate','non-grid',point,[True,0],304,304)
    bad('fractional coordinate','non-grid',point,[D('4.0000000000000000001'),0],304,304)
    bad('out-of-bounds coordinate','out-of-bounds',point,[304,0],300,304)
    bad('wrong segment direction','octilinear',distance,(0,0),(4,8))
    for label,token,key,p in [
        ('illegal C4','bad C4','m1',[[4,0],[0,28]]),
        ('duplicate C4','bad C4','m1',[[0,0],[0,28]]),
        ('zero length','zero length','m1',[[0,0],[0,0]]),
        ('short point list','needs two','m1',[[0,0]]),
        ('immediate backtrack','revisited','m1',[[0,0],[0,16],[0,8],[0,28]]),
        ('interior revisit','revisited','m3',[[0,40],[16,40],[16,64],[8,64],[8,32],[0,32],[0,120]]),
        ('discontinuity','discontinuity','m2',[[0,32],[0,40]]),
        ('wrong micro','wrong micro','m4',[[0,120],[0,148]])]:
        corrupt = deepcopy(rows)
        corrupt[1 if label=='duplicate C4' else 0][key] = p
        bad(label,token,run,corrupt)
    for label,token,k,y in [('own via-C4','via-C4',0,24),('own via-micro','via-micro',2,128),
                            ('same-net via spacing','via-via',1,36),('global M1 excess','ratio m1',0,32),
                            ('group skew','ratio G1',1,168)]:
        corrupt = deepcopy(rows)
        corrupt[0][LAYERS[k]][1] = corrupt[0][LAYERS[k+1]][0] = [0,y]
        if k==0 and y==32:
            corrupt[0]['m2'][1] = corrupt[0]['m3'][0] = [0,44]
        bad(label,token,run,corrupt)
    # Compare broad-phase culling against a brute-force independent pair loop.
    rng = Random(2027)
    for _ in range(100):
        pt = lambda: (4*rng.randrange(50),4*rng.randrange(50))
        a,b,c,d = pt(),pt(),pt(),pt()
        n,den = segment_segment(a,b,c,d)
        if n<=64*den:
            require(set(bins(a,b,8)).intersection(bins(c,d)),'spatial hash missed segment')
    ok('spatial hash 100 pairs',True)
    return dict(valid_cases=passed,rejected_cases=rejected,total=len(passed)+len(rejected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?')
    parser.add_argument('--input-root',type=Path,help='explicit path to ASK_competition')
    parser.add_argument('--report',type=Path,help='write JSON statistics and source digests')
    parser.add_argument('--self-test',action='store_true',help='run boundary and corruption tests')
    args = parser.parse_args()
    if args.folder is None and not args.self_test:
        parser.error('supply a route folder or --self-test')
    result = dict(validator='integer, full octilinear paths on each of four layers',cases={})
    failed = 0
    if args.self_test:
        tests = result['self_test'] = self_test()
        print('PASS self-tests',tests['total'],'including',len(tests['rejected_cases']),'intentional failures')
    if args.folder is not None:
        root = args.input_root
        if root is None:
            root, = BASE.glob('*/ASK_competition')
        total,alt = D(0),D(0)
        for tier,weight in WEIGHTS.items():
            for i in range(1,4):
                name = f'{tier}_{i}'
                try:
                    row = audit(root/tier/('instance_'+name),args.folder/(name+'.json'))
                    print(f"PASS {name:10} {row['nets']:3} nets  {row['objective_n']}+{row['diagonal_component_um']}*sqrt(2)  bends {row['bends']}"
                          f"  M1 {row['m1_fraction']}  score {row['score']}",flush=True)
                    total += weight*D(row['score'])/3
                    alt += weight*D(row['score_recomputed_ref'])/3
                    row['valid'] = True
                except (ValueError,KeyError,TypeError,ArithmeticError,OSError) as exc:
                    row = dict(valid=False,error=str(exc),score='0')
                    print('FAIL',name,exc,flush=True)
                    failed += 1
                result['cases'][name] = row
        result.update(weighted_score=fmt(total),weighted_score_recomputed_ref=fmt(alt),failed=failed)
        print('Weighted score',fmt(total),'independently recomputed baseline',fmt(alt),'failed',failed)
    if args.report:
        require(args.report.resolve().is_relative_to(BASE/'rdl_v17'),'report must stay under V17')
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return int(bool(failed))


if __name__=='__main__':
    sys.exit(main())

