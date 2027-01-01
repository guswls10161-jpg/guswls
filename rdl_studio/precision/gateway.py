"""Run the exact solver first. Only a missing witness opens a repair job."""
from pathlib import Path
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid

import routing
from routing.input_validation import require
from .audit_cli import (BOARDS, WORKER, digest, highest_cheaper_tick, input_hashes, instance,
                        read, sha, verify_packet)


LOG = logging.getLogger("studio.precision")
PRIMARY = Path(__file__).with_name("route_worker.py")
DEFAULT_TIMEOUT = 1200


def profile(case):
    """Select one of the training folds for cut ordering, never a solution.

    Generated ASK data includes a generation seed. The published third large
    panel uses the fifth generation seed. Later seeds use the third fold.
    Neither a filename nor a fingerprint changes which files are solved.
    """
    n = len(case.term)
    size = 'small' if n < 300 else 'medium' if n < 750 else 'large'
    gen = case.cfg.get('generator')
    seed = gen.get('seed') if isinstance(gen,dict) else None
    fold = min(3,max(1,seed)) if type(seed) is int else 1
    return f"{size}_{fold}"


def supported(case):
    # This lower-bound formulation needs a complete, regular C4 lattice.
    xs,ys = (sorted(set(a)) for a in zip(*case.c4))
    return (0 < len(case.sigma) <= 12 and len(xs)*len(ys) == len(case.c4) and
            all(len(z) >= 3 and 0 <= z[0] < 152 and 0 <= end-z[-1] < 152 and
                all(v-u == 152 for u,v in zip(z,z[1:]))
                for z,end in ((xs,case.width),(ys,case.height))))


def _write(path, data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def _run(job,board,step):
    env = {k:v for k,v in os.environ.items() if k.upper() in {
        "PATH","SYSTEMROOT","WINDIR","TEMP","TMP","USERPROFILE","APPDATA","LOCALAPPDATA"}}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    args = [str(PRIMARY),board] if step=='repair' else [str(WORKER),step,str(job),board]
    cmd = [sys.executable,'-B','-s','-X','utf8','-u',*args]
    start = time.monotonic()
    with (job/(step+'.log')).open('xb') as stream:
        p = subprocess.run(cmd, cwd=job, env=env, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, timeout={'repair':300,'recover':420}.get(step, DEFAULT_TIMEOUT),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if p.returncode:
        raise RuntimeError(f'{step} failed with status {p.returncode} in {job.name}')
    return time.monotonic()-start


def _bind(job,board,inputs,case,selected,stats):
    pair,audit,metric,prefix,physical = verify_packet(job/'public',board,inputs)
    require(pair==list(stats['objective_pair']),"증명 결과와 실제 배선의 비용이 다릅니다.")
    require(audit['raw_lb'] > highest_cheaper_tick(pair),"더 싼 목적함수 값을 배제하지 못했습니다.")
    return dict(verified=True,archived=False,source="원본 정밀 배선 · 분기 하한 생성 및 독립 재검산",
                board=board, signature=case.signature, input_sha=digest(inputs,sort=True),
                route_sha=digest(selected), audit_sha=metric['audit_sha'],
                replay_sha=sha(job/'public/fixed'/board/'replay.json'), witness_sha=metric['route_sha'],
                objective=stats['objective'], lower_bound=stats['objective'], gap=0,
                exact_pair=pair, unresolved=0, proof_lp=metric['proof_lp'],children=metric['children'],
                cuts=metric['proof_cuts'],prefix_lp=prefix['lp'],prefix_nodes=prefix['mip'],
                search_seconds=prefix['prefix_s']+physical['physical_s']+metric['proof_s'])


def solve(path, progress=lambda s: None, *, jobdir=None, board=None, strict=False, diagnose=None):
    """Only a fresh exact packet can grant a proof. Recovery never inherits it."""
    if not __debug__:
        raise RuntimeError("Python -O disables the integer verifier")
    start=time.monotonic()
    path=Path(path).resolve()
    case=routing.load_case(path)
    if not supported(case):
        if strict:
            raise ValueError('Full regular ASK C4 lattice and supported groups required')
        return None
    board=board or profile(case)
    require(board in BOARDS, "잘못된 계산 프로필입니다.")
    job=Path(jobdir).resolve() if jobdir else path.parent/('proof_'+uuid.uuid4().hex[:12])
    job.mkdir(parents=True,exist_ok=False)
    problem=instance(job/'data/ASK_competition',board)/'problem'
    problem.mkdir(parents=True)
    config,=[f for f in path.iterdir() if f.suffix.lower() in ('.yaml','.yml')]
    for source in (config,path/'micro_bump.csv',path/'C4_candidate.csv'):
        dest=problem/(f'input_{board}.yaml' if source==config else source.name)
        shutil.copyfile(source,dest)
        require(sha(source)==sha(dest),"입력 파일 복사가 일치하지 않습니다.")
    inputs=input_hashes(problem,board)
    require(routing.load_case(problem).signature==case.signature,"기판 입력이 변경됐습니다.")
    timings, failures, steps = {}, [], []
    proof = None
    report = None
    raw = job/'public/raw'/board
    calls = 0
    selected = 'mathematical'
    missing = []
    resume = None
    repair_failures = {}
    issue = None
    progress("전선 길이 구간 탐색 · C4 정밀 배정 및 물리 배선 중")
    t0=time.monotonic()
    try:
        timings['raw']=_run(job,board,'raw')
    except (RuntimeError,subprocess.TimeoutExpired) as exc:
        if strict:
            raise
        timings['raw']=time.monotonic()-t0
        issue = 'timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'raw'
    if issue is None:
        routes=read(raw/'route.json')
        stats=routing.audit(problem,routes)
        physical=read(raw/'physical.json')
        calls=physical['wire_calls']
        assignment=dict(source='fresh_prefix', digest=read(raw/'prefix.json')['plan_sha'])
        steps.append(dict(label='정밀 배선', status='검산 통과', valid=True, calls=calls,
                          seconds=timings['raw'], objective=stats['objective']))
        try:
            progress("정수계획 분기 탐색 · 더 저렴한 배선이 가능한지 증명 중")
            timings['prove']=_run(job,board,'prove')
            progress("독립 프로세스에서 비용 · 제약 · 전체 분기 하한 재검산 중")
            timings['replay']=_run(job,board,'replay')
            proof=_bind(job,board,inputs,case,routes,stats)
        except (RuntimeError,ValueError,KeyError,OSError,subprocess.TimeoutExpired):
            if strict:
                raise
            failures.append('proof')
            LOG.exception("Global proof unavailable for %s",job.name)
        steps.append(dict(label='전역 하한 독립 검증',status='최적성 확인' if proof else '증명 보류',
                          seconds=timings.get('prove',0)+timings.get('replay',0)))
    else:
        # Evidence ties each diagnosis to this job's own assignment.
        plan=raw/'plan_0.json'
        hits=[]
        if (job/'motif.json').is_file() and plan.is_file():
            evidence=read(job/'motif.json')
            require(evidence['plan_sha256']==sha(plan),"단자 배정과 충돌 증거가 일치하지 않습니다.")
            hits=evidence['hits']
        if (job/'raw_failure.json').is_file():
            failure=read(job/'raw_failure.json')
            require(failure['raw_inputs']==inputs and failure['plan_sha256']==sha(plan),
                    "배선 실패 기록의 입력이 다릅니다.")
            calls=int(failure['calls'])
        kind='missing_plan' if not plan.is_file() else 'triple' if hits else 'physical'
        failures.append(kind)
        label={'missing_plan':'초기 단자 배정 미완성', 'triple':'고정 목표에서 세 전선 동시 연결 불가',
               'physical':'목표 배선 미완성'}[kind]
        if issue=='timeout':
            label+=' · 시간 제한'
        progress(label+' · 원인 분석 중')
        reason=label
        if hits:
            names=list(case.term)
            reason+=' · '+', '.join(names[i] for i in hits[0]['outside_to_inside'])
        steps.append(dict(label='정밀 배선',status=label,reason=reason,valid=False,
                          calls=calls, seconds=timings['raw']))
        if diagnose:
            try:
                report=diagnose(problem,dict(failure=kind,valid=False,objective=None,
                    missing=[],routes=[],details=dict(triple=hits, signature=case.signature, timeout=(issue=="timeout"), raw_calls=calls)))
                steps.append(dict(label='실패 원인 분석',status='검사 제안',reason=report['message']))
            except Exception:
                report=None
                LOG.exception("Analysis fallback %s",job.name)
        progress({'missing_plan':'제한된 길이 구간부터 C4 후보를 보충해 재배정 중',
                  'triple':'충돌 전선의 단자를 교환해 목표 비용 재검사 중',
                  'physical':'기존 배정을 보존하고 복구 범위 확인 중'}[kind])
        timings['recover']=_run(job,board,'recover')
        rec=read(job/'recovery.json')
        require(rec.get('proof_eligible') is False,"복구 해에는 전역 증명을 연결할 수 없습니다.")
        calls+=int(rec.get('calls',0))
        assignment=rec['details'].get('assignment',{})
        selected=rec['mode']
        if selected!='existing':
            steps.append(dict(label='국소 단자 교환' if selected=='triplet_swap' else '대체 단자 배정',
                              status='검산 통과' if rec['valid'] else '배정 완료' if rec.get('plan') else '배정 실패',
                              seconds=timings['recover'], valid=rec['valid'], objective=rec.get('objective')))
        if rec['valid']:
            routes=rec['routes']
            stats=routing.audit(problem,routes)
            require(stats['objective_pair']==rec['objective_pair'],"복구 비용 재검산 실패")
        elif rec.get('plan'):
            progress('복구 배선 · 고정 단자에서 경로 재조합 및 혼잡 완화 중')
            timings['repair']=_run(job,board,'repair')
            rebuilt=routing.validate_result(problem,read(job/'repair.json'),mode='priority')
            assignment=rebuilt['details']['assignment']
            require(assignment['digest']==rec['details']['assignment']['digest'],
                    '복구 대상 단자 배정이 다릅니다.')
            calls+=rebuilt['calls']
            routes,missing=rebuilt['routes'],rebuilt['missing']
            resume=rebuilt['details'].get('resume_plan')
            repair_failures=rebuilt['details'].get('trial_failures',{})
            selected='repair'
            stats={k:rebuilt[k] for k in ('valid','objective','length','bends','checks')}
            steps.append(dict(label='고정 단자 경로 복구',status='검산 통과' if rebuilt['valid'] else '미완성',
                              seconds=timings['repair'],valid=rebuilt['valid'],calls=rebuilt['calls'],
                              objective=rebuilt['objective'],missing=len(missing)))
        else:
            raise RuntimeError("대체 단자 배정을 찾지 못했습니다.")
    require(routing.load_case(path).signature==case.signature and input_hashes(problem,board)==inputs,
            '계산 중 원본 입력이 변경되었습니다.')
    if stats['valid']:
        stats=routing.audit(path,routes)
    details=dict(pipeline='verification_recovery', assignment=assignment,
                 mathematical=stats['objective'] if selected=='mathematical' else None,
                 chosen=selected,timings=timings,failures=failures, steps=steps, report=report,
                 evidence=job.name,signature=case.signature,seed=151)
    if resume:
        details['resume_plan']=resume
        details['trial_failures']=repair_failures
    result=dict(**stats,proof=proof,mode='precision',focus=[],routes=routes,missing=missing,
                calls=calls,seconds=time.monotonic()-start,details=details)
    _write(job/'result.json',result)
    return result
