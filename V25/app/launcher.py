"""One process per portable run. The CLI runs locally after setup."""
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parent
HOME = APP.parent
sys.path[:0] = [str(APP),str(APP/'engine')]
threads = max(1,min(6, (os.cpu_count() or 4)//2))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = str(threads)
os.environ.update(TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
BOARDS = json.loads((APP/'boards.json').read_bytes())
MODES = {'both':'GNN + Qwen3-8B','gnn':'GNN + C4 변경 허용','qwen':'규칙 순위 + Qwen3-8B',
         'rule':'규칙 순위 + C4 변경 허용','fixedB':'규칙 순위 + C4 고정'}

def check():
    lines=(HOME/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    bad=[]
    print('공유본의 파일을 검사합니다. 별도 설치한 Qwen 원본은 제외합니다.')
    for num,line in enumerate(lines,1):
        want,name=line.split('  ',1)
        path=(HOME/name).resolve()
        if not path.is_relative_to(HOME):raise ValueError('검사 목록 경로 오류')
        try:
            if num%500==0 or path.stat().st_size>10**9:
                print(f'{num:,} / {len(lines):,}   {name}',flush=True)
            with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=want:bad.append(name)
        except OSError:bad.append(name)
    if bad:
        print(*bad,sep='\n')
        raise ValueError(f'{len(bad)}개가 누락되거나 변경됐습니다. 다른 폴더에 다시 압축을 풀어 주세요.')
    print(f'검사 통과  ·  {len(lines):,}개 파일 일치')

def open_file(file):
    try:os.startfile(str(file))
    except OSError:print('직접 열어 주세요.',file)

def run(k,mode,step,show=True):
    import live25
    from inference import infer
    if not __debug__:raise RuntimeError('검증을 위해 Python 최적화 옵션을 꺼 주세요.')
    if k not in BOARDS or mode not in MODES or step not in ('1','2','3'):
        raise ValueError('문제 ID, 모드, 학습 회차를 확인하세요.')
    if mode in ('both', 'qwen'):
        from prepare import model_folder
        model_folder()
    meta = BOARDS[k]
    print(f'\n{k}  ·  {meta["alias"]}  ·  전선 {meta["n"]}개  ·  {MODES[mode]}  ·  {step}차')
    if step=='3' and meta['split']=='test':
        print('이전 41개 문제는 3차 학습에 사용됐습니다. 일반화 평가에는 f000~f014를 사용하세요.')
    start = time.perf_counter()
    name = f'{k}_{mode}_r{step}_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder = HOME/'runs'/name
    folder.mkdir(parents=True,exist_ok=False)
    print('저장 위치',folder)
    print('\n[1/3] 초기 배선 검산과 영역 6곳 계산',flush=True)
    live25.init(k,folder)
    print('\n[2/3] 개선 영역과 행동 결정',flush=True)
    if mode in ('both','qwen'):print('Qwen 본체를 CPU로 읽습니다. 전원 연결을 권장합니다.',flush=True)
    infer(k,folder,mode,step)
    print('\n[3/3] 물리 재배선, HiGHS 경로 재조합 및 이중 검산',flush=True)
    live25.execute(k,folder)
    summary = json.loads((folder/'summary.json').read_bytes())
    info = dict(elapsed_s=time.perf_counter()-start,threads=threads,board=k,mode=mode,round=step,
                input='saved verified anchor and V24 incumbent',verification='geometry + integer audit passed')
    (folder/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print('\n검산 통과  ·  비용은 낮을수록 좋습니다.')
    for key,label in [('anchor','초기 복구'),('v24','V24 저장 해'),('primary','V25 국소 탐색'),('combined','V25 결합 해')]:
        print(f'{label}    {summary[key]:,.4f}')
    print(f"V24 대비 절감액    {summary['v24']-summary['combined']:,.4f}    /    소요 {info['elapsed_s']:.1f}초")
    from view import render
    page=render(folder)
    print('결과 화면',page)
    if show:open_file(page)

def main():
    print('RDL  V25    |    Windows x64    |    Offline CPU\n')
    parser=argparse.ArgumentParser(description='RDL V25')
    parser.add_argument('board',nargs='?')
    parser.add_argument('mode',nargs='?',default='gnn',choices=MODES)
    parser.add_argument('round',nargs='?',default='3',choices=['1','2','3'])
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--list',action='store_true')
    a=parser.parse_args()
    if a.verify:return check()
    if a.list:return print(*BOARDS.keys())
    if a.board:return run(a.board.lower(),a.mode,a.round,not a.no_open)
    print('  1   전체 모델 실행   f007 · 3차 GNN + Qwen3-8B · 본체 설치 필요')
    print('  2   문제, 모델, 학습 회차 직접 선택')
    print('  3   빠른 실행        f007 · 3차 GNN · 기본값')
    print('  4   이전 실험 보고서 열기 (새 계산 없음)')
    print('  0   종료')
    choice=input('\n번호 입력 후 Enter [3]  ').strip() or '3'
    if choice=='0':return
    if choice=='4':return open_file(HOME/'reference/report.html')
    if choice in ('1','3'):return run('f007','both' if choice=='1' else 'gnn','3',not a.no_open)
    if choice!='2':raise ValueError('0~4 중 하나를 선택하세요.')
    print('신규 15개   ',*(k for k in BOARDS if k[0]=='f'))
    print('기존 41개   ',*(k for k in BOARDS if k[0]!='f'))
    k=input('문제 ID [f007]  ').strip().lower() or 'f007'
    for i,(key,label) in enumerate(MODES.items(),1):print(i,key,label)
    cmd=input('모드 번호 [1]  ').strip() or '1'
    if cmd not in ('1','2','3','4','5'):raise ValueError('모드 번호가 잘못됐습니다.')
    step=input('학습 회차 1~3 [3]  ').strip() or '3'
    run(k,list(MODES)[int(cmd)-1],step,not a.no_open)

def cli():
    try:main()
    except KeyboardInterrupt:
        print('실행을 중단했습니다.')
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        print('\n실행에 실패했습니다. 전체 압축 해제 여부와 python team.py --verify 결과를 확인하세요.')
        sys.exit(1)
