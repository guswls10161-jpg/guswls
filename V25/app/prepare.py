"""Local build and rule-derived C4 lattice for the shared synthetic boards."""
from pathlib import Path
import csv, hashlib, json, os, subprocess, sys, tempfile

APP = Path(__file__).resolve().parent
HOME = APP.parent
BASE = HOME / 'weights' / 'Qwen3-8B'


def model_folder():
    base = Path(os.environ.get('RDL_QWEN_BASE') or BASE).expanduser().resolve()
    items = json.loads((HOME / 'weights/base_manifest.json').read_bytes())['files']
    for name, spec in items.items():
        if not (base / name).is_file() or (base / name).stat().st_size != spec['bytes']:
            raise FileNotFoundError(f'{name} 파일이 없거나 크기가 다릅니다. python setup_qwen.py 를 실행하세요.')
    return base


def make_grid(case):
    import yaml
    folder = case / 'problem'
    spec = yaml.safe_load((folder / 'rules.yaml').read_text(encoding='utf8'))
    h, w = spec['layout']['H'], spec['layout']['W']
    step = spec['spec']['sc']['C4']
    # Coordinate order is part of candidate tie breaking. Both validators read the same lattice.
    with tempfile.NamedTemporaryFile('w', newline='', dir=folder, delete=False, encoding='ascii') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['candidate_id', 'C4_x', 'C4_y'])
        pts = ((x,y) for y in range(h,-1,-step) for x in range(0,w+1,step))
        writer.writerows((i,x,y) for i,(x,y) in enumerate(pts))
    Path(f.name).replace(folder / 'C4_candidate.csv')


def probe_library():
    inputs = [APP/'engine/probe25.c', APP/'solver/flex/flex.c', APP/'solver/routing/rays15.c']
    key = hashlib.sha256(b''.join(p.read_bytes() for p in inputs)).hexdigest()[:16]
    build = HOME / '.build'
    build.mkdir(exist_ok=True)
    target = build / ('probe_' + key + ('.dll' if os.name=='nt' else '.so'))
    if not target.is_file():
        print('C 배선기 최초 빌드 중입니다. 몇 분 걸릴 수 있습니다.',flush=True)
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            lib = Path(tmp) / target.name
            compiler = [sys.executable,'-B','-m','ziglang','cc'] if os.name=='nt' else ['cc','-fPIC']
            subprocess.run(compiler+['-O3','-shared',str(inputs[0]),'-o',str(lib)],check=True,cwd=tmp)
            if not target.exists():
                lib.replace(target)
    return target
