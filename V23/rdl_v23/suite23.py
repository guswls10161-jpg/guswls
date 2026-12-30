from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pipeline23 import task,H,fitting
import json
def verify():
    for tag,params in [
        ('metrics',['metrics23.py','routing_public','routing_test','controls','official','fresh','transfer','scale']),
        ('cuts',['hem/inspect23.py']),('checkcuts',['hem/inspect23.py','--check']),
        ('checkheld',['qwen/heldrace23.py','--verify']),
        ('checkgeo',['verify23.py','geometry']),
        ('publicproof',['verify23.py','controls','official']),
        ('proofs',['verify23.py','fresha','freshb','freshc','transfer','scale']),
        ('export',['verify23.py','export'])]:
        task(tag,params)
def run():
    if len(sys.argv)>1 and sys.argv[1]=='verify':
        verify()
        return
    if not (H/'models/locked23.json').exists():fitting()
    for phase in ('public','test','scale','transfer'):
        for k in json.loads((H/f'lists/{phase}.json').read_bytes()):
            assert (H/'corpus'/k/('controls.json' if phase=='public' else 'result.json')).is_file(),k
    for tag,params in [
        ('official',['evaluate23.py','official']),
        ('publicresults',['metrics23.py','official']),
        ('fresh',['evaluate23.py','test']),
        ('transfer',['transfer23.py','panel']),
        ('scale',['scale23.py','panel']),
        ('held',['qwen/heldrace23.py','--run'])]:
        task(tag,params)
    verify()
if __name__=='__main__': run()
