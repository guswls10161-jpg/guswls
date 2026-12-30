"""Recreate the pinned Win x64 external runtime in this directory only.
Use Python 3.11+ with pip for installation. The separate research interpreter is 3.12.
"""
from __future__ import annotations
import os, sys, hashlib, subprocess, json
from pathlib import Path
from zipfile import ZipFile

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from gemma23 import digest, WEIGHTS, NAME, REV
from catalog23 import load
SX_SHA='66aa12c6f5fa1a76d4be1918c6c1cd296f18a749'
SX_ZIP='b89a0769a82e69aa84ed3c28aaa6eabffbcb697ebbea208447b800f02569273e'

def get(target, url, checksum):
    p=H/target
    if not p.exists():
        stage=p.with_suffix(p.suffix+'.partial')
        subprocess.run(['curl.exe','-LfSs','--retry','4','--connect-timeout','15','--continue-at','-',
                        '--output',str(stage),url],check=True)
        if digest(stage)!=checksum:raise ValueError('Incorrect checksum '+target)
        stage.rename(p)
    elif digest(p)!=checksum:
        raise ValueError('Existing file checksum differs '+target)
    return p

def unpack(p,dest,prefixes=()):
    with ZipFile(p) as z:
        for name in z.namelist():
            if prefixes and not name.startswith(prefixes): continue
            if not (dest/name).resolve().is_relative_to(dest):raise ValueError(name)
            if (dest/name).exists() and not name.endswith('/'):
                with z.open(name) as r:expected=hashlib.file_digest(r,'sha256').hexdigest()
                if digest(dest/name)!=expected:raise ValueError('Refusing to replace '+name)
            else:z.extract(name,dest)

def main():
    os.environ.update(TEMP=str(H),TMP=str(H),PYTHONDONTWRITEBYTECODE='1')
    get('gemma.gguf',f'https://huggingface.co/{NAME}/resolve/{REV}/gemma-4-12b-it-qat-q4_0.gguf',WEIGHTS)
    for a in load(H/'runtime-lock.json'):
        pack=get(a['name'],a['browser_download_url'],a['digest'].split(':')[1])
        unpack(pack,H/'bin')
    p=get('searxng.zip','https://codeload.github.com/searxng/searxng/zip/'+SX_SHA,SX_ZIP)
    unpack(p,H,tuple('searxng-'+SX_SHA+'/'+name for name in ('searx/','LICENSE','requirements.txt')))
    target=H/'sxlib'
    if not target.exists():
        locks=[]
        for row in load(H/'sx_install.json')['install']:
            data=row['metadata']
            checksum=row['download_info']['archive_info']['hashes']['sha256']
            locks.append(data['name']+'=='+data['version']+' --hash=sha256:'+checksum)
        fp=H/'wheels-lock.txt'
        fp.write_text('\n'.join(locks)+'\n',encoding='utf8')
        subprocess.run([sys.executable,'-B','-m','pip','install','--disable-pip-version-check','--no-cache-dir',
            '--only-binary',':all:','--no-compile','--no-deps','--target',str(target),'--python-version','3.12',
            '--platform','win_amd64','--require-hashes','-r',str(fp)],cwd=H,check=True)
    print('Setup complete. Run gemma23.py under the same Python 3.12 as V23 CPU validation.')
if __name__=='__main__':main()
