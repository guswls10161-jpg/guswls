"""V24 supplementary fixed-C4 length relaxation, with independent path checks."""
import ctypes as ct
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
V17=LAB/'solver'
D=np.sqrt(32.)
@lru_cache(None)
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def _board(root,b):
    rules=_load('_flex24_rules',LAB/'research/verify.py')
    case=rules.Case(root,False)
    w,h=case.width//4,case.height//4
    grid=np.zeros((4,h+19,w+19,2),np.uint16)
    for layer,pts,rv,rw in [(0,case.c4,28,26),(3,case.micro,20,18)]:
        x,y=(np.asarray(pts)//4+9).T
        for dx in range(-rv//4,rv//4+1):
            for dy in range(-rv//4,rv//4+1):
                dist=16*(dx*dx+dy*dy)
                if dist<rv*rv:grid[layer,y+dy,x+dx,1]=32768
                if dist<rw*rw:grid[layer,y+dy,x+dx,0]=32768
    return rules,case,grid

def _pack(names,out):
    net=[]
    for i,name in enumerate(names):
        z=(out[i,:12]*4).reshape(6,2).tolist()
        layers={f'm{j+1}':[z[j],z[j+1]] for j in range(4)}
        if out[i,12]>=0:layers['m'+str(1+out[i,12])].insert(1,z[5])
        net.append(dict(netname=name,**layers))
    return net

