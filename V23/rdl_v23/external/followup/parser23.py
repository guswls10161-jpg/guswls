"""Data-only extraction. No external file in this module is parsed as program text."""
from __future__ import annotations
from pathlib import Path
import math, re, hashlib, json

D=r'([-+]?[0-9]+(?:\.[0-9]+)?)'
VIAS=re.compile(r'\(via\s+(?:[a-z]+\s+)?\(at\s+'+D+r'\s+'+D+r'\s*\)')
SEG=re.compile(r'\(segment\s+\(start\s+'+D+r'\s+'+D+r'\s*\)\s*\(end\s+'+D+r'\s+'+D+r'\s*\)')
PERCENT=re.compile(r':\s*%'+D+r'\s+%'+D+r'\s*$',re.M)
PLACED=re.compile(r'\+\s+(?:FIXED|PLACED)\s*\(\s*'+D+r'\s+'+D+r'\s*\)',re.I)

def check(pts):
    points=sorted(set((float(x),float(y)) for x,y in pts))
    if len(points)<20:raise ValueError('fewer than 20 unique points')
    if not all(math.isfinite(v) for pt in points for v in pt):raise ValueError('non-finite values')
    xr,yr=zip(*points)
    x,y,w,h=min(xr),min(yr),max(xr)-min(xr),max(yr)-min(yr)
    if min(w,h)<=0 or min(len(set(xr)),len(set(yr)))<3:raise ValueError('degenerate shape')
    normalized=[(round((u-x)/w,8),round((v-y)/h,8)) for u,v in points]
    if not all(0<=a<=1 and 0<=b<=1 for a,b in normalized):raise ValueError('invalid point')
    allpoints=sorted(set(normalized))
    if len(allpoints)<20:raise ValueError('normalized shape too small')
    chosen=sorted(sorted(allpoints,key=lambda p:hashlib.sha256(str(p).encode('utf8')).digest())[:1000])
    cells=len({(min(7,int(a*8)),min(7,int(b*8))) for a,b in chosen})
    if cells<5:raise ValueError('insufficient spatial variation')
    return dict(points=[list(p) for p in chosen],bbox=[x,y,x+w,y+h],n_raw=len(pts),n_unique=len(points),
        cells8=cells,points_sha256=hashlib.sha256(json.dumps(chosen,separators=(',',':')).encode()).hexdigest())

def geometry(name,raw):
    s=raw.decode('utf-8-sig').strip()
    if name.lower().endswith('.kicad_pcb'):
        if not s.startswith('(kicad_pcb') or not s.endswith(')'):
            raise ValueError('not a KiCad board')
        # Ignore quoted strings, including rendered text, and all pad-local coordinates.
        s=re.sub(r'"(?:[^"\\]|\\.)*"','""',s)
        vias=VIAS.findall(s)
        seg=SEG.findall(s)
        endpoints=[]
        for x,y,u,v in seg:endpoints.extend([(x,y),(u,v)])
        info=dict(vias=len(vias),segments=len(seg))
        if not seg:raise ValueError('no explicit routed copper segments')
        try:return dict(**check(vias),**info,method='via_centres_mm')
        except ValueError:return dict(**check(endpoints),**info,method='segment_endpoints_mm')
    if name.lower().endswith(('.def','.defok')):
        chunk=re.search(r'\bPINS\s+\d+\s*;(.*?)END\s+PINS\b',s,re.I|re.S)
        if not chunk:raise ValueError('missing DEF pin section')
        return dict(**check(PLACED.findall(chunk[1])),method='DEF_pin_locations')
    if name.lower().endswith('.nets'):
        if not re.search(r'NumNets\s*:\s*\d+',s):raise ValueError('unsupported net header')
        return dict(**check(PERCENT.findall(s)),method='pin_offsets_percent')
    raise ValueError('unsupported file extension')
