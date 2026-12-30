"""Geometry unit tests, offline."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parser23 import geometry,check

class Geometry(unittest.TestCase):
    def test_geometry(self):
        vias=' '.join('(via (at %d %d) (size 1))'%(x,y) for x in range(5) for y in range(6))
        board='(kicad_pcb (gr_text "(via (at 10000 10000))") '+vias+' (segment (start 1 1) (end 3 2)))'
        r=geometry('test.kicad_pcb',board.encode())
        self.assertEqual(r['bbox'],[0,0,4,5])
        self.assertEqual(r['n_unique'],30)
        self.assertEqual(r['method'],'via_centres_mm')
    def test_segment_fallback(self):
        text='(kicad_pcb '+' '.join('(segment (start %d %d) (end %d %d))'%(x,y,x+1,y+1)
            for x in range(4) for y in range(4))+')'
        r=geometry('x.kicad_pcb',text.encode())
        self.assertEqual(r['n_unique'],23)
        self.assertEqual(r['method'],'segment_endpoints_mm')
    def test_reject(self):
        for points in [[(0,0)]*20,[(x,0)for x in range(21)],[(x,x*float('inf')) for x in range(21)]]:
            with self.assertRaises(ValueError):check(points)
        with self.assertRaises(ValueError):geometry('x.kicad_pcb',b'(kicad_pcb (via (at 10 10)))')
    def test_subsampling(self):
        pts=[(x,x%31) for x in range(1200)]
        self.assertEqual(check(pts),check(pts[::-1]))
        self.assertEqual(len(check(pts)['points']),1000)
if __name__=='__main__':unittest.main()
