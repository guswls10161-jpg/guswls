"""Offline unit checks for URL boundaries, parser behavior and policy controls."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import catalog23 as c
import gemma23 as g

class TestExternal(unittest.TestCase):
    def test_queries(self):
        for q in ('RDL routing','chiplet interposer','chiplet 2.5D','반도체 배선','布局 布線','MILP cut selection'):
            self.assertTrue(c.safe_query(q),q)
        for q in ('','cache','http://site.com/rdl','c:/Users/name/chiplet','chiplet; dir','RDL 1234567', 'foo.txt chiplet'):
            self.assertFalse(c.safe_query(q),q)
        for idx,r in enumerate(c.BASE):
            for j,(tool,q) in enumerate(r):
                self.assertIn(tool,c.SLOTS[idx][j]); self.assertTrue(c.safe_query(q))
    def test_metadata_only(self):
        for u in ('https://arbitrary.invalid/path','https://127.0.0.1/','file:///private','https://api.github.com@host/'):
            with self.assertRaises(ValueError):c.pull(u,{})
        self.assertIsNone(c.asset({'url':'https://github.com/u/../secrets'}))
        self.assertIsNone(c.asset({'url':'https://repository.example/owner/name'}))
        self.assertEqual(c.asset({'url':'https://github.com/ABC-DEF/XYZ/blob/main/a.py'}),('tree','ABC-DEF/XYZ'))
    def test_related_identifiers(self):
        data={'data':[{'id':'10.1234/path','attributes':{'titles':[{'title':'paper'}],
            'relatedIdentifiers':[{'relationType':'IsSupplementedBy','relatedIdentifier':'10.1234/data','relatedIdentifierType':'DOI'}]}}]}
        with patch.object(c,'pull',return_value=data):
            r=list(c.lookup('datacite','MILP cut',{}))
        self.assertEqual(r[0]['relations'],[('IsSupplementedBy','10.1234/data')])
        with patch.object(c,'pull',return_value={'data':data['data'][0]}):
            follow=list(c.expand('related',r[0]['doi'],{}))
        self.assertEqual(follow[0]['url'],'https://doi.org/10.1234/data')
    def test_abstract_and_tree(self):
        r=list(c.oa([{'title':'paper','id':'https://openalex.org/W1','abstract_inverted_index':{'cut':[1],'dynamic':[0]}}]))
        self.assertEqual(r[0]['abstract'],'dynamic cut')
        data={'tree':[{'path':'run.py','type':'blob'},{'path':'case1.nets','type':'blob'}],'truncated':False,'sha':'123'}
        with patch.object(c,'pull',return_value=data):
            out=list(c.expand('tree','group/repo',{}))
        self.assertEqual([r['url'] for r in out],['https://github.com/group/repo/blob/123/case1.nets'])
    def test_train_only(self):
        self.assertEqual([p['case'] for p in g.profiles()],list(range(1,9)))
        self.assertNotIn('ATPlace',g.TASK); self.assertNotIn('large_3',g.TASK); self.assertNotIn('Qwen',g.TASK)
        self.assertNotIn('V21',g.TASK)

if __name__=='__main__': unittest.main()
