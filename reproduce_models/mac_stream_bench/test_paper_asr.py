#!/usr/bin/env python3
import hashlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
from paper_asr import audit_test
from report_paper_asr import bootstrap_counts, timing_report

class TestPaper(unittest.TestCase):
    def test_speaker_bootstrap(self):
        a=np.array([[2,10],[3,20],[1,10]]); b=a.copy(); b[:,0]+=a[:,1]//10
        r=bootstrap_counts(a,b,100); self.assertAlmostEqual(r['delta_pp'],10); self.assertAlmostEqual(r['ci95_low'],10); self.assertAlmostEqual(r['ci95_high'],10)
    def test_mismatch_counts(self):
        with self.assertRaises(ValueError): bootstrap_counts([[1,10]],[[1,9]])
    def test_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); d=root/'data/waxal'; d.mkdir(parents=True)
            def put(split,ident,speaker): (d/(split+'.jsonl')).write_text(json.dumps(dict(id=ident,speaker_id=speaker,duration=1,audio='x',text='x'))+'\n')
            put('validation','v','vs'); put('test','t','ts'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(audit_test(root,d,sha)['missing_manifests'],['train'])
            put('train','r','rs'); self.assertEqual(audit_test(root,d,sha)['missing_manifests'],[])
            put('train','r','ts'); self.assertRaises(RuntimeError,audit_test,root,d,sha)
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); d=root/'data/waxal'; d.mkdir(parents=True); p=root/'data/provenance'; p.mkdir()
            row=dict(id='t',speaker_id='ts',duration=1,audio='new',text='x')
            (d/'test.jsonl').write_text(json.dumps(row)); (p/'test.original.jsonl').write_text(json.dumps(dict(row,audio='old')))
            (d/'validation.jsonl').write_text(json.dumps(dict(row,id='v',speaker_id='vs')))
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertTrue(audit_test(root,d,sha)['test_original_sha256']); (p/'test.original.jsonl').write_text(json.dumps(dict(row,text='wrong')))
            self.assertRaises(RuntimeError,audit_test,root,d,sha)

if __name__=='__main__': unittest.main()
