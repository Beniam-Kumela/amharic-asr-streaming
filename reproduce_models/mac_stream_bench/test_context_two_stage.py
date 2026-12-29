#!/usr/bin/env python3
"""Synthetic selection and orchestration tests; no model or Torch needed."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from context_two_stage import CHUNKS, LEFTS, IDENTITY, select


class Tests(unittest.TestCase):
    def test_selection(self):
        rows = [dict(mode='masked', chunk_ms=c, left_ms=l,
                     normalized_wer={320: 30, 640: 21, 1000: 20.6, 2000: 20.4,
                                     4000: 20.2, 8000: 20, -1: 20}[l])
                for c in CHUNKS for l in LEFTS]
        self.assertEqual([r['left_ms'] for r in select(rows, 1)], [640]*6)
        self.assertEqual([r['left_ms'] for r in select(rows, 0)], [8000]*6)
        for r in rows:
            if r['left_ms'] == -1:
                r['normalized_wer'] = 1
        self.assertEqual([r['left_ms'] for r in select(rows, 1)], [-1]*6)
        with self.assertRaises(ValueError):
            select(rows[:-1], 1)
        with self.assertRaises(ValueError):
            select(rows + [rows[0]], 1)

    def test_orchestration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runner = root / 'context_two_stage.py'
            shutil.copy2(Path(__file__).with_name(runner.name), runner)
            bench = root / 'bench.py'
            bench.write_text('''import json,sys
from pathlib import Path
a=sys.argv
get=lambda k:a[a.index('--'+k)+1]
out=Path(get('out')); out.mkdir()
meta=json.loads((Path(get('gate'))/'provenance.json').read_text()); meta['args']={'action':'accuracy'}
n=int(get('limit')); ids=list(range(n)); rows=[]
for c in map(int,get('chunks').split(',')):
 for l in map(int,get('lefts').split(',')):
  r=dict(mode='masked',chunk_ms=c,left_ms=l,utterances=n,normalized_wer=20 if l==640 else 20.8 if l==320 else 30)
  rows.append(r)
  (out/f'masked_c{c//20}_l{l//20 if l>=0 else l}.jsonl').write_text(''.join(json.dumps({'id':i})+'\\n' for i in ids))
for name,data in [('provenance',meta),('cohort',ids),('summary',rows),('status',{'status':'pass'})]:
 (out/(name+'.json')).write_text(json.dumps(data))
''')
            gate = root / 'gate'; gate.mkdir()
            meta = {k: 'mock' for k in IDENTITY}
            meta.update(model='unified303m', split='validation', device='cpu', threads=4,
                        benchmark_sha256=hashlib.sha256(bench.read_bytes()).hexdigest())
            for name, data in [('provenance',meta), ('parity',{'status':'pass','utterances':3}), ('status',{'status':'pass'})]:
                (gate / (name+'.json')).write_text(json.dumps(data))
            out = root / 'results'
            cmd = [sys.executable,str(runner),'--root',d,'--gate',str(gate),'--out',str(out)]
            def run(*args):
                return subprocess.run(cmd+list(args),check=True,capture_output=True,text=True)
            run('--stage','screen')
            self.assertFalse((out/'confirmed.json').exists())
            run('--stage','confirm')
            rows = json.loads((out/'confirmed.json').read_text())
            self.assertEqual(len(rows),6)
            self.assertTrue(all(r['utterances']==400 and r['left_ms']==320 for r in rows))
            self.assertEqual(run().stdout.count('Reusing completed run:'),7)
            self.assertNotEqual(subprocess.run(cmd+['--tolerance-pp','0'],capture_output=True).returncode,0)

if __name__ == '__main__':
    unittest.main()
