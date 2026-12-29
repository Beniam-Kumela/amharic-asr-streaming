#!/usr/bin/env python3
"""Matched per-utterance transcript agreement and paired bootstrap WER/CER changes.
Usage: python paired_accuracy.py --source ../source --a runA/masked_c32_l200.jsonl --b runB/cached_c32_l200.jsonl --out pair.json
"""
import argparse,json,sys
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',required=True); p.add_argument('--a',required=True); p.add_argument('--b',required=True); p.add_argument('--out',required=True); p.add_argument('--bootstrap',type=int,default=2000); a=p.parse_args()
    sys.path.insert(0,str(Path(a.source).resolve()))
    from data import score_clean
    from jiwer import process_words,process_characters
    def load(path):
        path=Path(path); meta=json.loads((path.parent/'provenance.json').read_text()); assert json.loads((path.parent/'status.json').read_text())['status']=='pass'; assert not meta['args'].get('profile'); return [json.loads(s) for s in path.read_text().splitlines()],meta
    x,ma=load(a.a); y,mb=load(a.b)
    for key in ('split','manifest_sha256','stats_sha256'):
        assert ma[key]==mb[key],f'Mismatched {key}'
    assert [(r['id'],r['reference']) for r in x]==[(r['id'],r['reference']) for r in y], 'Recording/reference mismatch'
    assert x and a.bootstrap>0
    rng=np.random.default_rng(42); n=len(x)
    out=dict(a=a.a,b=a.b,utterances=n,exact_transcript_agreement=sum(r['hypothesis']==s['hypothesis'] for r,s in zip(x,y))/n,normalized_transcript_agreement=sum(score_clean(r['hypothesis'],True)==score_clean(s['hypothesis'],True) for r,s in zip(x,y))/n,bootstrap=a.bootstrap,bootstrap_unit='utterance; not speaker-cluster bootstrap',difference='B minus A (percentage points)')
    for metric,fn in [('wer',process_words),('cer',process_characters)]:
        def counts(rows):
            z=[]
            for r in rows:
                s=fn(score_clean(r['reference'],True),score_clean(r['hypothesis'],True)); z.append((s.substitutions+s.deletions+s.insertions,s.hits+s.substitutions+s.deletions))
            return np.asarray(z,dtype=np.int64)
        aa,bb=counts(x),counts(y); assert np.array_equal(aa[:,1],bb[:,1]); den=aa[:,1].sum(); assert den>0
        delta=bb[:,0]-aa[:,0]; boots=[]
        for _ in range(a.bootstrap):
            idx=rng.integers(n,size=n); d=aa[idx,1].sum()
            if d: boots.append(100*delta[idx].sum()/d)
        assert boots
        out[metric]=dict(a_pct=100*aa[:,0].sum()/den,b_pct=100*bb[:,0].sum()/den,delta_pp=100*delta.sum()/den,ci95_pp=np.quantile(boots,[.025,.975]).tolist())
    with Path(a.out).open('x') as f: json.dump(out,f,indent=2); f.write('\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
