#!/usr/bin/env python3
"""Compare completed search runs to the *same utterances* of an existing FP32 run."""
import argparse,csv,json,sys
from pathlib import Path

def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('directory',type=Path); ap.add_argument('--baseline',type=Path,required=True); ap.add_argument('--source',required=True,type=Path); a=ap.parse_args()
    sys.path.insert(0,str(a.source)); from data import score_clean
    from jiwer import wer
    def nwer(rows): return 100*wer([score_clean(r['reference'],True) for r in rows],[score_clean(r['hypothesis'],True) for r in rows])
    if json.loads((a.baseline/'status.json').read_text())['status']!='pass': raise RuntimeError('Incomplete baseline')
    baseline_summary={r['chunk_ms']:r for r in read(a.baseline/'summary.csv')}
    results=[]
    for folder in sorted(a.directory.iterdir()):
        if not folder.is_dir() or not (folder/'status.json').exists(): continue
        status=json.loads((folder/'status.json').read_text())
        if status.get('status')!='pass' or status.get('kind')!='accuracy_completed': continue
        for r in read(folder/'summary.csv'):
            c=r['chunk_ms']; br=baseline_summary[c]
            if br['precision']!='fp32' or br['left_ms']!=r['left_ms']: raise RuntimeError('Baseline precision/context mismatch')
            rows=read(folder/f'accuracy_c{c}.csv'); refrows=read(a.baseline/f'accuracy_c{c}.csv')
            if len(rows)!=int(r['count']) or len(refrows)!=int(br['count']): raise RuntimeError('Invalid cohort count')
            ids=[v['id'] for v in rows]; refmap={v['id']:v for v in refrows}
            if len(set(ids))!=len(ids) or len(refmap)!=len(refrows) or not set(ids)<=refmap.keys(): raise RuntimeError('Cohort mismatch')
            paired=[refmap[v] for v in ids]
            if any(x['reference']!=y['reference'] for x,y in zip(rows,paired)): raise RuntimeError('Reference mismatch')
            p=nwer(paired); w=nwer(rows)
            if abs(w-float(r['normalized_wer']))>1e-7: raise RuntimeError('WER summary mismatch')
            results.append(dict(run=folder.name,count=len(rows),chunk_ms=c,left_ms=r['left_ms'],weight_mb=int(r['weight_bytes'])/1e6,normalized_wer=w,paired_fp32_wer=p,delta_pp=w-p))
    if not results: raise RuntimeError('No completed accuracy runs found')
    results.sort(key=lambda r:(r['count'],r['weight_mb'],r['normalized_wer']))
    path=a.directory/'search_comparison.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    for r in results: print(f"{r['run']:28s} N={r['count']:3d} MB={r['weight_mb']:7.2f} NWER={r['normalized_wer']:6.3f} FP32={r['paired_fp32_wer']:6.3f} delta={r['delta_pp']:+6.3f} pp")
    print(path)
if __name__=='__main__':main()
