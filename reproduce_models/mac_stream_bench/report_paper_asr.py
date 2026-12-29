#!/usr/bin/env python3
"""Consolidate completed frozen paper runs; enforce matched cohorts and replay inputs."""
import argparse, csv, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def read_csv(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def write_csv(p,rows):
    if not rows: return
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def read_json(p): return json.loads(p.read_text(encoding='utf-8'))


def bootstrap_counts(ref,cand,repeats=2000,seed=42):
    """Rows are speaker totals: [errors, reference units], paired in same order."""
    ref=np.asarray(ref,dtype=np.int64); cand=np.asarray(cand,dtype=np.int64)
    if ref.shape!=cand.shape or ref.ndim!=2 or ref.shape[1]!=2 or not np.array_equal(ref[:,1],cand[:,1]):
        raise ValueError('Unmatched reference counts')
    den=ref[:,1].sum(); n=len(ref)
    if den<=0 or n<1 or repeats<1: raise ValueError('Invalid bootstrap input')
    rng=np.random.default_rng(seed); boot=[]
    for _ in range(repeats):
        idx=rng.integers(0,n,size=n); d=ref[idx,1].sum()
        if d: boot.append(100*(cand[idx,0].sum()-ref[idx,0].sum())/d)
    if not boot: raise ValueError('No valid resamples')
    lo,hi=np.quantile(boot,[.025,.975]); return dict(delta_pp=100*(cand[:,0].sum()-ref[:,0].sum())/den,ci95_low=float(lo),ci95_high=float(hi),speaker_clusters=n,bootstrap=repeats)


def speaker_counts(rows,metric,normalized):
    from data import score_clean
    from jiwer import process_words,process_characters
    fn=process_words if metric=='wer' else process_characters
    counts=defaultdict(lambda:np.zeros(2,dtype=np.int64))
    for row in rows:
        r=score_clean(row['reference'],normalized); h=score_clean(row['hypothesis'],normalized)
        if not r:
            e=len(h.split()) if metric=='wer' else len(h); d=0
        else:
            z=fn(r,h); e=z.substitutions+z.deletions+z.insertions; d=z.hits+z.substitutions+z.deletions
        counts[row['speaker_id']]+=np.array([e,d])
    return np.stack([counts[k] for k in sorted(counts)])


def accuracy_report(root,out,repeats):
    runs={}; summary=[]; manifests=set(); expected=None
    for p in sorted(root.glob('*/status.json')):
        status=read_json(p)
        if status.get('status')!='pass' or status.get('kind')!='heldout_accuracy' or not status.get('full_test'): continue
        folder=p.parent; audit=read_json(folder/'provenance.json')['test_audit']; manifests.add(audit['test_sha256'])
        for s in read_csv(folder/'summary.csv'):
            key=(s['variant'],s['mode'],int(s['chunk_ms']),int(s['left_ms']))
            if key in runs: raise ValueError(f'Duplicate run: {key}')
            fname=f'{key[1]}_c{key[2]}_l{key[3]}.jsonl'
            rows=[json.loads(x) for x in (folder/fname).read_text(encoding='utf-8').splitlines()]
            cohort=[(x['id'],x['speaker_id'],x['reference']) for x in rows]
            if len(rows)!=int(s['count']) or len(rows)!=audit['count'] or len({x[0] for x in cohort})!=len(rows): raise ValueError('Incomplete test cohort')
            if expected is None: expected=cohort
            elif expected!=cohort: raise ValueError('Unmatched test cohorts')
            runs[key]=rows; summary.append({**s,'speakers':audit['speakers'],'test_manifest_sha256':audit['test_sha256'],'train_manifest_checked':'train' not in audit['missing_manifests']})
    if not runs or len(manifests)!=1: raise ValueError('No complete matched test runs')
    write_csv(out/'heldout_accuracy.csv',summary)
    pairs=[(('base','offline',0,-1),('trained','offline',0,-1),'offline preservation'),
           (('base','offline_global',0,-1),('trained','offline_global',0,-1),'matched frontend offline'),
           (('base','cached',1280,2000),('trained','cached',1280,2000),'streaming adaptation'),
           (('trained','offline_global',0,-1),('trained','cached',1280,2000),'streaming context penalty'),
           (('trained','cached',1280,2000),('fp32','cached',1280,2000),'backend parity'),
           (('base','offline',0,-1),('int4','cached',1280,2000),'deployment vs original offline')]
    pairs.extend((('fp32','cached',1280,2000),(v,'cached',1280,2000),'quantization') for v in ('fp16','int8','int4'))
    results=[]
    for ref,cand,label in pairs:
        if ref not in runs or cand not in runs: continue
        for metric in ('wer','cer'):
            for normalized in (False,True):
                a=speaker_counts(runs[ref],metric,normalized); b=speaker_counts(runs[cand],metric,normalized)
                z=bootstrap_counts(a,b,repeats)
                results.append(dict(comparison=label,reference=':'.join(map(str,ref)),candidate=':'.join(map(str,cand)),metric=('normalized_' if normalized else '')+metric,reference_pct=100*a[:,0].sum()/a[:,1].sum(),candidate_pct=100*b[:,0].sum()/b[:,1].sum(),**z))
    write_csv(out/'paired_accuracy.csv',results)
    print('Held-out configurations:',len(summary),'paired metrics:',len(results),flush=True)


def timing_report(root,out):
    groups=defaultdict(list); seen=set(); match={}; case_sets=defaultdict(set)
    for path in sorted(root.rglob('status.json')):
        s=read_json(path)
        if s.get('status')!='pass' or s.get('kind')!='paper_timing': continue
        folder=path.parent; rows=read_csv(folder/'summary.csv')
        if len(rows)!=s['cases']: raise ValueError('Incomplete timing run')
        for row in rows:
            key=(row['variant'],row['pace'],int(row['chunk_ms']),int(row['left_ms']),int(row['target_seconds']))
            rep=int(row['repeat']); case=key+(rep,)
            if case in seen: raise ValueError(f'Duplicate timing case {case}')
            seen.add(case); case_sets[key[1:]].add(rep)
            r=read_json(folder/f'{key[4]}s_r{rep}_c{key[2]}.json')
            k=key[1:]+(rep,); ident=(r['recording_ids'],r['audio_seconds'])
            if k in match and match[k]!=ident: raise ValueError('Different benchmark audio')
            match[k]=ident; groups[key].append(r)
    results=[]
    fields=('compute_rtf','wall_rtf','ttft_s','first_text_s','emission_packet_p95_ms','final_after_audio_end_s','sampled_peak_rss_bytes','process_lifetime_peak_rss_bytes','mlx_peak_active_bytes','state_bytes_max')
    for key,rows in sorted(groups.items()):
        if {r['repeat'] for r in rows}!=case_sets[key[1:]]: raise ValueError(f'Unmatched repeat set: {key}')
        s=dict(zip(('variant','pace','chunk_ms','left_ms','target_seconds'),key)); s['n']=len(rows)
        s['audio_seconds_mean']=st.mean(r['audio_seconds'] for r in rows)
        for f in fields:
            vals=[r[f] for r in rows if r.get(f) is not None]
            s[f+'_mean']=st.mean(vals) if vals else None
            s[f+'_sd']=st.stdev(vals) if len(vals)>1 else None
        s['throughput_from_mean_rtf']=1/s['compute_rtf_mean']; s['weight_bytes']=rows[0]['weight_bytes']
        total=sum(r.get('packet_deadlines') or 0 for r in rows); missed=sum(r.get('deadline_misses') or 0 for r in rows)
        s['deadline_misses']=missed if total else None; s['packet_deadlines']=total if total else None; s['deadline_miss_pct']=100*missed/total if total else None
        results.append(s)
    if not results: raise ValueError('No complete timing runs')
    write_csv(out/'timing_summary.csv',results); print('Timing groups:',len(results),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',required=True,type=Path); p.add_argument('--accuracy',type=Path); p.add_argument('--timing',type=Path); p.add_argument('--out',required=True,type=Path); p.add_argument('--bootstrap',type=int,default=2000); a=p.parse_args()
    if not (a.accuracy or a.timing): p.error('Specify accuracy and/or timing')
    sys.path.insert(0,str(a.source.resolve())); a.out.mkdir(parents=True,exist_ok=False)
    if a.accuracy: accuracy_report(a.accuracy,a.out,a.bootstrap)
    if a.timing: timing_report(a.timing,a.out)
if __name__=='__main__': main()
