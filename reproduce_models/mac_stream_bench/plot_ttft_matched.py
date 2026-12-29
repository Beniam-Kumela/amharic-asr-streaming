#!/usr/bin/env python3
"""Plot measured fast replay TTFT, median and interquartile range, no fitted law."""
import argparse
import csv
from pathlib import Path
import numpy as np


def read(path):
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    keys=[(int(r['target_seconds']),int(r['repeat']),r['mode']) for r in rows]
    if len(keys)!=len(set(keys)) or any(r['pace']!='fast' or float(r['audio_seconds'])!=int(r['target_seconds']) for r in rows): raise ValueError('Duplicate or unmatched replay cases')
    durations=sorted({k[0] for k in keys}); repeats=sorted({k[1] for k in keys})
    if set(keys)!={(d,i,m) for d in durations for i in repeats for m in ('offline','cached')}: raise ValueError('Incomplete factorial design')
    results=[]
    for d in durations:
        for m in ('offline','cached'):
            rr=[r for r in rows if int(r['target_seconds'])==d and r['mode']==m]
            vals=np.array([float(r['ttft_s'])*1000 for r in rr if r['ttft_s'] not in ('',None,'null')]); rt=np.array([float(r['compute_rtf']) for r in rr]);
            if len(vals) and (not np.isfinite(vals).all() or (vals<0).any()): raise ValueError('Invalid TTFT')
            q=np.quantile(vals,[.25,.5,.75]) if len(vals) else [None]*3
            results.append(dict(duration_s=d,mode=m,n=len(rr),emitted=len(vals),q25_ms=q[0],median_ms=q[1],q75_ms=q[2],median_compute_rtf=np.median(rt)))
    return results,set(keys)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--cpu',type=Path,required=True); ap.add_argument('--mlx',type=Path); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    import matplotlib.pyplot as plt
    cpu,keys=read(a.cpu); backends=[('CPU FP32',cpu)]
    if a.mlx:
        mlx,k2=read(a.mlx)
        if keys!=k2: raise ValueError('CPU/MLX duration and repeat mismatch')
        backends.append(('MLX FP32',mlx))
    a.out.mkdir(parents=True,exist_ok=False)
    allrows=[dict(backend=b,**r) for b,rows in backends for r in rows]
    with (a.out/'ttft_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    fig,ax=plt.subplots(figsize=(6.2,3.8),layout='constrained')
    colors={'offline':'#0072B2','cached':'#009E73'}
    for backend,rows in backends:
        style,marker=('-', 'o') if backend=='CPU FP32' else ('--', 's')
        for mode,label in [('offline','Offline'),('cached','Streaming')]:
            rr=[r for r in rows if r['mode']==mode and r['duration_s']>=2 and r['emitted']>0]
            x=[r['duration_s'] for r in rr]
            med=np.array([r['median_ms'] for r in rr]); lo=np.array([r['q25_ms'] for r in rr]); hi=np.array([r['q75_ms'] for r in rr])
            ax.errorbar(x,med,yerr=[med-lo,hi-med],color=colors[mode],linestyle=style,marker=marker,markersize=4,capsize=2,linewidth=1.5,label=f'{backend} - {label}')
    ax.set(xlabel='Input audio duration (s)',ylabel='Fast-replay TTFT (ms)',ylim=(0,None))
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False,fontsize=8,loc='upper left',ncol=1)
    fig.savefig(a.out/'ttft_scaling.png',dpi=300); fig.savefig(a.out/'ttft_scaling.svg'); plt.close(fig)
    print('Saved',a.out)

if __name__=='__main__': main()
