#!/usr/bin/env python3
"""Generate local plots from completed benchmark runs; never invent missing data."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_run(p):
    p=Path(p)
    meta=json.loads((p/'provenance.json').read_text())
    status=json.loads((p/'status.json').read_text())
    if status['status']!='pass' or meta['args'].get('profile'):
        raise ValueError(f'Incomplete or profiling-only run: {p}')
    with (p/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    return p,meta,rows


def val(row,k):
    v=row.get(k,''); return float(v) if v not in ('',None) else np.nan


def save(fig,out,name):
    for ext in ('png','svg','pdf'):
        fig.savefig(out/f'{name}.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)


def config(r):
    return (r['mode'],int(r['chunk_ms']),int(r['left_ms']))


def label(k):
    mode,c,l=k
    if mode.startswith('offline'): return mode.replace('_',' ')
    return f'{mode} · {c} ms / '+('unlimited' if l==-1 else f'{l/1000:g} s')


def accuracy_plots(p,meta,rows,out):
    for mode in ('masked','cached'):
        data=[r for r in rows if r['mode']==mode]
        if not data: continue
        chunks=sorted({int(r['chunk_ms']) for r in data}); lefts=sorted({int(r['left_ms']) for r in data},key=lambda l:(l<0,l))
        for key,ylabel in [('normalized_wer','Normalized WER (%)'),('normalized_cer','Normalized CER (%)'),('compute_decode_rtf','Compute + decode RTF'),('cache_bytes_max','Cache state (MiB)')]:
            if key=='cache_bytes_max' and mode!='cached': continue
            z=np.full((len(chunks),len(lefts)),np.nan)
            for r in data: z[chunks.index(int(r['chunk_ms'])),lefts.index(int(r['left_ms']))]=val(r,key)/(2**20 if key=='cache_bytes_max' else 1)
            fig,ax=plt.subplots(figsize=(max(6,1.1*len(lefts)+2),max(4,.55*len(chunks)+2)))
            im=ax.imshow(z,aspect='auto',cmap='YlOrRd'); fig.colorbar(im,ax=ax,label=ylabel)
            ax.set_xticks(range(len(lefts)),['unlimited' if l<0 else f'{l/1000:g} s' for l in lefts]); ax.set_yticks(range(len(chunks)),chunks)
            ax.set_xlabel('Left context'); ax.set_ylabel('Chunk duration (ms)')
            for i in range(len(chunks)):
                for j in range(len(lefts)):
                    if np.isfinite(z[i,j]): ax.text(j,i,f'{z[i,j]:.3f}' if 'rtf' in key else f'{z[i,j]:.2f}',ha='center',va='center',color='white' if im.norm(z[i,j])>.65 else 'black',fontsize=9)
            ax.set_title(f'{meta["model"]} | {meta["device"]} | {meta["split"]} | {mode}\n{data[0]["utterances"]} recordings')
            save(fig,out,f'{mode}_{key}_heatmap')
    for key,ylabel in [('normalized_wer','Normalized WER (%)'),('normalized_cer','Normalized CER (%)'),('compute_decode_rtf','Compute + decode RTF')]:
        if len(rows)>20: continue
        fig,ax=plt.subplots(figsize=(max(7,len(rows)*.72),4.5)); x=np.arange(len(rows)); ax.bar(x,[val(r,key) for r in rows]); ax.set_xticks(x,[label(config(r)) for r in rows],rotation=35,ha='right'); ax.set_ylabel(ylabel); ax.set_title(f'{meta["model"]} | {meta["device"]} | {meta["split"]}'); ax.grid(axis='y',alpha=.15); save(fig,out,f'accuracy_{key}')


def timing_plots(p,meta,rows,out):
    groups=defaultdict(list)
    for r in rows: groups[(config(r),int(r['target_seconds']))].append(r)
    aggregated=[]
    keys=['ttft_s','first_text_s','first_token_compute_s','final_after_audio_end_s','packet_p95_ms','emission_packet_p95_ms','compute_seconds','compute_rtf','state_bytes_max','sampled_peak_rss_bytes','normalized_wer']
    for (k,d),rs in sorted(groups.items()):
        agg=dict(mode=k[0],chunk_ms=k[1],left_ms=k[2],target_seconds=d,repeats=len(rs),actual_audio_s_median=float(np.median([val(r,'audio_seconds') for r in rs])))
        for key in keys:
            a=np.array([val(r,key) for r in rs]); a=a[np.isfinite(a)]
            agg[key+'_n']=len(a)
            if len(a): agg.update({key+'_median':float(np.median(a)),key+'_p95':float(np.quantile(a,.95))})
        aggregated.append(agg)
    (out/'aggregated.json').write_text(json.dumps(aggregated,indent=2)+'\n')
    for key,ylabel,scale in [('ttft_s','First nonblank token (s)',1),('first_text_s','First readable partial (s)',1),('first_token_compute_s','Compute until first token (s)',1),('final_after_audio_end_s','Final response after audio end (ms)',1000),('emission_packet_p95_ms','Median of per-run P95 emission packet (ms)',1),('compute_seconds','Cumulative compute (s)',1),('compute_rtf','Compute RTF',1),('state_bytes_max','Persistent state (MiB; type differs by mode)',1/2**20),('sampled_peak_rss_bytes','Sampled process RSS (MiB)',1/2**20),('normalized_wer','Constructed-session WER (%)',1)]:
        fig,ax=plt.subplots(figsize=(7.5,4.6)); plotted=False
        for k in sorted({config(r) for r in rows}):
            points=[r for r in aggregated if config(r)==k and key+'_median' in r]
            points.sort(key=lambda r:r['target_seconds'])
            if not points: continue
            x=[r['target_seconds'] for r in points]; y=[r[key+'_median']*scale for r in points]; ax.plot(x,y,marker='o',label=label(k)); plotted=True
            if key in ('ttft_s','first_text_s','final_after_audio_end_s'):
                line=ax.lines[-1]; ax.scatter(x,[r[key+'_p95']*scale for r in points],marker='x',color=line.get_color(),s=24)
        if not plotted: plt.close(fig); continue
        ax.set_xscale('log'); ax.set_xlabel('Target audio duration (s)'); ax.set_ylabel(ylabel); ax.grid(alpha=.15); ax.legend(frameon=False,fontsize=8)
        ax.set_title(f'{meta["model"]} | {meta["device"]} | {meta["args"]["pace"]} replay\nMedian across recordings/repeats; x = P95 where shown')
        save(fig,out,key)


def compare(runs,out):
    pairs=[r for r in runs if r[1]['args']['action']=='accuracy']
    if len(pairs)!=2: raise ValueError('Comparison requires exactly two accuracy run directories')
    (p1,m1,r1),(p2,m2,r2)=pairs
    for k in ('device','split','stats_sha256','manifest_sha256','threads'):
        assert m1[k]==m2[k],f'Unmatched {k}'
    assert json.loads((p1/'cohort.json').read_text())==json.loads((p2/'cohort.json').read_text()),'Unmatched cohort'
    a={config(r):r for r in r1}; b={config(r):r for r in r2}; keys=sorted(a.keys()&b.keys())
    if not keys: raise ValueError('No matched configurations')
    for key,ylabel in [('normalized_wer','Normalized WER (%)'),('normalized_cer','Normalized CER (%)'),('compute_decode_rtf','Compute + decode RTF')]:
        fig,ax=plt.subplots(figsize=(max(7,.85*len(keys)),4.6)); x=np.arange(len(keys)); ax.bar(x-.2,[val(a[k],key) for k in keys],.4,label=m1['model']); ax.bar(x+.2,[val(b[k],key) for k in keys],.4,label=m2['model']); ax.set_xticks(x,[label(k) for k in keys],rotation=40,ha='right'); ax.set_ylabel(ylabel); ax.legend(frameon=False); ax.grid(axis='y',alpha=.15); save(fig,out,f'matched_{key}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('runs',nargs='+'); p.add_argument('--out',required=True); p.add_argument('--compare',action='store_true'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    runs=[read_run(r) for r in a.runs]
    if a.compare: compare(runs,out)
    for p,m,rows in runs:
        dest=out/p.name; dest.mkdir(); action=m['args']['action']
        if action=='accuracy': accuracy_plots(p,m,rows,dest)
        elif action in ('latency','scaling'): timing_plots(p,m,rows,dest)
        else: raise ValueError(action)
    print('Saved plots to',out)

if __name__=='__main__': main()
