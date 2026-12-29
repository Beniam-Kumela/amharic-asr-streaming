#!/usr/bin/env python3
"""Stage 1: native MLX FP32 parity and matched streaming timing on Apple Silicon."""
import argparse, gc, json, random, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import bench
from mlx_stream import Port, Session, Live


def identity(meta):
    keys=('model','weights_sha256','stats_sha256','source_sha256','benchmark_sha256','torch','transformers','original_manifest_sha256')
    return {k:meta[k] for k in keys}


def require_cpu_gate(a,meta):
    gate=Path(a.gate)
    g=json.loads((gate/'provenance.json').read_text()); p=json.loads((gate/'parity.json').read_text())
    if identity(g)!=identity(meta) or g['device']!='cpu' or p['status']!='pass' or p['utterances']<3 or json.loads((gate/'status.json').read_text())['status']!='pass':
        raise RuntimeError('Original CPU gate missing or mismatched')


def signature(meta,mx):
    import importlib.metadata as md
    return dict(cpu_reference=identity(meta),mlx=md.version('mlx'),machine=meta['machine'],device='mlx_gpu',precision='float32',port_sha256=bench.sha(Path(__file__).with_name('mlx_stream.py')),runner_sha256=bench.sha(Path(__file__)))


def parity(a,m,port,p,mu,sig,data,out):
    from unified_stream import CacheSession, GreedyCTC
    from unified_frontend import stream_features
    from unified_live import LiveSession
    from cache_profile import DecodeMemo
    ds=bench.cohort(data,'validation',a.limit)
    rows=[]
    with torch.inference_mode():
        for audio,ref,uid in ds:
            x=stream_features(p.feature_extractor,audio,mu,sig)
            for c,l in [(4,16),(8,0),(16,400),(32,100),(64,100),(128,200)]:
                t=CacheSession(m,c,l); s=Session(port,c,l); raw_ref=[]; raw_mlx=[]; aa=[]; bb=[]
                for i in range(0,x.shape[1],c):
                    v=x[:,i:i+c]; end=i+c>=x.shape[1]
                    y=t.push(v,final=end).numpy(); z=np.asarray(s.push(v.numpy(),final=end))
                    if y.shape!=z.shape or not np.isfinite(z).all(): raise RuntimeError('Invalid MLX output')
                    aa.append(y); bb.append(z); raw_ref.extend(y.argmax(-1).ravel()); raw_mlx.extend(z.argmax(-1).ravel())
                    if t.bytes()!=s.bytes(): raise RuntimeError('Logical cache byte mismatch')
                y=np.concatenate(aa,axis=1); z=np.concatenate(bb,axis=1)
                err=float(np.linalg.norm(y-z)/max(np.linalg.norm(y),1e-8)); absolute=float(np.max(np.abs(y-z)))
                equal=bool(np.array_equal(raw_ref,raw_mlx))
                r=dict(id=str(uid),chunk_ms=c*20,left_ms=l*20,relative_l2=err,max_abs=absolute,exact_raw_argmax=equal,cache_bytes=s.bytes())
                rows.append(r); bench.write_csv(out/'parity.csv',rows); print('PARITY',r,flush=True)
                # Tight numerical norm and exact token agreement; do not relax automatically.
                if err>3e-4 or not equal: raise RuntimeError('FP32 logit/token parity failed; inspect parity.csv')
            # Arbitrary PCM packets and memoized complete-caption equality at deployment settings.
            for c in (32,64):
                t=LiveSession(m,p,mu,sig,c,100); s=Live(port,p,mu,sig,c,100)
                t.decoder.text=DecodeMemo(t.decoder,t.decoder.text)
                for i in range(0,len(audio),997):
                    v=audio[i:i+997]; end=i+997>=len(audio)
                    parts,caption=t.push(v,final=end); count,other=s.push(v,final=end)
                    if len(parts)!=count or caption!=other or t.decoder.ids!=s.decoder.ids or t.encoder.bytes()!=s.encoder.bytes():
                        raise RuntimeError(f'PCM replay mismatch: {uid}, {c}, {i}')
    return rows


def run_mlx(port,p,mu,sig,audio,c,l,pace):
    import unified_live
    class Bridge(Live):
        def __init__(self,*unused): super().__init__(port,p,mu,sig,c,l)
        def push(self,pcm,final=False):
            count,text=super().push(pcm,final); return [True]*count,text
    mx=port.mx
    if hasattr(mx,'reset_peak_memory'): mx.reset_peak_memory()
    with patch.object(unified_live,'LiveSession',Bridge):
        r=bench.run_audio(None,p,mu,sig,audio,'cached',c,l,'cpu',40,pace)
    if hasattr(mx,'get_peak_memory'): r['mlx_peak_active_bytes']=int(mx.get_peak_memory())
    return r


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['verify','bench']); ap.add_argument('--root',required=True); ap.add_argument('--gate',required=True); ap.add_argument('--mlx-gate'); ap.add_argument('--out',required=True)
    ap.add_argument('--limit',type=int,default=3); ap.add_argument('--durations',default='10,60,600'); ap.add_argument('--chunks',default='1280'); ap.add_argument('--left',type=int,default=2000); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--repeats',type=int,default=1); ap.add_argument('--pace',choices=['fast','real'],default='fast')
    a=ap.parse_args(); a.model='unified303m'; a.device='cpu'; a.split='validation'
    if sys.platform!='darwin': raise RuntimeError('Native benchmark requires Apple Silicon macOS')
    if a.limit<3 or a.repeats<1 or a.left<0: ap.error('Invalid count or context')
    if a.command=='bench' and not a.mlx_gate: ap.error('--mlx-gate required for benchmark')
    import mlx.core as mx
    mx.set_default_device(mx.gpu); z=mx.ones((4,4)); mx.eval(z@z)
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta=bench.setup(a); require_cpu_gate(a,meta)
    siginfo=signature(meta,mx); bench.write_json(out/'provenance.json',siginfo)
    t=time.perf_counter(); port=Port(m,mx); print('FP32 MLX weights',port.weight_bytes,'bytes, conversion seconds',time.perf_counter()-t,flush=True)
    if a.command=='verify':
        rows=parity(a,m,port,p,mu,sig,data,out)
        bench.write_json(out/'status.json',dict(status='pass',utterances=a.limit,configurations=6,weight_bytes=port.weight_bytes,max_relative_l2=max(r['relative_l2'] for r in rows)))
        print('MLX FP32 REAL CHECKPOINT PARITY PASS',flush=True); return
    g=Path(a.mlx_gate)
    if json.loads((g/'status.json').read_text())['status']!='pass' or json.loads((g/'provenance.json').read_text())!=siginfo:
        raise RuntimeError('MLX parity gate missing or mismatched')
    # Match the earlier CPU memo A/B deterministic audio selection exactly.
    del m; gc.collect()
    ds=bench.cohort(data,'validation',0); starts=random.Random(42).sample(range(len(ds)),a.repeats)
    rows=[]; l=bench.frames(a.left)
    for c_ms in bench.numbers(a.chunks):
        c=bench.frames(c_ms); warm,_,_=bench.make_audio(ds,2,starts[0],complete=False); run_mlx(port,p,mu,sig,warm,c,l,'fast')
        for d in bench.numbers(a.durations):
            for rep,start in enumerate(starts):
                audio,ref,ids=bench.make_audio(ds,d,start,complete=True)
                print('START MLX',d,rep,c_ms,flush=True)
                r=run_mlx(port,p,mu,sig,audio,c,l,a.pace)
                r.update(target_seconds=d,repeat=rep,chunk_ms=c_ms,left_ms=a.left,backend='mlx_gpu',precision='float32',pace=a.pace,recording_ids=ids,**bench.error_metrics([ref],[r['hypothesis']]))
                bench.write_json(out/f'{d}s_r{rep}_c{c_ms}.json',r)
                rows.append({k:v for k,v in r.items() if k not in ('hypothesis','recording_ids')}); bench.write_csv(out/'summary.csv',rows)
                print('DONE',d,'RTF',r['compute_rtf'],'TTFT',r['ttft_s'],'cache',r['state_bytes_max'],flush=True)
    bench.write_json(out/'status.json',dict(status='pass',cases=len(rows),weight_bytes=port.weight_bytes))

if __name__=='__main__': main()
