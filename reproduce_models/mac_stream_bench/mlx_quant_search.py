#!/usr/bin/env python3
"""MLX streaming quantization policy search; preserves all existing gates and code."""
import argparse, gc, json, random, sys, time
from pathlib import Path
import numpy as np
import bench
import mlx_stage as base
from mlx_stream import Port, Session, Decoder


from quant_policy_search import SearchPort

def config_signature(meta,mx,a):
    return dict(fp32=base.signature(meta,mx),precision=a.precision,group_size=a.group,policy=a.policy,keep_fp16=a.keep_fp16,int8_regex=a.int8_regex,runner_sha256=bench.sha(Path(__file__)),policy_sha256=bench.sha(Path(__file__).with_name('quant_policy_search.py')))


def decode_features(port,p,x,c,l):
    s=Session(port,c,l); d=Decoder(port.blank,p.tokenizer); peak=0
    t=time.perf_counter()
    for i in range(0,x.shape[1],c):
        y=s.push(x[:,i:i+c].numpy(),final=i+c>=x.shape[1]); z=np.asarray(y)
        if not np.isfinite(z).all(): raise RuntimeError('Non-finite logits')
        d.update(z.argmax(-1)); peak=max(peak,s.bytes())
    text=d.text(); return text,time.perf_counter()-t,peak


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['accuracy','bench']); ap.add_argument('--group',type=int,choices=[32,64,128],default=64); ap.add_argument('--policy',choices=['linear','pointwise','denseconv'],default='pointwise'); ap.add_argument('--keep-fp16',default=''); ap.add_argument('--int8-regex',default=''); ap.add_argument('--root'); ap.add_argument('--gate'); ap.add_argument('--mlx-gate'); ap.add_argument('--accuracy-gate'); ap.add_argument('--out'); ap.add_argument('--precision',choices=['fp32','fp16','int8','int4'],default='fp32'); ap.add_argument('--limit',type=int,default=20); ap.add_argument('--durations',default='10,60,600'); ap.add_argument('--chunks',default='1280'); ap.add_argument('--left',type=int,default=2000); ap.add_argument('--repeats',type=int,default=1); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--pace',choices=['fast','real'],default='fast')
    a=ap.parse_args()
    if sys.platform!='darwin': raise RuntimeError('Native MLX GPU requires Apple Silicon macOS')
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    if a.int8_regex and a.precision!='int4': ap.error('--int8-regex requires int4')
    if a.keep_fp16 and a.precision not in ('int4','int8'): ap.error('--keep-fp16 requires quantized precision')
    if not all((a.root,a.gate,a.mlx_gate,a.out)): ap.error('--root, --gate, --mlx-gate and --out required')
    if a.limit<3 or a.repeats<1 or a.left<0: ap.error('Invalid limit/repeats/context')
    if a.command=='bench' and not a.accuracy_gate: ap.error('--accuracy-gate required')
    a.model='unified303m'; a.device='cpu'; a.split='validation'
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta=bench.setup(a); base.require_cpu_gate(a,meta)
    g=Path(a.mlx_gate)
    if json.loads((g/'status.json').read_text())['status']!='pass' or json.loads((g/'provenance.json').read_text())!=base.signature(meta,mx): raise RuntimeError('FP32 parity gate missing or mismatched')
    prov=config_signature(meta,mx,a); bench.write_json(out/'provenance.json',prov)
    port=Port(m,mx) if a.precision=='fp32' else SearchPort(m,mx,a.precision,a.group,a.policy,a.keep_fp16,a.int8_regex)
    del m; gc.collect()
    if hasattr(mx,'clear_cache'): mx.clear_cache()
    print('WEIGHTS',a.precision,port.weight_bytes,'bytes',flush=True)
    bench.write_json(out/'weights.json',dict(weight_bytes=port.weight_bytes,packed_layers=getattr(port,'layout',[]),policy=a.policy,group=a.group,remaining_bytes=sum(x.nbytes for x in port.weights.values())))
    cs=bench.numbers(a.chunks); l=bench.frames(a.left)
    if a.command=='accuracy':
        from unified_frontend import stream_features
        ds=bench.cohort(data,'validation',a.limit); summary=[]
        for cm in cs:
            c=bench.frames(cm); rows=[]
            for i,(audio,ref,uid) in enumerate(ds):
                x=stream_features(p.feature_extractor,audio,mu,sig)
                hyp,elapsed,cache=decode_features(port,p,x,c,l)
                rows.append(dict(id=str(uid),reference=ref,hypothesis=hyp,audio_seconds=len(audio)/16000,decode_seconds=elapsed,cache_bytes=cache))
                if i%10==0 or i+1==len(ds): print('ACCURACY',a.precision,cm,i+1,'/',len(ds),flush=True)
            bench.write_csv(out/f'accuracy_c{cm}.csv',rows)
            r=dict(precision=a.precision,policy=a.policy,group=a.group,keep_fp16=a.keep_fp16,int8_regex=a.int8_regex,chunk_ms=cm,left_ms=a.left,count=len(rows),weight_bytes=port.weight_bytes,cache_bytes=max(x['cache_bytes'] for x in rows),**bench.error_metrics([x['reference'] for x in rows],[x['hypothesis'] for x in rows]))
            summary.append(r); bench.write_csv(out/'summary.csv',summary); print(r,flush=True)
        bench.write_json(out/'status.json',dict(status='pass',kind='accuracy_completed',count=len(ds),chunks=cs,left_ms=a.left)); return
    ag=Path(a.accuracy_gate); status=json.loads((ag/'status.json').read_text())
    if status['status']!='pass' or status['kind']!='accuracy_completed' or status['left_ms']!=a.left or not set(cs).issubset(status['chunks']) or json.loads((ag/'provenance.json').read_text())!=prov: raise RuntimeError('Reduced precision accuracy gate missing or mismatched')
    ds=bench.cohort(data,'validation',0); starts=random.Random(42).sample(range(len(ds)),a.repeats); rows=[]
    for cm in cs:
        c=bench.frames(cm); warm,_,_=bench.make_audio(ds,2,starts[0],complete=False); base.run_mlx(port,p,mu,sig,warm,c,l,'fast')
        for d in bench.numbers(a.durations):
            for rep,start in enumerate(starts):
                audio,ref,ids=bench.make_audio(ds,d,start,complete=True)
                r=base.run_mlx(port,p,mu,sig,audio,c,l,a.pace)
                r.update(target_seconds=d,repeat=rep,chunk_ms=cm,left_ms=a.left,precision=a.precision,policy=a.policy,group=a.group,backend='mlx_gpu',pace=a.pace,weight_bytes=port.weight_bytes,recording_ids=ids,**bench.error_metrics([ref],[r['hypothesis']]))
                bench.write_json(out/f'{d}s_r{rep}_c{cm}.json',r); rows.append({k:v for k,v in r.items() if k not in ('hypothesis','recording_ids')}); bench.write_csv(out/'summary.csv',rows)
                print('BENCH',a.precision,d,'RTF',r['compute_rtf'],'TTFT',r['ttft_s'],flush=True)
    bench.write_json(out/'status.json',dict(status='pass',kind='benchmark_completed',cases=len(rows)))

if __name__=='__main__': main()
