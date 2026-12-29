#!/usr/bin/env python3
"""Reduced-precision MLX streaming experiments; preserves the FP32 port/gate."""
import argparse, gc, json, random, sys, time
from pathlib import Path
import numpy as np
import bench
import mlx_stage as base
from mlx_stream import Port, Session, Decoder


class ReducedPort(Port):
    """FP16 activations/cache; affine weight-only quantization of eligible linears.
    The feature projection and CTC head are deliberately retained in FP16.
    Padding is on the input dimension only, with zero-padded activations.
    """
    def __init__(self, model, mx, precision, group=64):
        super().__init__(model, mx)
        self.precision=precision; self.group=group; self.packed={}; self.layout=[]
        self.bits={'fp16':None,'int8':8,'int4':4}[precision]
        for key in list(self.weights):
            w=self.weights[key].astype(mx.float16)
            n=key.removesuffix('.weight')
            eligible=(self.bits is not None and key.endswith('.weight') and self.spec.get(n,{}).get('kind')=='Linear' and n not in ('lm_head','wav2vec2_bert.feature_projection.projection'))
            if eligible:
                orig=int(w.shape[-1]); pad=(-orig)%group
                if pad: w=mx.concatenate([w,mx.zeros((w.shape[0],pad),dtype=w.dtype)],axis=-1)
                packed,scales,biases=mx.quantize(w,group_size=group,bits=self.bits)
                mx.eval(packed,scales,biases)
                self.packed[n]=(packed,scales,biases,pad)
                del self.weights[key]
                self.layout.append(dict(name=n,in_features=orig,padded_features=orig+pad,out_features=int(w.shape[0]),bytes=sum(x.nbytes for x in (packed,scales,biases))))
            else:
                mx.eval(w); self.weights[key]=w
        self.weight_bytes=sum(x.nbytes for x in self.weights.values())+sum(x.nbytes for q in self.packed.values() for x in q[:3])
        if self.bits is not None and not self.packed: raise RuntimeError('No layers quantized')

    def linear(self,x,n):
        if n not in self.packed: return super().linear(x,n)
        m=self.mx; w,s,b,pad=self.packed[n]
        if pad: x=m.concatenate([x,m.zeros((*x.shape[:-1],pad),dtype=x.dtype)],axis=-1)
        y=m.quantized_matmul(x,w,s,b,transpose=True,group_size=self.group,bits=self.bits)
        return y+self.weights[n+'.bias'] if n+'.bias' in self.weights else y

    def logits(self,x,left,cache):
        return super().logits(x.astype(self.mx.float16),left,cache)


def selftest(mx):
    """Exercise real MLX packed kernels, including pruned non-aligned widths."""
    import torch
    from torch import nn
    # Minimal Port-compatible model for the isolated linear path.
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__(); from types import SimpleNamespace
            self.config=SimpleNamespace(pad_token_id=0)
            self.wav2vec2_bert=nn.Module(); b=self.wav2vec2_bert
            b.encoder=nn.Module(); b.encoder.layers=nn.ModuleList(); b.intermediate_ffn=None
            b.adapter=nn.Module(); b.adapter.proj=None
            self.probe=nn.Linear(77,48); self.lm_head=nn.Linear(48,12)
    torch.manual_seed(42); model=Tiny().eval()
    rng=np.random.default_rng(42); x=mx.array(rng.normal(size=(1,7,77)).astype(np.float16))
    for prec in ('fp16','int8','int4'):
        p=ReducedPort(model,mx,prec); y=p.linear(x,'probe'); mx.eval(y)
        if prec=='fp16': ref=x@p.weights['probe.weight'].T+p.weights['probe.bias']
        else:
            w,s,b,pad=p.packed['probe']; d=mx.dequantize(w,s,b,group_size=64,bits=p.bits)
            ref=x@d[:,:77].T+p.weights['probe.bias']; assert pad==51
        mx.eval(ref); np.testing.assert_allclose(np.asarray(y).astype('float32'),np.asarray(ref).astype('float32'),rtol=0.03,atol=0.015)
        assert np.isfinite(np.asarray(y)).all()
        assert 'lm_head.weight' in p.weights and 'lm_head' not in p.packed
    print('NATIVE QUANT KERNEL SELFTEST PASS',flush=True)


def config_signature(meta,mx,a):
    return dict(fp32=base.signature(meta,mx),precision=a.precision,group_size=64,policy='fp16_sensitive_linear_v1',runner_sha256=bench.sha(Path(__file__)))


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
    ap.add_argument('command',choices=['selftest','accuracy','bench']); ap.add_argument('--root'); ap.add_argument('--gate'); ap.add_argument('--mlx-gate'); ap.add_argument('--accuracy-gate'); ap.add_argument('--out'); ap.add_argument('--precision',choices=['fp32','fp16','int8','int4'],default='fp32'); ap.add_argument('--limit',type=int,default=20); ap.add_argument('--durations',default='10,60,600'); ap.add_argument('--chunks',default='1280'); ap.add_argument('--left',type=int,default=2000); ap.add_argument('--repeats',type=int,default=1); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--pace',choices=['fast','real'],default='fast')
    a=ap.parse_args()
    if sys.platform!='darwin': raise RuntimeError('Native MLX GPU requires Apple Silicon macOS')
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    if a.command=='selftest': selftest(mx); return
    if not all((a.root,a.gate,a.mlx_gate,a.out)): ap.error('--root, --gate, --mlx-gate and --out required')
    if a.limit<3 or a.repeats<1 or a.left<0: ap.error('Invalid limit/repeats/context')
    if a.command=='bench' and not a.accuracy_gate: ap.error('--accuracy-gate required')
    a.model='unified303m'; a.device='cpu'; a.split='validation'
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta=bench.setup(a); base.require_cpu_gate(a,meta)
    g=Path(a.mlx_gate)
    if json.loads((g/'status.json').read_text())['status']!='pass' or json.loads((g/'provenance.json').read_text())!=base.signature(meta,mx): raise RuntimeError('FP32 parity gate missing or mismatched')
    prov=config_signature(meta,mx,a); bench.write_json(out/'provenance.json',prov)
    port=Port(m,mx) if a.precision=='fp32' else ReducedPort(m,mx,a.precision)
    del m; gc.collect()
    if hasattr(mx,'clear_cache'): mx.clear_cache()
    print('WEIGHTS',a.precision,port.weight_bytes,'bytes',flush=True)
    bench.write_json(out/'weights.json',dict(weight_bytes=port.weight_bytes,quantized_linears=getattr(port,'layout',[])))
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
            r=dict(precision=a.precision,chunk_ms=cm,left_ms=a.left,count=len(rows),weight_bytes=port.weight_bytes,cache_bytes=max(x['cache_bytes'] for x in rows),**bench.error_metrics([x['reference'] for x in rows],[x['hypothesis'] for x in rows]))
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
                r.update(target_seconds=d,repeat=rep,chunk_ms=cm,left_ms=a.left,precision=a.precision,backend='mlx_gpu',pace=a.pace,weight_bytes=port.weight_bytes,recording_ids=ids,**bench.error_metrics([ref],[r['hypothesis']]))
                bench.write_json(out/f'{d}s_r{rep}_c{cm}.json',r); rows.append({k:v for k,v in r.items() if k not in ('hypothesis','recording_ids')}); bench.write_csv(out/'summary.csv',rows)
                print('BENCH',a.precision,d,'RTF',r['compute_rtf'],'TTFT',r['ttft_s'],flush=True)
    bench.write_json(out/'status.json',dict(status='pass',kind='benchmark_completed',cases=len(rows)))

if __name__=='__main__': main()
