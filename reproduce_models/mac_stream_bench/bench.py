#!/usr/bin/env python3
"""Additive Mac benchmark runner for the supplied unified W2v-BERT source."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXPECTED = {
    'pruned303m': '09e8ef77f4deaf1a62f3f3e987a8fdc1feeb2b3bf1d78ef4e037e4afb651356e',
    'unified303m': 'acb91617a57b348102f796a885da75928fe94edfd9487555f2f0c167267102ec',
    'stats': 'a69783a814a66c46ddf59f99fb57c0d91b53c0a3aca3eaa6fca3cca6c047212b',
    'validation': 'aeeac95602358df48adf3eb6e06ab9d2ee4f1841c2d24b0fa0c3b9f99d0662f9',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def quantile(xs, q):
    return float(np.quantile(xs, q)) if len(xs) else None


def frames(ms, allow_unbounded=False):
    if allow_unbounded and ms == -1:
        return -1
    # Encoder stride 20 ms; adapter stride 2 requires even encoder frames.
    if ms < 0 or ms % 40:
        raise ValueError(f'{ms} ms must be nonnegative and divisible by 40')
    return ms // 20


def numbers(s):
    return list(dict.fromkeys(int(x) for x in s.split(',')))


def sync(device):
    if str(device) == 'mps':
        torch.mps.synchronize()


def peak_rss_bytes():
    # macOS reports ru_maxrss in bytes; Linux in KiB. Process lifetime high-water.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def sample_memory(device):
    import psutil
    if not hasattr(sample_memory, "proc"): sample_memory.proc=psutil.Process()
    out = {'rss_bytes': sample_memory.proc.memory_info().rss}
    if device == 'mps':
        out['mps_allocated_bytes'] = torch.mps.current_allocated_memory()
        out['mps_driver_bytes'] = torch.mps.driver_allocated_memory()
    return out


def max_memory(dst, src):
    for k, v in src.items():
        dst[k] = max(dst.get(k, 0), v)


def setup(a):
    root = Path(a.root).expanduser().resolve()
    sys.path.insert(0, str(root / 'source'))
    from model import load_dense
    from unified_stream import check_model
    from transformers import AutoProcessor
    import transformers
    import psutil
    import importlib.metadata as md
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    if a.device == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            raise RuntimeError('Disable PYTORCH_ENABLE_MPS_FALLBACK for native MPS timings')
    cp = root / 'models' / a.model
    stats = root / 'models/cmvn512.json'
    data = root / 'data/waxal'
    manifest = data / f'{a.split}.jsonl'
    actual = sha(cp / 'weights.pt'); ssha = sha(stats)
    if actual != EXPECTED[a.model] or ssha != EXPECTED['stats']:
        raise RuntimeError(f'Checkpoint/stats identity mismatch: {actual}, {ssha}')
    ms = sha(manifest)
    original = root / 'data/provenance' / f'{a.split}.original.jsonl'
    if original.exists():
        orig_rows = [json.loads(l) for l in original.read_text().splitlines() if l.strip()]
        local_rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
        # Only audio paths may have been rewritten during transfer.
        if [{k:v for k,v in r.items() if k!='audio'} for r in orig_rows] != [{k:v for k,v in r.items() if k!='audio'} for r in local_rows]:
            raise RuntimeError('Portable manifest differs beyond audio paths')
        original_sha = sha(original)
    else:
        original_sha = ms
    if a.split == 'validation' and original_sha != EXPECTED['validation']:
        raise RuntimeError('Wrong validation manifest; cannot reproduce original cohort')
    d = json.loads(stats.read_text())
    assert d['frontend'] == 'hf-fbank-global-cmvn-v1'
    mu, sig = (np.asarray(d[k], np.float32) for k in ('mean', 'std'))
    assert np.isfinite(mu).all() and np.isfinite(sig).all() and (sig > 0).all()
    p = AutoProcessor.from_pretrained(cp, local_files_only=True)
    assert mu.shape == sig.shape == (p.feature_extractor.num_mel_bins,)
    t = time.perf_counter(); m = load_dense(cp); check_model(m); m = m.eval().to(a.device); sync(a.device)
    load_sec = time.perf_counter() - t
    assert sum(x.numel() for x in m.parameters()) == 303053467
    assert m.config.pad_token_id == p.tokenizer.pad_token_id
    provenance = dict(model=a.model, weights_sha256=actual, stats_sha256=ssha,
                      manifest_sha256=ms, original_manifest_sha256=original_sha,
                      split=a.split, device=a.device, threads=a.threads, precision='float32',
                      platform=platform.platform(), machine=platform.machine(),
                      python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
                      numpy=np.__version__, ram_bytes=psutil.virtual_memory().total,
                      cpu_count=os.cpu_count(),
                      packages={n:md.version(n) for n in ('jiwer','scipy','soundfile','psutil','tokenizers')},
                      benchmark_sha256=sha(Path(__file__)),
                      model_load_seconds=load_sec,
                      source_sha256={n:sha(root/'source'/n) for n in ['model.py','data.py','unified_stream.py','unified_frontend.py','unified_live.py']},
                      args=vars(a))
    return m,p,mu,sig,data,provenance


def cohort(data, split, limit):
    from data import Speech
    # Exact historical random.Random(42).sample of 400; pilot is a nested prefix.
    ds = Speech(data, split, limit=400 if split == 'validation' else 0, seed=42)
    if limit:
        if limit > len(ds):
            raise ValueError(f'Limit {limit} > cohort size {len(ds)}')
        ds.rows = ds.rows[:limit]
    ids = [r['id'] for r in ds.rows]
    assert len(set(ids)) == len(ids)
    return ds


def verify(a,m,p,mu,sig,data,out):
    from unified_stream import CacheSession, GreedyCTC, forward_logits
    from unified_frontend import offline_features, stream_features, AudioFrontend
    from unified_live import LiveSession
    from unified_job import close
    from data import Speech
    ds=Speech(data,'validation',limit=a.limit or 3,seed=42)
    cases=[(4,16),(8,32),(16,0),(32,200),(64,400),(128,-1),(32,-1)]
    reports=[]
    with torch.inference_mode():
        for audio,ref,uid in ds:
            off=offline_features(p.feature_extractor,audio).to(a.device)
            x=stream_features(p.feature_extractor,audio,mu,sig)
            assert x.shape == off.shape
            close(forward_logits(m,off),m(input_features=off,attention_mask=torch.ones(off.shape[:2],device=off.device,dtype=torch.long)).logits,'native offline '+str(uid))
            f=AudioFrontend(p.feature_extractor,mu,sig)
            parts=[f.push(audio[i:i+733],final=i+733>=len(audio)) for i in range(0,len(audio),733)]
            close(torch.cat(parts,1),x,'incremental frontend',1e-5,1e-5)
            x=x.to(a.device)
            for c,l in cases:
                y=forward_logits(m,x,c,l); sess=CacheSession(m,c,l); dec=GreedyCTC(m.config.pad_token_id); chunks=[]
                for i in range(0,x.shape[1],c):
                    part=sess.push(x[:,i:i+c],final=i+c>=x.shape[1]); chunks.append(part); dec.update(part)
                    if l>=0:
                        for k,v in sess.cache.items():
                            assert v['attn']['k'].shape[2] <= (l//2 if k=='adapter' else l)
                z=torch.cat(chunks,1); close(z,y,f'cached {c}/{l}')
                assert dec.text(p.tokenizer)==p.batch_decode(z.argmax(-1).cpu())[0]
                if x.shape[1]>c:
                    close(forward_logits(m,x[:,:c],c,l),y[:,:c//2],f'prefix invariance {c}/{l}')
                if c in (4,32):
                    live=LiveSession(m,p,mu,sig,c,l); zs=[]
                    for i in range(0,len(audio),997):
                        part,txt=live.push(audio[i:i+997],final=i+997>=len(audio)); zs.extend(part)
                    close(torch.cat(zs,1),y,'PCM end-to-end')
                    assert txt==dec.text(p.tokenizer)
                reports.append(dict(id=uid,chunk_frames=c,left_frames=l,relative_l2=float((z-y).float().norm()/y.float().norm().clamp_min(1e-8)),argmax_agreement=float((z.argmax(-1)==y.argmax(-1)).float().mean())))
    write_json(out/'parity.json',dict(status='pass',cases=reports,utterances=len(ds)))
    print('MAC PARITY PASS',len(reports),'cases',flush=True)


@torch.inference_mode()
def feature_infer(m,p,x,mode,c,l,device):
    from unified_stream import CacheSession, GreedyCTC, forward_logits
    sync(device); t=time.perf_counter(); cache=0
    if mode=='cached':
        sess=CacheSession(m,c,l); dec=GreedyCTC(m.config.pad_token_id)
        for i in range(0,x.shape[1],c):
            dec.update(sess.push(x[:,i:i+c],final=i+c>=x.shape[1])); cache=max(cache,sess.bytes())
        hyp=dec.text(p.tokenizer)
    else:
        y=forward_logits(m,x,c,l); hyp=p.batch_decode(y.argmax(-1).cpu())[0]
    sync(device)
    return hyp,time.perf_counter()-t,cache


def error_metrics(refs,hyps):
    from data import score_clean
    from jiwer import wer,cer
    out={}
    for norm,prefix in [(False,''),(True,'normalized_')]:
        r=[score_clean(x,norm) for x in refs]; h=[score_clean(x,norm) for x in hyps]
        out[prefix+'wer']=100*wer(r,h); out[prefix+'cer']=100*cer(r,h)
    return out


@torch.inference_mode()
def accuracy(a,m,p,mu,sig,data,out):
    from unified_frontend import offline_features,stream_features
    ds=cohort(data,a.split,a.limit)
    modes=[]
    for mode in a.modes.split(','):
        if mode in ('offline','offline_global'):
            modes.append((mode,0,-1 if mode=='offline' else -2))
        elif mode in ('masked','cached'):
            modes.extend((mode,frames(c),frames(l,True)) for c in numbers(a.chunks) for l in numbers(a.lefts))
        else: raise ValueError(mode)
    assert all(c>0 or mode.startswith('offline') for mode,c,l in modes)
    write_json(out/'cohort.json',[r['id'] for r in ds.rows])
    summary=[]
    for mode,c,l in modes:
        print('START',mode,c,l,len(ds),flush=True)
        rows=[]
        def run(i):
            audio,ref,uid=ds[i]
            t=time.perf_counter()
            x=(offline_features(p.feature_extractor,audio) if mode=='offline' else stream_features(p.feature_extractor,audio,mu,sig)).to(a.device)
            sync(a.device); prep=time.perf_counter()-t
            hyp,elapsed,cache=feature_infer(m,p,x,mode,c,-1 if l==-2 else l,a.device)
            return dict(id=uid,reference=ref,hypothesis=hyp,audio_seconds=len(audio)/16000,prep_seconds=prep,compute_decode_seconds=elapsed,cache_bytes=cache,**sample_memory(a.device))
        for i in range(min(a.warmup,len(ds))): run(i)
        key=f'{mode}_c{c}_l{l}'
        with (out/f'{key}.jsonl').open('w') as f:
            for i in range(len(ds)):
                r=run(i); rows.append(r); f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
                if (i+1)%25==0: print(key,i+1,len(ds),flush=True)
        dur=sum(r['audio_seconds'] for r in rows)
        res=dict(model=a.model,device=a.device,split=a.split,mode=mode,chunk_ms=c*20,left_ms=l*20 if l>=0 else l,
                 frontend='utterance_cmvn' if mode=='offline' else 'global_cmvn',utterances=len(rows),audio_hours=dur/3600,
                 compute_decode_rtf=sum(r['compute_decode_seconds'] for r in rows)/dur,
                 prep_compute_decode_rtf=sum(r['compute_decode_seconds']+r['prep_seconds'] for r in rows)/dur,
                 cache_bytes_max=max(r['cache_bytes'] for r in rows),sampled_rss_bytes_max=max(r['rss_bytes'] for r in rows),
                 **error_metrics([r['reference'] for r in rows],[r['hypothesis'] for r in rows]))
        summary.append(res); write_csv(out/'summary.csv',summary); write_json(out/'summary.json',summary)
        print('DONE',res,flush=True)


class RecomputeSession:
    """Same global frontend, offline full attention on prefix or rolling window.
    Buffered baseline commits only newest aligned adapter outputs, no stitching text.
    Prefix baseline revises full text each update. Not the existing Terada pipeline.
    """
    def __init__(self,m,p,mu,sig,c,l,mode):
        from unified_frontend import AudioFrontend
        from unified_stream import GreedyCTC
        self.m=m; self.p=p; self.front=AudioFrontend(p.feature_extractor,mu,sig)
        self.c=c; self.l=l; self.mode=mode; self.device=next(m.parameters()).device
        self.buffer=None; self.history=None; self.decoder=GreedyCTC(m.config.pad_token_id)
        self.closed=False
        if mode=='buffered' and l<0: raise ValueError('Buffered baseline requires finite left context')
    @torch.inference_mode()
    def push(self,pcm,final=False):
        from unified_stream import forward_logits,GreedyCTC
        if self.closed: raise RuntimeError('Session closed')
        x=self.front.push(pcm,final=final)
        self.buffer=x if self.buffer is None else torch.cat((self.buffer,x),1)
        parts=[]
        while self.buffer.shape[1]>=self.c or (final and self.buffer.shape[1]):
            n=min(self.c,self.buffer.shape[1]); x=self.buffer[:,:n].to(self.device); self.buffer=self.buffer[:,n:].clone()
            z=x if self.history is None else torch.cat((self.history,x),1)
            y=forward_logits(self.m,z)
            if self.mode=='prefix':
                self.decoder=GreedyCTC(self.m.config.pad_token_id); self.decoder.update(y); self.history=z
            else:
                y=y[:,-((n+1)//2):]; self.decoder.update(y)
                self.history=z[:,z.shape[1]-min(self.l,z.shape[1]):].clone()
            parts.append(y)
        self.closed=final
        return parts,self.decoder.text(self.p.tokenizer)
    def bytes(self):
        return 0 if self.history is None else self.history.numel()*self.history.element_size()


def common_prefix_len(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y: return i
    return min(len(a),len(b))


def make_audio(ds, target_s, start=0, complete=False):
    """Deterministic concatenation of real utterances, 250 ms inter-utterance silence.
    Complete=True keeps final utterance intact and returns a valid concatenated reference.
    Otherwise exact duration; no reference WER for truncated audio.
    """
    pieces=[]; refs=[]; ids=[]; n=0; target=round(target_s*16000); k=0
    while n<target:
        audio,ref,uid=ds[(start+k)%len(ds)]; audio=np.asarray(audio,np.float32)
        assert len(audio)>0 and np.isfinite(audio).all()
        if k:
            pieces.append(np.zeros(4000,np.float32)); n+=4000
        pieces.append(audio); refs.append(ref); ids.append(uid); n+=len(audio); k+=1
    x=np.concatenate(pieces)
    return (x if complete else x[:target]),(' '.join(refs) if complete else None),ids


@torch.inference_mode()
def run_audio(m,p,mu,sig,audio,mode,c,l,device,packet_ms,pace,trace=None,measure_memory=True):
    from unified_stream import GreedyCTC,forward_logits
    from unified_frontend import stream_features
    from unified_live import LiveSession
    from data import score_clean
    duration=len(audio)/16000
    packet=packet_ms*16
    if packet<=0: raise ValueError('Invalid packet duration')
    if mode=='offline':
        sess=None
    elif mode=='cached':
        sess=LiveSession(m,p,mu,sig,c,l)
    elif mode in ('prefix','buffered'):
        sess=RecomputeSession(m,p,mu,sig,c,l,mode)
    else: raise ValueError(mode)
    sync(device); t0=time.perf_counter(); first_token=first_text=first_word=None; first_token_audio=first_text_audio=first_token_compute=first_text_compute=None
    total_compute=0.; emission_times=[]; packet_times=[]; deadline_misses=0; deadlines=0; revised=updates=erased=0; prev=''; state_max=0; mem={}; last=''; emitted=0
    delimiter=getattr(p.tokenizer,'word_delimiter_token_id',None)
    # Offline waits for all audio; other modes consume identical input packets.
    for i in range(0,len(audio),len(audio) if mode=='offline' else packet):
        stop=min(len(audio),i+(len(audio) if mode=='offline' else packet)); final=stop==len(audio)
        arrival=stop/16000
        if pace=='real':
            wait=t0+arrival-time.perf_counter()
            if wait>0: time.sleep(wait)
        sync(device); begin=time.perf_counter()
        if mode=='offline':
            x=stream_features(p.feature_extractor,audio,mu,sig).to(device)
            dec=GreedyCTC(m.config.pad_token_id); dec.update(forward_logits(m,x)); last=dec.text(p.tokenizer); parts=[True]
        else:
            parts,last=sess.push(audio[i:stop],final=final); dec=sess.decoder
        sync(device); finish=time.perf_counter(); elapsed=finish-begin; total_compute+=elapsed; packet_times.append(elapsed)
        if parts: emission_times.append(elapsed); emitted+=len(parts)
        if mode!='offline' and not final:
            deadlines+=1
            if pace=='real': deadline_misses+=int(finish>t0+min(len(audio),stop+packet)/16000)
        # Raw nonblank CTC token and nonempty readable partial are distinct.
        if first_token is None and dec.ids:
            first_token=finish-t0; first_token_audio=arrival; first_token_compute=total_compute
        if first_text is None and score_clean(last):
            first_text=finish-t0; first_text_audio=arrival; first_text_compute=total_compute
        if first_word is None and score_clean(last) and (final or (delimiter is not None and delimiter in dec.ids[1:])):
            first_word=finish-t0
        changed=last!=prev
        if changed:
            updates+=1; removed=len(prev)-common_prefix_len(prev,last); revised+=int(removed>0); erased+=removed; prev=last
        if sess is not None:
            state_max=max(state_max,sess.encoder.bytes() if mode=='cached' else sess.bytes())
        if measure_memory:
            max_memory(mem,sample_memory(device))
        if trace is not None and (parts or changed or final):
            trace.write(json.dumps(dict(audio_available_s=arrival,wall_s=finish-t0,packet_compute_s=elapsed,emitted_batches=len(parts),partial=last,raw_token_count=len(dec.ids),final=final),ensure_ascii=False)+'\n')
    end=finish-t0
    return dict(audio_seconds=duration,wall_seconds=end,compute_seconds=total_compute,compute_rtf=total_compute/duration,
                wall_rtf=end/duration,ttft_s=first_token,first_text_s=first_text,first_word_boundary_s=first_word,
                audio_at_first_token_s=first_token_audio,audio_at_first_text_s=first_text_audio,
                first_token_compute_s=first_token_compute,first_text_compute_s=first_text_compute,
                final_after_audio_end_s=max(0.,end-duration) if pace=='real' else None,
                final_packet_compute_s=packet_times[-1],packet_p50_ms=1000*quantile(packet_times,.5),packet_p95_ms=1000*quantile(packet_times,.95),
                emission_packet_p50_ms=1000*quantile(emission_times,.5) if emission_times else None,
                emission_packet_p95_ms=1000*quantile(emission_times,.95) if emission_times else None,
                emitted_batches=emitted,deadline_misses=deadline_misses if pace=='real' else None,packet_deadlines=deadlines if pace=='real' else None,
                text_updates=updates,revised_updates=revised,erased_characters=erased,state_bytes_max=state_max,
                process_lifetime_peak_rss_bytes=peak_rss_bytes(),**{f'sampled_peak_{k}':v for k,v in mem.items()},hypothesis=last)


def timing(a,m,p,mu,sig,data,out):
    ds=cohort(data,'validation',0)
    modes=a.modes.split(','); cs=numbers(a.chunks); ls=numbers(a.lefts); durations=numbers(a.durations)
    assert all(c>0 for c in cs) and all(d>0 for d in durations)
    assert a.packet_ms<=min(cs), 'Audio packets should not exceed smallest chunk duration'
    configs=[(mode,c,l) for mode in modes for c in ([0] if mode=='offline' else cs) for l in ([-1] if mode=='offline' else ls)]
    rng=random.Random(42); starts=rng.sample(range(len(ds)),min(a.repeats,len(ds)))
    if len(starts)!=a.repeats: raise ValueError('Too many repeats')
    cases=[(d,rep,mode,c,l) for d in durations for rep in range(a.repeats) for mode,c,l in configs]
    rng.shuffle(cases) # balanced order not confounded with model warm-up/thermal drift
    summaries=[]; skipped=[]; warmed=set()
    with (out/'runs.jsonl').open('w') as f:
        for d,rep,mode,c,l in cases:
            if mode in ('offline','prefix') and d>a.max_dense_seconds:
                skipped.append(dict(duration=d,repeat=rep,mode=mode,chunk_ms=c,left_ms=l,reason='dense attention duration safety cap')); continue
            if mode=='buffered' and l<0:
                skipped.append(dict(duration=d,repeat=rep,mode=mode,chunk_ms=c,left_ms=l,reason='rolling window must be bounded')); continue
            audio,ref,ids=make_audio(ds,d,starts[rep],complete=a.action=='scaling')
            if mode in ('offline','prefix') and len(audio)/16000>a.max_dense_seconds:
                skipped.append(dict(duration=d,repeat=rep,mode=mode,chunk_ms=c,left_ms=l,reason='actual complete-utterance duration exceeds safety cap')); continue
            cf,lf=frames(c),frames(l,True)
            key=(mode,c,l)
            if key not in warmed:
                for _ in range(a.warmup):
                    run_audio(m,p,mu,sig,audio[:min(len(audio),32000)],mode,cf,lf,a.device,a.packet_ms,'fast',measure_memory=False)
                warmed.add(key)
            print('START',d,rep,mode,c,l,a.pace,flush=True)
            name=f'{d}s_r{rep}_{mode}_c{c}_l{l}'
            trace=(out/f'{name}.events.jsonl').open('w') if a.trace else None
            try:
                row=run_audio(m,p,mu,sig,audio,mode,cf,lf,a.device,a.packet_ms,a.pace,trace,measure_memory=not a.no_memory_samples)
            finally:
                if trace: trace.close()
            row.update(model=a.model,device=a.device,mode=mode,chunk_ms=c,left_ms=l,target_seconds=d,repeat=rep,pace=a.pace,packet_ms=a.packet_ms,recording_ids=ids)
            if ref is not None: row.update(reference=ref,**error_metrics([ref],[row['hypothesis']]))
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            summary={k:v for k,v in row.items() if k not in ('recording_ids','hypothesis','reference')}
            summaries.append(summary); write_csv(out/'summary.csv',summaries)
            print('DONE',name,'RTF',row['compute_rtf'],'TTFT',row['ttft_s'],flush=True)
    write_json(out/'skipped.json',skipped)
    print('Measured cases:',len(summaries),'Skipped:',len(skipped),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','accuracy','latency','scaling'])
    p.add_argument('--root',required=True); p.add_argument('--out',required=True)
    p.add_argument('--model',choices=['pruned303m','unified303m'],default='unified303m')
    p.add_argument('--device',choices=['cpu','mps'],default='cpu'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--split',choices=['validation','test'],default='validation'); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--modes',default=None); p.add_argument('--chunks',default='320,640,1280,2560'); p.add_argument('--lefts',default='4000')
    p.add_argument('--durations',default='1,2,5,10,20,30,60'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--packet-ms',type=int,default=40); p.add_argument('--pace',choices=['fast','real'],default='fast')
    p.add_argument('--max-dense-seconds',type=int,default=60); p.add_argument('--trace',action='store_true'); p.add_argument('--no-memory-samples',action='store_true')
    p.add_argument('--gate',help='Directory of successful matching verify run (required for benchmarks)')
    p.add_argument('--profile',action='store_true',help='Separate cProfile diagnostic; not comparable timing')
    a=p.parse_args(); a.modes=a.modes or ('offline,masked,cached' if a.action=='accuracy' else 'offline,prefix,buffered,cached')
    if a.action!='accuracy' and a.split!='validation': p.error('Use validation for verification/timing/configuration selection')
    if a.action=='verify' and a.limit and a.limit<3: p.error('Verification requires at least three real utterances')
    if a.action=='scaling' and a.pace!='fast': p.error('Scaling uses unpaced replay')
    if a.threads<1 or a.limit<0 or a.repeats<1 or a.warmup<0: p.error('Invalid count')
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta=setup(a); write_json(out/'provenance.json',meta)
    if a.action!='verify':
        if not a.gate: raise RuntimeError('Run verify first and pass --gate <verify output directory>')
        gate=Path(a.gate); g=json.loads((gate/'provenance.json').read_text())
        assert json.loads((gate/'status.json').read_text())['status']=='pass'
        parity_record=json.loads((gate/'parity.json').read_text())
        assert parity_record['status']=='pass' and parity_record['utterances']>=3
        for k in ('model','device','weights_sha256','stats_sha256','source_sha256','benchmark_sha256','torch','transformers'):
            assert g[k]==meta[k], f'Parity gate mismatch: {k}'
        assert g['original_manifest_sha256']==EXPECTED['validation']
    fn=verify if a.action=='verify' else accuracy if a.action=='accuracy' else timing
    if a.profile:
        import cProfile
        prof=cProfile.Profile(); prof.enable()
        try: fn(a,m,p,mu,sig,data,out)
        finally: prof.disable(); prof.dump_stats(str(out/'profile.prof'))
    else: fn(a,m,p,mu,sig,data,out)
    write_json(out/'status.json',{'status':'pass'})

if __name__=='__main__': main()
