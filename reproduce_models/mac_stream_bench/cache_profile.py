#!/usr/bin/env python3
"""Additive CPU cache profiling and exact transcript memoization A/B test."""
import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import bench


class DecodeMemo:
    """GreedyCTC.ids is append-only within a cached LiveSession.

    Reuse the exact tokenizer output only when no new collapsed ID exists.
    Never split tokenizer decoding, alter the token stream, or commit text.
    """
    def __init__(self, decoder, decode):
        self.decoder = decoder
        self.decode = decode
        self.n = -1
        self.value = None

    def __call__(self, tokenizer):
        n = len(self.decoder.ids)
        if n < self.n:
            raise RuntimeError('Append-only CTC contract violated')
        if n != self.n:
            self.value = self.decode(tokenizer)
            self.n = n
        return self.value


class Observation:
    def __init__(self, variant, diagnostic, window_s, progress_s):
        self.variant = variant
        self.diagnostic = diagnostic
        self.window_s = window_s
        self.progress_s = progress_s
        self.samples = 0
        self.bin = 0
        self.bins = defaultdict(lambda: defaultdict(float))
        self.last = None
        self.digest = hashlib.sha256()
        self.final_ids_digest = None
        self.updates = 0
        self.decode_requests = self.decode_calls = 0
        self.next_progress = progress_s
        self.start = time.perf_counter()

    def counted(self, name, fn):
        def wrapped(*args, **kw):
            row = self.bins[self.bin] if self.diagnostic else None
            t = time.perf_counter() if row is not None else None
            result = fn(*args, **kw)
            if row is not None:
                row[name + '_calls'] += 1
                row[name + '_s'] += time.perf_counter() - t
            return result
        return wrapped

    def attach(self, session):
        # No source edits or global model modifications.
        d = session.decoder
        def decode(tokenizer):
            self.decode_calls += 1
            if self.diagnostic:
                self.bins[self.bin]['decoded_ids_total'] += len(d.ids)
            return original(tokenizer)
        original = self.counted('tokenizer', d.text) if self.diagnostic else d.text
        policy = DecodeMemo(d, decode) if self.variant == 'memo' else decode
        def request(tokenizer):
            self.decode_requests += 1
            return policy(tokenizer)
        d.text = request
        if self.diagnostic:
            session.front.push = self.counted('frontend', session.front.push)
            session.encoder.push = self.counted('encoder', session.encoder.push)
            d.update = self.counted('ctc_update', d.update)

    def before(self, pcm):
        self.bin = int(self.samples / (16000 * self.window_s))
        self.samples += len(pcm)
        if self.diagnostic:
            self.bins[self.bin]['audio_s'] += len(pcm) / 16000

    def after(self, session, result, final):
        parts, text = result
        # Hash every changed hypothesis and its PCM position; equality implies
        # identical displayed text on every packet (including unchanged ones).
        if text != self.last:
            self.digest.update(json.dumps([self.samples, text], ensure_ascii=False).encode('utf-8') + b'\n')
            self.last = text
            self.updates += 1
        if final:
            self.final_ids_digest = hashlib.sha256(json.dumps(session.decoder.ids).encode()).hexdigest()
        if self.diagnostic:
            row = self.bins[self.bin]
            row['packets'] += 1
            row['emitted_chunks'] += len(parts)
            row['end_token_count'] = len(session.decoder.ids)
        if self.progress_s and self.samples / 16000 >= self.next_progress:
            print(f'  {self.variant}: {self.samples/16000:.0f}s audio processed; elapsed {time.perf_counter()-self.start:.1f}s', flush=True)
            self.next_progress += self.progress_s

    def rows(self):
        out = []
        for k, values in sorted(self.bins.items()):
            r = dict(window_start_s=k*self.window_s, **values)
            for stage in ('frontend','encoder','ctc_update','tokenizer','session'):
                r.setdefault(stage+'_calls', 0)
                r.setdefault(stage+'_s', 0.)
            r.setdefault('decoded_ids_total', 0)
            r['session_rtf'] = r['session_s']/r['audio_s']
            out.append(r)
        return out


def replay(m,p,mu,sig,audio,c,l,variant,diagnostic=False,window_s=30,progress_s=30,packet_ms=40):
    import unified_live
    original = unified_live.LiveSession
    obs = Observation(variant, diagnostic, window_s, progress_s)
    class Observed(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            obs.attach(self)
        def push(self,pcm,final=False):
            obs.before(pcm)
            t = time.perf_counter() if diagnostic else None
            result = super().push(pcm,final=final)
            if diagnostic:
                row=obs.bins[obs.bin]
                row['session_s'] += time.perf_counter()-t
                row['session_calls'] += 1
            obs.after(self,result,final)
            return result
    # bench imports LiveSession locally, so the substitution is scoped to this run.
    t=time.perf_counter()
    with patch.object(unified_live,'LiveSession',Observed):
        r=bench.run_audio(m,p,mu,sig,audio,'cached',c,l,'cpu',packet_ms,'fast')
    r.update(variant=variant,diagnostic=diagnostic,full_replay_wall_s=time.perf_counter()-t,
             decode_requests=obs.decode_requests,decode_calls=obs.decode_calls,
             hypothesis_updates=obs.updates,updates_sha256=obs.digest.hexdigest(),
             final_ids_sha256=obs.final_ids_digest)
    return r,obs.rows()


def compare(a,b):
    for key in ('hypothesis','updates_sha256','final_ids_sha256','emitted_batches','audio_seconds','state_bytes_max','decode_requests'):
        if a[key]!=b[key]:
            raise RuntimeError(f'Original/memo parity failure: {key}')
    if b['decode_calls'] > a['decode_calls']:
        raise RuntimeError('Unexpected increase in tokenizer calls')
    return dict(parity='pass',audio_seconds=a['audio_seconds'],original_rtf=a['compute_rtf'],memo_rtf=b['compute_rtf'],
                compute_speedup=a['compute_seconds']/b['compute_seconds'],
                wall_speedup=a['full_replay_wall_s']/b['full_replay_wall_s'],
                original_decode_calls=a['decode_calls'],memo_decode_calls=b['decode_calls'],
                decode_call_reduction_pct=100*(1-b['decode_calls']/a['decode_calls']),
                cache_bytes=a['state_bytes_max'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True); ap.add_argument('--gate',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--durations',default='120,600'); ap.add_argument('--chunks',default='1280'); ap.add_argument('--left',type=int,default=2000)
    ap.add_argument('--threads',type=int,default=4); ap.add_argument('--repeats',type=int,default=1)
    ap.add_argument('--window-s',type=int,default=30); ap.add_argument('--progress-s',type=int,default=30)
    ap.add_argument('--diagnostic',action='store_true',help='Add per-stage timers; diagnostic timings only')
    a=ap.parse_args(); a.model='unified303m'; a.device='cpu'; a.split='validation'
    dsizes=bench.numbers(a.durations); chunks=bench.numbers(a.chunks)
    if min(dsizes)<=0 or min(chunks)<40 or a.left<0 or a.repeats<1 or a.threads<1 or a.window_s<1 or a.progress_s<0:
        ap.error('Invalid duration, chunk, context or count')
    for c in chunks: bench.frames(c)
    l=bench.frames(a.left)
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta=bench.setup(a)
    gate=Path(a.gate); g=json.loads((gate/'provenance.json').read_text()); parity=json.loads((gate/'parity.json').read_text())
    if json.loads((gate/'status.json').read_text())['status']!='pass' or parity['status']!='pass' or parity['utterances']<3:
        raise RuntimeError('Successful checkpoint parity gate required')
    for key in ('model','device','weights_sha256','stats_sha256','source_sha256','benchmark_sha256','torch','transformers','original_manifest_sha256'):
        if g[key]!=meta[key]: raise RuntimeError('Gate mismatch: '+key)
    meta['profile_sha256']=bench.sha(Path(__file__)); bench.write_json(out/'provenance.json',meta)
    ds=bench.cohort(data,'validation',0)
    starts=random.Random(42).sample(range(len(ds)),a.repeats)
    runs=[]; windows=[]; pairs=[]
    for c_ms in chunks:
        c=bench.frames(c_ms)
        # Symmetric warmup outside measured cases.
        warm,_,_=bench.make_audio(ds,2,starts[0],complete=False)
        for variant in ('original','memo'):
            replay(m,p,mu,sig,warm,c,l,variant,progress_s=0)
        for j,d in enumerate(dsizes):
            for rep,start in enumerate(starts):
                audio,ref,ids=bench.make_audio(ds,d,start,complete=True)
                order=('original','memo') if (j+rep)%2==0 else ('memo','original')
                result={}
                for variant in order:
                    print('START',d,rep,c_ms,variant,'diagnostic' if a.diagnostic else 'A/B',flush=True)
                    r,w=replay(m,p,mu,sig,audio,c,l,variant,a.diagnostic,a.window_s,a.progress_s)
                    keys=dict(target_seconds=d,repeat=rep,chunk_ms=c_ms,left_ms=a.left,variant=variant)
                    r.update(keys,recording_ids=ids,**bench.error_metrics([ref],[r['hypothesis']]))
                    result[variant]=r
                    runs.append({k:v for k,v in r.items() if k not in ('hypothesis','recording_ids')})
                    windows.extend([dict(**keys,**x) for x in w])
                    bench.write_json(out/f'{d}s_r{rep}_c{c_ms}_{variant}.json',r)
                    bench.write_csv(out/'runs.csv',runs); bench.write_csv(out/'windows.csv',windows)
                    print('DONE',variant,'RTF',r['compute_rtf'],'decodes',r['decode_calls'],'/',r['decode_requests'],flush=True)
                pair=compare(result['original'],result['memo']); pair.update(target_seconds=d,repeat=rep,chunk_ms=c_ms,left_ms=a.left)
                pairs.append(pair); bench.write_csv(out/'comparison.csv',pairs)
                print('EXACT REPLAY PARITY PASS',pair,flush=True)
    bench.write_json(out/'status.json',{'status':'pass','pairs':len(pairs)})

if __name__=='__main__': main()
