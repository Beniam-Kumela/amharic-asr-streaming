#!/usr/bin/env python3
"""Matched FP32 offline/cached TTFT on the original MLX port. Additive only."""
import argparse
import gc
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch


def offline_logits(port, x):
    # A single complete sequence, no prior state: all keys are visible.
    # left=0 retains no attention history; it does not mask the current block.
    import numpy as np
    return port.logits(port.mx.array(np.asarray(x, dtype=np.float32)), 0, {})


def replay(port, p, mu, sig, audio, mode, c, l):
    import bench
    import unified_stream
    import unified_live
    import numpy as np
    from mlx_stream import Live, Decoder
    if mode == 'offline':
        class OfflineDecoder:
            def __init__(self, blank):
                self.decoder = Decoder(blank, p.tokenizer)
            @property
            def ids(self):
                return self.decoder.ids
            def update(self, logits):
                raw = port.mx.argmax(logits, axis=-1)
                port.mx.eval(raw)
                self.decoder.update(np.asarray(raw))
            def text(self, tokenizer):
                return self.decoder.text()
        with patch.object(unified_stream, 'forward_logits', lambda m, x: offline_logits(port, x.numpy())), \
             patch.object(unified_stream, 'GreedyCTC', OfflineDecoder):
            from types import SimpleNamespace
            model_stub = SimpleNamespace(config=SimpleNamespace(pad_token_id=port.blank))
            return bench.run_audio(model_stub, p, mu, sig, audio, 'offline', 0, -1, 'cpu', 40, 'fast', measure_memory=False)
    if mode != 'cached':
        raise ValueError(mode)
    class Bridge(Live):
        def __init__(self, *unused):
            super().__init__(port, p, mu, sig, c, l)
        def push(self, pcm, final=False):
            count, text = super().push(pcm, final)
            return [True] * count, text
    with patch.object(unified_live, 'LiveSession', Bridge):
        return bench.run_audio(None, p, mu, sig, audio, 'cached', c, l, 'cpu', 40, 'fast', measure_memory=False)


def verify_offline(m, port, p, mu, sig, ds, starts, out):
    import bench
    import numpy as np
    import torch
    from unified_frontend import stream_features
    from unified_stream import forward_logits, GreedyCTC
    from mlx_stream import Decoder
    rows = []
    with torch.inference_mode():
        for rep, start in enumerate(starts[:3]):
            audio, _, _ = bench.make_audio(ds, 5, start, complete=False)
            x = stream_features(p.feature_extractor, audio, mu, sig)
            # Both odd and even frame counts plus a longer sequence.
            for n in (31, 32, x.shape[1]):
                v = x[:, :n].contiguous()
                y = forward_logits(m, v).detach().cpu().numpy()
                z = offline_logits(port, v.numpy())
                port.mx.eval(z)
                z = np.asarray(z)
                if y.shape != z.shape or not np.isfinite(z).all():
                    raise RuntimeError('Offline MLX output shape/nonfinite mismatch')
                err = float(np.linalg.norm(y-z) / max(np.linalg.norm(y), 1e-8))
                equal = bool(np.array_equal(y.argmax(-1), z.argmax(-1)))
                td = GreedyCTC(m.config.pad_token_id); td.update(torch.from_numpy(y))
                md = Decoder(port.blank, p.tokenizer); md.update(z.argmax(-1))
                text_equal = td.ids == md.ids and td.text(p.tokenizer) == md.text()
                r = dict(repeat=rep, frames=int(v.shape[1]), relative_l2=err, exact_raw_argmax=equal, exact_decoding=text_equal)
                rows.append(r); bench.write_csv(out/'offline_parity.csv', rows)
                print('OFFLINE PARITY', r, flush=True)
                if err > 3e-4 or not equal or not text_equal:
                    raise RuntimeError('Offline FP32 parity failed; inspect offline_parity.csv')
    bench.write_json(out/'offline_parity.json', dict(status='pass', cases=len(rows), max_relative_l2=max(r['relative_l2'] for r in rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','gate','mlx-gate','out'):
        ap.add_argument('--'+key, required=True)
    ap.add_argument('--durations', default='1,2,3,4,5,6,8,10,20,30')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--warmup', type=int, default=5)
    a = ap.parse_args(); a.model='unified303m'; a.device='cpu'; a.split='validation'
    if sys.platform != 'darwin': ap.error('Run on Apple Silicon macOS')
    if a.repeats < 3 or a.threads < 1 or a.warmup < 1: ap.error('Invalid counts')
    import bench
    import mlx_stage as base
    import mlx.core as mx
    from mlx_stream import Port
    durations = bench.numbers(a.durations)
    if len(set(durations)) != len(durations) or any(not 1 <= d <= 30 for d in durations): ap.error('Unique durations 1-30 s required')
    out = Path(a.out).expanduser().resolve(); out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu); z=mx.ones((4,4)); mx.eval(z@z)
    m,p,mu,sig,data,meta = bench.setup(a); base.require_cpu_gate(a,meta)
    signature = base.signature(meta,mx); g=Path(a.mlx_gate)
    if json.loads((g/'status.json').read_text())['status'] != 'pass' or json.loads((g/'provenance.json').read_text()) != signature:
        raise RuntimeError('Existing MLX streaming parity gate mismatch')
    port=Port(m,mx)
    ds=bench.cohort(data,'validation',0)
    rng=random.Random(42); starts=rng.sample(range(len(ds)),a.repeats)
    bench.write_json(out/'provenance.json',dict(cpu_setup=meta, mlx=signature, runner_sha256=bench.sha(Path(__file__)), starts=starts, chunk_ms=1280,left_ms=2000,packet_ms=40,pace='fast', exact_duration=True))
    verify_offline(m,port,p,mu,sig,ds,starts,out)
    del m; gc.collect()
    if hasattr(mx,'clear_cache'): mx.clear_cache()
    c,l=bench.frames(1280),bench.frames(2000)
    cases=[(d,rep,mode) for d in durations for rep in range(a.repeats) for mode in ('offline','cached')]
    rng.shuffle(cases)
    rows=[]; warmed=set()
    with (out/'runs.jsonl').open('x') as f:
        for d,rep,mode in cases:
            audio,_,ids=bench.make_audio(ds,d,starts[rep],complete=False)
            assert len(audio)==d*16000
            if mode not in warmed:
                for _ in range(a.warmup): replay(port,p,mu,sig,audio[:32000],mode,c,l)
                warmed.add(mode)
            r=replay(port,p,mu,sig,audio,mode,c,l)
            r.update(model=a.model,device='mlx_gpu',mode=mode,chunk_ms=0 if mode=='offline' else 1280,left_ms=-1 if mode=='offline' else 2000,target_seconds=d,repeat=rep,pace='fast',packet_ms=40,recording_ids=ids)
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            rows.append({k:v for k,v in r.items() if k not in ('recording_ids','hypothesis')})
            bench.write_csv(out/'summary.csv',rows)
            print('DONE',d,rep,mode,'RTF',r['compute_rtf'],'TTFT',r['ttft_s'],flush=True)
    bench.write_json(out/'status.json',dict(status='pass',cases=len(rows),expected=len(cases),weight_bytes=port.weight_bytes))
    print('MLX TTFT COMPLETE',len(rows),flush=True)

if __name__=='__main__': main()
