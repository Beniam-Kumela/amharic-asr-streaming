"""Exercise new benchmark logic using the upstream mock model; no weights needed."""
import sys, runpy, types, tempfile, io, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import bench

source=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(source))
ns=runpy.run_path(str(source/'test_unified_mock.py'))
m=ns['m'].eval()
fe=ns['fe']; mu=np.zeros(5,np.float32); sig=np.ones(5,np.float32)
# Lightweight tokenizer shim (test only), avoids downloading a tokenizer.
class Tok:
    word_delimiter_token_id=11
    def decode(self,ids,group_tokens=False):
        assert not group_tokens
        return ''.join(' ' if i==11 else chr(96+i) for i in ids)
p=SimpleNamespace(feature_extractor=fe,tokenizer=Tok())
# Stub only normalization in isolated tests (real runner imports supplied data.py).
if 'data' not in sys.modules:
    sys.modules['data']=types.SimpleNamespace(score_clean=lambda s,*args:s.strip())
from unified_stream import forward_logits,GreedyCTC
from unified_frontend import stream_features
from unified_live import LiveSession
assert bench.frames(80)==4 and bench.frames(1000)==50 and bench.frames(-1,True)==-1
try: bench.frames(20); raise AssertionError('Expected invalid adapter alignment')
except ValueError: pass
assert bench.common_prefix_len('abc','abx')==2
wav=np.random.default_rng(11).normal(size=16003).astype(np.float32)
with torch.inference_mode():
    x=stream_features(fe,wav,mu,sig)
    for c,l in ((4,16),(8,0),(16,32),(32,-1)):
        expected=GreedyCTC(0); expected.update(forward_logits(m,x,c,l))
        buf=io.StringIO()
        row=bench.run_audio(m,p,mu,sig,wav,'cached',c,l,'cpu',40,'fast',buf,measure_memory=False)
        assert row['hypothesis']==expected.text(p.tokenizer)
        assert row['compute_seconds']>=0 and row['compute_rtf']>=0
        assert row['state_bytes_max']>0
        events=[json.loads(s) for s in buf.getvalue().splitlines()]
        assert events[-1]['final'] and all(e['wall_s']>=0 for e in events)
    for mode in ('offline','prefix','buffered'):
        row=bench.run_audio(m,p,mu,sig,wav,mode,8,16,'cpu',40,'fast',measure_memory=False)
        if mode in ('offline','prefix'):
            expected=GreedyCTC(0); expected.update(forward_logits(m,x)); assert row['hypothesis']==expected.text(p.tokenizer)
        if mode=='buffered': assert row['state_bytes_max']<=16*x.shape[-1]*x.element_size()
    # Actual audio pacing, not simulated formula.
    row=bench.run_audio(m,p,mu,sig,wav[:1600],'cached',4,16,'cpu',40,'real',measure_memory=False)
    assert row['wall_seconds']>=.099 and row['final_after_audio_end_s']>=0
    # Same source audio and deterministic sequence; exact latency vs complete scaling.
    ds=[(wav,'ref a','a'),(wav,'ref b','b')]
    audio,ref,ids=bench.make_audio(ds,2,start=0,complete=False); assert len(audio)==32000 and ref is None
    audio,ref,ids=bench.make_audio(ds,2,start=0,complete=True); assert len(audio)>=32000 and ref=='ref a ref b'
print('MAC BENCH MOCK PASS (PCM, streaming output, recompute baselines, alignment, real pacing, deterministic audio)')
