"""Test cache profile against the supplied mock encoder, no checkpoints needed."""
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import cache_profile as cp

source=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(source))
ns=runpy.run_path(str(source/'test_unified_mock.py')); m=ns['m'].eval()
fe=ns['fe']; mu=np.zeros(5,np.float32); sig=np.ones(5,np.float32)
class Tok:
    word_delimiter_token_id=11
    def decode(self,ids,group_tokens=False):
        assert not group_tokens
        return ''.join(' ' if i==11 else chr(96+i) for i in ids)
p=SimpleNamespace(feature_extractor=fe,tokenizer=Tok())
if 'data' not in sys.modules: sys.modules['data']=types.SimpleNamespace(score_clean=lambda s,*args:s.strip())
from unified_stream import GreedyCTC
# Verify the optimization handles blank and repeated token boundaries.
dec=GreedyCTC(0); calls=[]
def decode(tok):
    calls.append(len(dec.ids)); return dec.text(tok)
memo=cp.DecodeMemo(dec,decode)
for ids in ([0,0],[1,1],[1,0],[1,2],[2,0],[0,0]):
    dec.update(torch.nn.functional.one_hot(torch.tensor([ids]),12).float())
    assert memo(p.tokenizer)==dec.text(p.tokenizer)
assert calls==[0,1,3],calls
wav=np.random.default_rng(11).normal(size=32003).astype(np.float32)
for c,l in [(4,0),(8,16),(32,100),(64,100)]:
    a,wa=cp.replay(m,p,mu,sig,wav,c,l,'original',True,1,0)
    b,wb=cp.replay(m,p,mu,sig,wav,c,l,'memo',True,1,0)
    comp=cp.compare(a,b); assert comp['parity']=='pass'
    assert a['decode_calls']==a['decode_requests'] and b['decode_calls']<a['decode_calls']
    assert sum(w['tokenizer_calls'] for w in wb)==b['decode_calls']
    assert abs(sum(w['audio_s'] for w in wb)-len(wav)/16000)<1e-8
    assert len(wa)==len(wb) and sum(w['emitted_chunks'] for w in wb)==b['emitted_batches']
print('CACHE PROFILE MOCK PASS (memo, blank/repeated IDs, exact packet text, cache bytes, stage counters)')
