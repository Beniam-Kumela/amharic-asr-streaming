"""Native MLX packed-kernel test, or explicit CPU algebra-only dispatch test."""
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from quant_policy_search import SearchPort
from test_mlx_stream import Algebra

class AlgebraQuant(Algebra):
    float16=np.float16
    # Fake packed weights: numerical/dispatch test only, not storage or kernel validation.
    @staticmethod
    def quantize(w,group_size,bits):
        a=w.astype(np.float32).reshape(w.shape[0],-1,group_size)
        lo=a.min(-1,keepdims=True); hi=a.max(-1,keepdims=True)
        s=np.maximum((hi-lo)/(2**bits-1),1e-8)
        q=np.rint((a-lo)/s).clip(0,2**bits-1)
        return q.astype(np.uint8),s,lo
    @staticmethod
    def dequantize(w,s,b,group_size,bits):
        return (w*s+b).reshape(w.shape[0],-1).astype(np.float16)
    @staticmethod
    def quantized_matmul(x,w,s,b,transpose,group_size,bits):
        assert transpose
        return x@AlgebraQuant.dequantize(w,s,b,group_size,bits).T

class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.config=SimpleNamespace(pad_token_id=0)
        self.wav2vec2_bert=nn.Module(); b=self.wav2vec2_bert
        b.encoder=nn.Module(); b.encoder.layers=nn.ModuleList(); b.intermediate_ffn=None
        b.adapter=nn.Module(); b.adapter.proj=None
        b.feature_projection=nn.Module(); b.feature_projection.projection=nn.Linear(77,48)
        self.probe=nn.Linear(77,48); self.lm_head=nn.Linear(48,12)
        self.point=nn.Conv1d(77,48,1); self.adapter=nn.Conv1d(77,48,3,stride=2,bias=False)
        self.dilated=nn.Conv1d(77,48,3,stride=2,dilation=2)
        self.depth=nn.Conv1d(77,77,3,groups=77)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algebra-only',action='store_true'); a=ap.parse_args()
    if a.algebra_only: mx=AlgebraQuant()
    else:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
    torch.set_num_threads(1); torch.manual_seed(42)
    model=Tiny().eval(); rng=np.random.default_rng(42)
    x_np=rng.normal(size=(1,9,77)).astype(np.float16); x=mx.array(x_np)
    cases=0
    for group in (32,64,128):
        for policy in ('linear','pointwise','denseconv'):
            for prec in ('int4','int8'):
                p=SearchPort(model,mx,prec,group,policy)
                assert 'probe' in p.packed and 'lm_head' not in p.packed and 'depth' not in p.packed
                assert ('point' in p.packed)==(policy!='linear')
                assert ('adapter' in p.packed)==(policy=='denseconv')
                assert ('dilated' in p.packed)==(policy=='denseconv')
                assert 'wav2vec2_bert.feature_projection.projection' not in p.packed
                for n in ('probe','point','adapter','dilated','depth'):
                    mod=getattr(model,n); w=mod.weight.detach().numpy().astype(np.float16)
                    if n in p.packed:
                        qw,qs,qb,pad,bits,kind=p.packed[n]
                        deq=mx.dequantize(qw,qs,qb,group_size=group,bits=bits); mx.eval(deq)
                        orig=mod.in_features if n=='probe' else mod.in_channels*mod.kernel_size[0]
                        w=np.asarray(deq)[:,:orig].copy()
                        if n!='probe': w=w.reshape(mod.out_channels,mod.kernel_size[0],mod.in_channels).transpose(0,2,1).copy()
                    bias=mod.bias.detach().numpy().astype(np.float16) if mod.bias is not None else None
                    xt=torch.from_numpy(x_np.astype(np.float32)); wt=torch.from_numpy(w.astype(np.float32)); bt=None if bias is None else torch.from_numpy(bias.astype(np.float32))
                    if n=='probe': y=p.linear(x,n); ref=F.linear(xt,wt,bt)
                    else: y=p.conv(x,n); ref=F.conv1d(xt.transpose(1,2),wt,bt,stride=mod.stride,dilation=mod.dilation,groups=mod.groups).transpose(1,2)
                    mx.eval(y); got=np.asarray(y).astype(np.float32)
                    assert np.isfinite(got).all()
                    np.testing.assert_allclose(got,ref.numpy(),rtol=.035,atol=.02); cases+=1
    p=SearchPort(model,mx,'int4',64,'denseconv',keep_fp16='^point$',int8_regex='^probe$')
    assert 'point' not in p.packed and p.packed['probe'][4]==8 and p.packed['adapter'][4]==4
    for kw in ({'keep_fp16':'nonexistent'},{'int8_regex':'nonexistent'}):
        try: SearchPort(model,mx,'int4',64,'denseconv',**kw)
        except ValueError: pass
        else: raise AssertionError('Missing regex match not rejected')
    print(('ALGEBRA ONLY' if a.algebra_only else 'NATIVE MLX')+' QUANT POLICY SELFTEST PASS',cases,'operator cases + mixed-policy checks')
if __name__=='__main__': main()
