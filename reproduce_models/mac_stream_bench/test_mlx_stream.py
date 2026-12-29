"""Structural parity test. Native MLX on Mac; explicit algebra-only mode elsewhere."""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mlx_stream import Port, Session, Live

class Algebra:
    """Test-only NumPy/Torch operation adapter; never used by native runner."""
    float32=np.float32
    array=staticmethod(np.array); concatenate=staticmethod(np.concatenate)
    zeros=staticmethod(np.zeros); zeros_like=staticmethod(np.zeros_like)
    arange=staticmethod(np.arange); clip=staticmethod(np.clip); split=staticmethod(np.split)
    take_along_axis=staticmethod(np.take_along_axis); argmax=staticmethod(np.argmax)
    maximum=staticmethod(np.maximum); tanh=staticmethod(np.tanh)
    sigmoid=staticmethod(lambda x: torch.sigmoid(torch.from_numpy(x.copy())).numpy())
    erf=staticmethod(lambda x: torch.erf(torch.from_numpy(x.copy())).numpy())
    eval=staticmethod(lambda *args: None)
    softmax=staticmethod(lambda x,axis: torch.softmax(torch.from_numpy(x.copy()),dim=axis).numpy())
    fast=SimpleNamespace(layer_norm=lambda x,w,b,eps:F.layer_norm(torch.from_numpy(x.copy()),(x.shape[-1],),torch.from_numpy(w.copy()) if w is not None else None,torch.from_numpy(b.copy()) if b is not None else None,eps).numpy())
    @staticmethod
    def conv1d(x,w,stride=1,padding=0,dilation=1,groups=1):
        return F.conv1d(torch.from_numpy(x.copy()).transpose(1,2),torch.from_numpy(w.copy()).transpose(1,2),stride=stride,padding=padding,dilation=dilation,groups=groups).transpose(1,2).numpy()

class FF(nn.Module):
    def __init__(self,d,h):
        super().__init__(); self.intermediate_dense=nn.Linear(d,h); self.intermediate_act_fn=nn.SiLU(); self.output_dense=nn.Linear(h,d)
    def forward(self,x):return self.output_dense(self.intermediate_act_fn(self.intermediate_dense(x)))

class Projection(nn.Module):
    def __init__(self):super().__init__(); self.layer_norm=nn.LayerNorm(10); self.projection=nn.Linear(10,16)
    def forward(self,x):return self.projection(self.layer_norm(x)),x

class FE:
    pass
class SeamlessM4TFeatureExtractor:
    sampling_rate=16000; stride=2; num_mel_bins=5
    def _extract_fbank_features(self,x): return np.stack([x[i:i+400].reshape(5,80).mean(1) for i in range(0,len(x)-399,160)])
class Tok:
    def decode(self,ids,group_tokens=False):return ' '.join(map(str,ids))


def mock(source):
    # Reuse class definitions from the original structural fixture, without
    # executing the fixture's training/gradient section or modifying it.
    import ast
    tree=ast.parse((source/'test_unified_mock.py').read_text())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    ns=dict(torch=torch,nn=nn,F=F,SimpleNamespace=SimpleNamespace,D=16)
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(source/'test_unified_mock.py'),'exec'),ns)
    m=ns['Model'](); b=m.wav2vec2_bert; b.feature_projection=Projection()
    for i,l in enumerate(b.encoder.layers): l.ffn1=FF(16,17+i*3); l.ffn2=FF(16,25+i*5)
    b.intermediate_ffn=FF(16,23); a=b.adapter; a.proj=nn.Linear(16,16); a.proj_layer_norm=nn.LayerNorm(16); a.layers[0].ffn=FF(16,19)
    return m.eval()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('source',type=Path); ap.add_argument('--algebra-only',action='store_true'); a=ap.parse_args()
    sys.path.insert(0,str(a.source)); from unified_stream import CacheSession, forward_logits
    from unified_live import LiveSession
    torch.set_num_threads(1); torch.manual_seed(42)
    if a.algebra_only: mx=Algebra(); model=mock(a.source)
    else:
        import mlx.core as mx
        from transformers import Wav2Vec2BertConfig,Wav2Vec2BertForCTC
        from model import compact
        from unified_stream import check_model
        mx.set_default_device(mx.gpu)
        cfg=Wav2Vec2BertConfig(hidden_size=32,output_hidden_size=32,feature_projection_input_dim=10,num_attention_heads=4,num_hidden_layers=3,intermediate_size=64,conv_depthwise_kernel_size=5,add_adapter=True,num_adapter_layers=1,adapter_kernel_size=3,adapter_stride=2,position_embeddings_type='relative_key',left_max_position_embeddings=16,right_max_position_embeddings=8,vocab_size=20,pad_token_id=0,apply_spec_augment=False,layerdrop=0.,hidden_dropout=0.,attention_dropout=0.,activation_dropout=0.,feat_proj_dropout=0.,final_dropout=0.,conformer_conv_dropout=0.)
        model=Wav2Vec2BertForCTC(cfg); compact(model,{'layers':[{'ffn1':list(range(17+i*3)),'ffn2':list(range(31+i*5)),'heads':list(range(i+1)),'conv':i!=1} for i in range(3)]}); check_model(model); model.eval()
    port=Port(model,mx); cases=0
    with torch.inference_mode():
        for n in (1,2,7,16,33,64,69):
            x=torch.randn(1,n,10)
            for c in (2,8,16,32):
                for l in (0,6,16,-1):
                    ref=forward_logits(model,x,c,l).numpy(); s=Session(port,c,l); t=CacheSession(model,c,l); got=[]
                    for i in range(0,n,c):
                        v=x[:,i:i+c]; end=i+c>=n; got.append(np.asarray(s.push(v.numpy(),final=end))); t.push(v,final=end)
                        assert s.bytes()==t.bytes()
                    np.testing.assert_allclose(np.concatenate(got,axis=1),ref,rtol=3e-4,atol=3e-4); cases+=1
        p=SimpleNamespace(feature_extractor=SeamlessM4TFeatureExtractor(),tokenizer=Tok()); mu=np.zeros(5,np.float32); sig=np.ones(5,np.float32)
        wav=np.random.default_rng(5).normal(size=17001).astype(np.float32)
        for c in (4,16,32):
            t=LiveSession(model,p,mu,sig,c,16); s=Live(port,p,mu,sig,c,16)
            for i in range(0,len(wav),137):
                final=i+137>=len(wav); parts,text=t.push(wav[i:i+137],final=final); count,other=s.push(wav[i:i+137],final=final)
                assert len(parts)==count and text==other and t.decoder.ids==s.decoder.ids
    print(('ALGEBRA ONLY' if a.algebra_only else 'NATIVE MLX GPU')+' SELFTEST PASS',cases,'cache cases + 3 PCM replays')

if __name__=='__main__': main()
