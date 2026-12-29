"""Dependency-light algebra tests: unequal heads/FFN widths, missing conv, CTC and frontend."""
import torch, numpy as np
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace
from unified_stream import forward_logits, CacheSession, GreedyCTC, attention
from unified_frontend import AudioFrontend, stream_features
from unified_job import ctc, consistency

torch.manual_seed(9); torch.set_num_threads(1)
D=16
class Att(nn.Module):
    def __init__(self,h,rel=True):
        super().__init__(); self.num_heads=h; self.head_size=4; self.position_embeddings_type='relative_key' if rel else None
        self.linear_q=nn.Linear(D,h*4); self.linear_k=nn.Linear(D,h*4); self.linear_v=nn.Linear(D,h*4); self.linear_out=nn.Linear(h*4,D); self.dropout=nn.Identity()
        if rel: self.left_max_position_embeddings=9; self.right_max_position_embeddings=4; self.distance_embedding=nn.Embedding(14,4)
class Conv(nn.Module):
    def __init__(self):
        super().__init__(); self.layer_norm=nn.LayerNorm(D); self.pointwise_conv1=nn.Conv1d(D,2*D,1,bias=False); self.glu=nn.GLU(1); self.depthwise_conv=nn.Conv1d(D,D,5,groups=D,bias=False); self.depthwise_layer_norm=nn.LayerNorm(D); self.activation=nn.SiLU(); self.pointwise_conv2=nn.Conv1d(D,D,1,bias=False); self.dropout=nn.Identity()
    def forward(self,x):
        y=self.glu(self.pointwise_conv1(self.layer_norm(x).transpose(1,2))); y=self.depthwise_conv(F.pad(y,(4,0))); y=self.depthwise_layer_norm(y.transpose(1,2)).transpose(1,2); return self.pointwise_conv2(self.activation(y)).transpose(1,2)
class ZeroConv(nn.Module):
    def forward(self,x):return torch.zeros_like(x)
class Layer(nn.Module):
    def __init__(self,h,w,conv):
        super().__init__(); self.ffn1=nn.Sequential(nn.Linear(D,w),nn.SiLU(),nn.Linear(w,D)); self.ffn2=nn.Sequential(nn.Linear(D,w+3),nn.SiLU(),nn.Linear(w+3,D)); self.self_attn=Att(h); self.self_attn_dropout=nn.Identity(); self.conv_module=Conv() if conv else ZeroConv()
        for k in ('ffn1_layer_norm','ffn2_layer_norm','self_attn_layer_norm','final_layer_norm'):setattr(self,k,nn.LayerNorm(D))
class Proj(nn.Module):
    def __init__(self):super().__init__(); self.lin=nn.Linear(10,D)
    def forward(self,x):return self.lin(x),x
class Adapter(nn.Module):
    def __init__(self):
        super().__init__(); self.proj=None; l=nn.Module(); self.layers=nn.ModuleList([l]); l.residual_conv=nn.Conv1d(D,2*D,3,stride=2,padding=1); l.self_attn_conv=nn.Conv1d(D,2*D,3,stride=2,padding=1); l.self_attn=Att(4,False); l.self_attn_dropout=nn.Identity(); l.ffn=nn.Linear(D,D)
        for k in ('residual_layer_norm','self_attn_layer_norm','ffn_layer_norm'):setattr(l,k,nn.LayerNorm(D))
class Model(nn.Module):
    def __init__(self):
        super().__init__(); b=self.wav2vec2_bert=nn.Module(); b.feature_projection=Proj(); b.encoder=nn.Module(); b.encoder.layers=nn.ModuleList([Layer(3,23,True),Layer(1,11,False),Layer(2,19,True)]); b.encoder.dropout=nn.Identity(); b.intermediate_ffn=None; b.adapter=Adapter(); self.dropout=nn.Identity(); self.lm_head=nn.Linear(D,12); self.config=SimpleNamespace(pad_token_id=0)

m=Model().eval(); a=m.wav2vec2_bert.encoder.layers[0].self_attn
with torch.inference_mode():
    x=torch.randn(1,17,D); q=a.linear_q(x).reshape(1,17,3,4).transpose(1,2); k=a.linear_k(x).reshape(1,17,3,4).transpose(1,2); v=a.linear_v(x).reshape(1,17,3,4).transpose(1,2); ar=torch.arange(17); r=a.distance_embedding((ar[None,:]-ar[:,None]).clamp(-9,4)+9); ref=a.linear_out((((q@k.transpose(-1,-2)+torch.einsum('bhld,lrd->bhlr',q,r))/2).softmax(-1)@v).transpose(1,2).reshape(1,17,12)); torch.testing.assert_close(attention(a,x,0,-1),ref,atol=1e-6,rtol=1e-5)
    for t in (1,2,7,16,33,64,69):
        x=torch.randn(1,t,10)
        for c in (2,8,16,32):
            for l in (0,6,16,-1):
                full=forward_logits(m,x,c,l); sess=CacheSession(m,c,l); out=torch.cat([sess.push(x[:,i:i+c],final=i+c>=t) for i in range(0,t,c)],1); torch.testing.assert_close(out,full,atol=2e-6,rtol=1e-5)
                if t>c: torch.testing.assert_close(forward_logits(m,x[:,:c],c,l),full[:,:c//2],atol=2e-6,rtol=1e-5)
                if l>=0: assert sess.cache[0]['attn']['k'].shape[2]<=l
                assert out.shape[1]==(t+1)//2
    g=GreedyCTC(0); ids=torch.tensor([[1,1,0,1,2,2,0,2]]); z=F.one_hot(ids,12).float(); g.update(z[:,:2]); g.update(z[:,2:5]); g.update(z[:,5:]); assert g.ids==[1,1,2,2]
    # Fixed-stat frontend with synthetic frame-local feature extractor.
    class SeamlessM4TFeatureExtractor:
        sampling_rate=16000; stride=2; num_mel_bins=5
        def _extract_fbank_features(self,x):return np.stack([x[i:i+400].reshape(5,80).mean(1) for i in range(0,len(x)-399,160)])
    fe=SeamlessM4TFeatureExtractor(); wav=np.random.default_rng(5).normal(size=17001).astype(np.float32); mu=np.zeros(5); sig=np.ones(5); f=AudioFrontend(fe,mu,sig); parts=[f.push(wav[i:i+137],final=i+137>=len(wav)) for i in range(0,len(wav),137)]; torch.testing.assert_close(torch.cat(parts,1),stream_features(fe,wav,mu,sig))
m.train(); x=torch.randn(1,33,10); o=forward_logits(m,x); s=forward_logits(m,x,8,6); y=torch.tensor([2,3,3,4,6]); lo,ok=ctc(o,y,0); ls,ok2=ctc(s,y,0); assert ok and ok2; loss=lo*.5+ls+.1*consistency(s,o); loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()); assert torch.isfinite(loss)
print('UNIFIED MOCK PASS (attention reference, 112 cache cases, prefix invariance, frontend, CTC, gradients)')
