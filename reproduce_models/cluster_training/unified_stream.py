"""Unified full-context and chunked W2v-BERT, using original compact weights.
Targets Transformers 4.51.3 relative_key, one k3/s2/p1 adapter. Batch 1.
No new trainable parameters. Cache objects are per-session and inference-only.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def check_model(m):
    import transformers
    if transformers.__version__ != '4.51.3': raise RuntimeError('Expected Transformers 4.51.3')
    b=m.wav2vec2_bert
    assert m.config.position_embeddings_type=='relative_key'
    assert b.adapter is not None and len(b.adapter.layers)==1
    a=b.adapter.layers[0]
    for c in (a.residual_conv,a.self_attn_conv):
        assert (c.kernel_size,c.stride,c.padding,c.dilation,c.groups)==((3,),(2,),(1,),(1,),1)
    assert a.self_attn.position_embeddings_type is None
    for l in b.encoder.layers:
        assert l.self_attn.position_embeddings_type=='relative_key'
        c=l.conv_module
        if hasattr(c,'depthwise_conv'):
            assert c.depthwise_conv.stride==(1,) and c.depthwise_conv.padding==(0,) and c.depthwise_conv.dilation==(1,)
        else: assert type(c).__name__=='ZeroConv'
    m.config.layerdrop=0.; m.config.apply_spec_augment=False
    b.adapter.layerdrop=0.
    if hasattr(b,'masked_spec_embed'): b.masked_spec_embed.requires_grad_(False)


def mask_for(n,chunk,left,device):
    if not chunk: return None
    i=torch.arange(n,device=device); start=(i//chunk)*chunk
    allowed=i[None,:]<start[:,None]+chunk
    if left>=0: allowed=allowed & (i[None,:]>=start[:,None]-left)
    return allowed


def attention(a,x,chunk,left,state=None):
    """Relative scores via compact distance table (no T*T*head_dim tensor)."""
    B,T,_=x.shape; H,D=a.num_heads,a.head_size
    def project(p): return p(x).reshape(B,T,H,D).transpose(1,2)
    q,k,v=project(a.linear_q),project(a.linear_k),project(a.linear_v)
    if state is not None and 'k' in state:
        k=torch.cat((state['k'],k),2); v=torch.cat((state['v'],v),2)
    past=k.shape[2]-T
    s=(q @ k.transpose(-1,-2))/math.sqrt(D)
    if a.position_embeddings_type=='relative_key':
        # Consecutive keys [past context, current chunk]; absolute offset cancels.
        i=torch.arange(T,device=x.device)+past; j=torch.arange(k.shape[2],device=x.device)
        idx=(j[None,:]-i[:,None]).clamp(-a.left_max_position_embeddings,a.right_max_position_embeddings)+a.left_max_position_embeddings
        r=q @ a.distance_embedding.weight.to(q.dtype).T
        s=s+r.gather(-1,idx[None,None].expand(B,H,-1,-1))/math.sqrt(D)
    elif a.position_embeddings_type is not None: raise ValueError('Unsupported positional scheme')
    if state is None:
        allowed=mask_for(T,chunk,left,x.device)
        if allowed is not None: s=s.masked_fill(~allowed, float('-inf'))
    else:
        assert chunk>0 and T<=chunk and (left<0 or past<=left)
        # No future chunk has arrived. Cache only the most recent left frames.
        keep=k.shape[2] if left<0 else min(left,k.shape[2])
        state['k']=k[:,:,k.shape[2]-keep:].contiguous().clone()
        state['v']=v[:,:,v.shape[2]-keep:].contiguous().clone()
    p=a.dropout(s.softmax(-1)); y=(p @ v).transpose(1,2).reshape(B,T,H*D)
    return a.linear_out(y)


def conv(c,x,state=None):
    if state is None or not hasattr(c,'depthwise_conv'): return c(x)
    y=c.glu(c.pointwise_conv1(c.layer_norm(x).transpose(1,2)))
    n=c.depthwise_conv.kernel_size[0]-1
    history=state.get('history',y.new_zeros(y.shape[0],y.shape[1],n))
    z=torch.cat((history,y),dim=-1)
    state['history']=z[...,z.shape[-1]-n:].contiguous().clone()
    y=c.depthwise_conv(z)
    y=c.depthwise_layer_norm(y.transpose(1,2)).transpose(1,2)
    return c.dropout(c.pointwise_conv2(c.activation(y))).transpose(1,2)


def adapter_conv(c,norm,x,state=None):
    y=norm(x).transpose(1,2)
    if state is None: z=c(y)
    else:
        # k=3,s=2,p=1: output j depends on 2j-1,2j,2j+1.
        # Even chunks align with stride. Odd length is allowed only on final chunk.
        h=state.get('history',y.new_zeros(y.shape[0],y.shape[1],1))
        state['history']=y[...,-1:].contiguous().clone()
        z=F.conv1d(F.pad(torch.cat((h,y),-1),(0,y.shape[-1]%2)),c.weight,c.bias,stride=2)
    return F.glu(z,dim=1).transpose(1,2)


def forward_logits(m,x,chunk=0,left=-1,cache=None):
    assert x.ndim==3 and x.shape[0]==1 and x.shape[1]>0
    assert chunk>=0 and chunk%2==0 and (left==-1 or (left>=0 and left%2==0))
    if cache is not None: assert not m.training and not torch.is_grad_enabled() and chunk>0
    b=m.wav2vec2_bert
    x=b.encoder.dropout(b.feature_projection(x)[0])
    for i,l in enumerate(b.encoder.layers):
        state=None if cache is None else cache.setdefault(i,{})
        x=x+0.5*l.ffn1(l.ffn1_layer_norm(x))
        x=x+l.self_attn_dropout(attention(l.self_attn,l.self_attn_layer_norm(x),chunk,left,None if state is None else state.setdefault('attn',{})))
        x=x+conv(l.conv_module,x,None if state is None else state.setdefault('conv',{}))
        x=l.final_layer_norm(x+0.5*l.ffn2(l.ffn2_layer_norm(x)))
    if b.intermediate_ffn is not None: x=x+0.5*b.intermediate_ffn(x)
    a=b.adapter
    if a.proj is not None: x=a.proj_layer_norm(a.proj(x))
    l=a.layers[0]; state=None if cache is None else cache.setdefault('adapter',{})
    res=adapter_conv(l.residual_conv,l.residual_layer_norm,x,None if state is None else state.setdefault('res',{}))
    y=adapter_conv(l.self_attn_conv,l.self_attn_layer_norm,x,None if state is None else state.setdefault('input',{}))
    x=res+l.self_attn_dropout(attention(l.self_attn,y,chunk//2,left//2 if left>=0 else -1,None if state is None else state.setdefault('attn',{})))
    x=x+l.ffn(l.ffn_layer_norm(x))
    return m.lm_head(m.dropout(x))


class Unified(nn.Module):
    def __init__(self,model):
        super().__init__(); check_model(model); self.model=model
    def forward(self,offline,stream,chunk,left):
        # One DDP forward, shared weights, two context modes.
        o=forward_logits(self.model,offline)
        s=forward_logits(self.model,stream,chunk,left) if chunk else None
        return o,s


class CacheSession:
    def __init__(self,m,chunk,left):
        assert not m.training and chunk>0 and chunk%2==0 and (left==-1 or left>=0 and left%2==0)
        self.m=m; self.chunk=chunk; self.left=left; self.cache={}; self.closed=False
    @torch.inference_mode()
    def push(self,x,final=False):
        if self.closed: raise RuntimeError('Session closed')
        assert 0<x.shape[1]<=self.chunk and (final or x.shape[1]==self.chunk)
        y=forward_logits(self.m,x,self.chunk,self.left,self.cache)
        self.closed=final
        return y
    def bytes(self):
        def size(x): return sum(size(v) for v in x.values()) if isinstance(x,dict) else x.numel()*x.element_size()
        return size(self.cache)


class GreedyCTC:
    """Collapse across chunk boundaries, then decode without a second collapse."""
    def __init__(self,blank): self.blank=blank; self.previous=blank; self.ids=[]
    def update(self,logits):
        for t in logits.argmax(-1).reshape(-1).tolist():
            if t!=self.blank and t!=self.previous: self.ids.append(t)
            self.previous=t
        return self.ids
    def text(self,tokenizer): return tokenizer.decode(self.ids,group_tokens=False)
