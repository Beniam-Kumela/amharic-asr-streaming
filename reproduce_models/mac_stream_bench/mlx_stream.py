"""Inference-only native MLX port of unified_stream.py. Batch one, FP32.
The CPU HF frontend and tokenizer are intentionally shared with the reference.
No original checkpoint or source is modified.
"""
import math
import numpy as np


def tensors(tree):
    if isinstance(tree,dict):
        for v in tree.values(): yield from tensors(v)
    else: yield tree


class Port:
    def __init__(self, model, mx):
        import torch
        from torch import nn
        self.mx=mx; self.weights={}; self.spec={}; self.used=set()
        b=model.wav2vec2_bert
        self.blank=model.config.pad_token_id
        self.layers=len(b.encoder.layers)
        self.intermediate=b.intermediate_ffn is not None
        self.adapter_proj=b.adapter.proj is not None
        for name,mod in model.named_modules():
            if isinstance(mod,(nn.Linear,nn.Conv1d,nn.LayerNorm,nn.Embedding)):
                spec={'kind':type(mod).__name__}
                for key,p in mod.named_parameters(recurse=False):
                    a=p.detach().cpu().float().numpy()
                    if isinstance(mod,nn.Conv1d) and key=='weight': a=a.transpose(0,2,1)
                    self.weights[name+'.'+key]=mx.array(np.ascontiguousarray(a),dtype=mx.float32)
                    self.used.add(name+'.'+key)
                if isinstance(mod,nn.LayerNorm): spec['eps']=mod.eps
                if isinstance(mod,nn.Conv1d): spec.update(kernel=mod.kernel_size[0],stride=mod.stride[0],groups=mod.groups,padding=mod.padding[0],dilation=mod.dilation[0])
                self.spec[name]=spec
            if hasattr(mod,'num_heads') and hasattr(mod,'linear_q'):
                self.spec[name]={'heads':mod.num_heads,'head_size':mod.head_size,'position':mod.position_embeddings_type}
                if mod.position_embeddings_type=='relative_key':
                    self.spec[name].update(left=mod.left_max_position_embeddings,right=mod.right_max_position_embeddings)
                elif mod.position_embeddings_type is not None: raise ValueError('Unsupported position type')
            if hasattr(mod,'intermediate_dense') and hasattr(mod,'output_dense'):
                self.spec[name]={'act':self.activation_name(mod.intermediate_act_fn)}
            if hasattr(mod,'depthwise_conv'):
                self.spec[name]={'act':self.activation_name(mod.activation)}
        missing=set(dict(model.named_parameters()))-self.used
        # SpecAugment parameter is inactive in inference; refuse any other unported parameter.
        if missing-{'wav2vec2_bert.masked_spec_embed'}: raise RuntimeError('Unported parameters: '+str(sorted(missing)))
        mx.eval(*self.weights.values())
        self.weight_bytes=sum(x.nbytes for x in self.weights.values())

    @staticmethod
    def activation_name(act):
        name=type(act).__name__.lower()
        if name in ('silu','swish','siluactivation'): return 'silu'
        if name in ('relu','reluactivation'): return 'relu'
        if name in ('geluactivation','gelu'):
            return 'gelu_tanh' if getattr(act,'approximate','none')=='tanh' else 'gelu'
        if name in ('newgeluactivation','fastgeluactivation','gelutanh'): return 'gelu_tanh'
        raise ValueError('Unsupported activation: '+name)

    def act(self,x,kind):
        m=self.mx
        if kind=='silu': return x*m.sigmoid(x)
        if kind=='relu': return m.maximum(x,0)
        if kind=='gelu': return x*0.5*(1+m.erf(x/math.sqrt(2)))
        if kind=='gelu_tanh': return x*0.5*(1+m.tanh(math.sqrt(2/math.pi)*(x+0.044715*x*x*x)))
        raise ValueError(kind)

    def linear(self,x,n):
        w=self.weights; y=x@w[n+'.weight'].T
        return y+w[n+'.bias'] if n+'.bias' in w else y

    def norm(self,x,n):
        w=self.weights
        return self.mx.fast.layer_norm(x,w.get(n+'.weight'),w.get(n+'.bias'),self.spec[n]['eps'])

    def ffn(self,x,n):
        return self.linear(self.act(self.linear(x,n+'.intermediate_dense'),self.spec[n]['act']),n+'.output_dense')

    def conv(self,x,n):
        w=self.weights; s=self.spec[n]
        y=self.mx.conv1d(x,w[n+'.weight'],stride=s['stride'],padding=0,dilation=s['dilation'],groups=s['groups'])
        return y+w[n+'.bias'] if n+'.bias' in w else y

    def glu(self,x):
        a,b=self.mx.split(x,2,axis=-1); return a*self.mx.sigmoid(b)

    def attention(self,x,n,left,state):
        m=self.mx; s=self.spec[n]; B,T,_=x.shape; H,D=s['heads'],s['head_size']
        def project(k): return self.linear(x,n+'.linear_'+k).reshape(B,T,H,D).transpose(0,2,1,3)
        q,k,v=project('q'),project('k'),project('v')
        if 'k' in state:
            k=m.concatenate([state['k'],k],axis=2); v=m.concatenate([state['v'],v],axis=2)
        past=k.shape[2]-T
        assert left<0 or past<=left
        scores=(q@k.transpose(0,1,3,2))/math.sqrt(D)
        if s['position']=='relative_key':
            i=m.arange(T)+past; j=m.arange(k.shape[2]); idx=m.clip(j[None,:]-i[:,None],-s['left'],s['right'])+s['left']
            r=q@self.weights[n+'.distance_embedding.weight'].T
            scores=scores+m.take_along_axis(r,idx[None,None,:,:],axis=-1)/math.sqrt(D)
        keep=k.shape[2] if left<0 else min(left,k.shape[2])
        state['k']=k[:,:,k.shape[2]-keep:,:]; state['v']=v[:,:,v.shape[2]-keep:,:]
        y=(m.softmax(scores,axis=-1)@v).transpose(0,2,1,3).reshape(B,T,H*D)
        return self.linear(y,n+'.linear_out')

    def conformer_conv(self,x,n,state):
        if n+'.depthwise_conv' not in self.spec: return self.mx.zeros_like(x)
        m=self.mx; y=self.glu(self.conv(self.norm(x,n+'.layer_norm'),n+'.pointwise_conv1'))
        size=self.spec[n+'.depthwise_conv']['kernel']-1
        h=state.get('history')
        if h is None: h=m.zeros((y.shape[0],size,y.shape[-1]),dtype=y.dtype)
        z=m.concatenate([h,y],axis=1); state['history']=z[:,z.shape[1]-size:,:]
        y=self.conv(z,n+'.depthwise_conv')
        return self.conv(self.act(self.norm(y,n+'.depthwise_layer_norm'),self.spec[n]['act']),n+'.pointwise_conv2')

    def adapter_conv(self,x,n,norm,state):
        m=self.mx; y=self.norm(x,norm); h=state.get('history')
        if h is None: h=m.zeros((y.shape[0],1,y.shape[-1]),dtype=y.dtype)
        state['history']=y[:,-1:,:]
        z=m.concatenate([h,y],axis=1)
        if y.shape[1]%2: z=m.concatenate([z,m.zeros((y.shape[0],1,y.shape[-1]),dtype=y.dtype)],axis=1)
        return self.glu(self.conv(z,n))

    def logits(self,x,left,cache):
        b='wav2vec2_bert.'; a=b+'adapter.'; f=b+'feature_projection.'
        x=self.linear(self.norm(x,f+'layer_norm'),f+'projection')
        for i in range(self.layers):
            n=b+f'encoder.layers.{i}.'; state=cache.setdefault(str(i),{})
            x=x+0.5*self.ffn(self.norm(x,n+'ffn1_layer_norm'),n+'ffn1')
            x=x+self.attention(self.norm(x,n+'self_attn_layer_norm'),n+'self_attn',left,state.setdefault('attn',{}))
            x=x+self.conformer_conv(x,n+'conv_module',state.setdefault('conv',{}))
            x=self.norm(x+0.5*self.ffn(self.norm(x,n+'ffn2_layer_norm'),n+'ffn2'),n+'final_layer_norm')
        if self.intermediate: x=x+0.5*self.ffn(x,b+'intermediate_ffn')
        if self.adapter_proj: x=self.norm(self.linear(x,a+'proj'),a+'proj_layer_norm')
        n=a+'layers.0.'; state=cache.setdefault('adapter',{})
        res=self.adapter_conv(x,n+'residual_conv',n+'residual_layer_norm',state.setdefault('res',{}))
        y=self.adapter_conv(x,n+'self_attn_conv',n+'self_attn_layer_norm',state.setdefault('input',{}))
        x=res+self.attention(y,n+'self_attn',left//2 if left>=0 else -1,state.setdefault('attn',{}))
        x=x+self.ffn(self.norm(x,n+'ffn_layer_norm'),n+'ffn')
        return self.linear(x,'lm_head')


class Session:
    def __init__(self,port,chunk,left):
        if chunk<=0 or chunk%2 or left < -1 or (left>=0 and left%2): raise ValueError('Invalid chunk/context')
        self.port=port; self.chunk=chunk; self.left=left; self.cache={}; self.closed=False

    def push(self,x,final=False):
        if self.closed or x.ndim!=3 or x.shape[0]!=1 or not 0<x.shape[1]<=self.chunk or (not final and x.shape[1]!=self.chunk): raise ValueError('Invalid session push')
        m=self.port.mx
        y=self.port.logits(m.array(np.asarray(x,dtype=np.float32)),self.left,self.cache)
        # Materialize cache state and output together to break the lazy graph across chunks.
        m.eval(y,*tensors(self.cache)); self.closed=final
        return y

    def bytes(self): return sum(a.nbytes for a in tensors(self.cache))


class Decoder:
    def __init__(self,blank,tokenizer):
        self.blank=blank; self.previous=blank; self.ids=[]; self.tokenizer=tokenizer
        self.n=-1; self.value=''; self.decode_calls=0
    def update(self,raw):
        for t in np.asarray(raw).reshape(-1).tolist():
            if t!=self.blank and t!=self.previous: self.ids.append(t)
            self.previous=t
    def text(self):
        if len(self.ids)!=self.n:
            self.value=self.tokenizer.decode(self.ids,group_tokens=False); self.n=len(self.ids); self.decode_calls+=1
        return self.value


class Live:
    def __init__(self,port,p,mu,sig,chunk,left):
        from unified_frontend import AudioFrontend
        self.front=AudioFrontend(p.feature_extractor,mu,sig); self.encoder=Session(port,chunk,left)
        self.decoder=Decoder(port.blank,p.tokenizer); self.buffer=None; self.closed=False
    def push(self,pcm,final=False):
        if self.closed: raise RuntimeError('Session closed')
        import torch
        x=self.front.push(pcm,final=final)
        self.buffer=x if self.buffer is None else torch.cat([self.buffer,x],dim=1)
        count=0
        while self.buffer.shape[1]>=self.encoder.chunk or (final and self.buffer.shape[1]):
            n=min(self.encoder.chunk,self.buffer.shape[1]); x=self.buffer[:,:n]; self.buffer=self.buffer[:,n:].contiguous().clone()
            y=self.encoder.push(x.numpy(),final=final and not self.buffer.shape[1]); mx=self.encoder.port.mx
            ids=mx.argmax(y,axis=-1); mx.eval(ids); self.decoder.update(np.asarray(ids)); count+=1
        self.closed=final
        if final: self.encoder.closed=True
        return count,self.decoder.text()
