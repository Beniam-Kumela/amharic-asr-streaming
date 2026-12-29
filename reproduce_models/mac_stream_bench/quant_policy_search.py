"""Additive quantization policy search for the verified MLX streaming port."""
import re
from mlx_stream import Port

PROTECTED = {'lm_head', 'wav2vec2_bert.feature_projection.projection'}

def eligible_kind(spec, policy):
    if spec.get('kind') == 'Linear':
        return 'linear'
    if spec.get('kind') != 'Conv1d' or spec['groups'] != 1:
        return None
    if policy in ('pointwise', 'denseconv') and spec['kernel'] == 1 and spec['stride'] == 1 and spec['dilation'] == 1:
        return 'pointwise'
    if policy == 'denseconv':
        return 'denseconv'
    return None

class SearchPort(Port):
    def __init__(self, model, mx, precision, group=64, policy='linear', keep_fp16='', int8_regex=''):
        super().__init__(model,mx)
        self.precision=precision; self.group=group; self.policy=policy
        self.packed={}; self.layout=[]; self.bits={'fp16':None,'int8':8,'int4':4}[precision]
        keep=re.compile(keep_fp16) if keep_fp16 else None
        promote=re.compile(int8_regex) if int8_regex else None
        matched_keep=matched_promote=0
        for key in list(self.weights):
            w=self.weights[key].astype(mx.float16); n=key.removesuffix('.weight')
            kind=eligible_kind(self.spec.get(n,{}),policy) if key.endswith('.weight') else None
            if self.bits is not None and kind and n not in PROTECTED:
                if keep and keep.search(n):
                    matched_keep+=1
                else:
                    bits=8 if promote and promote.search(n) else self.bits
                    if promote and promote.search(n): matched_promote+=1
                    if kind!='linear': w=w.reshape(w.shape[0],-1)
                    orig=int(w.shape[-1]); pad=(-orig)%group
                    if pad: w=mx.concatenate([w,mx.zeros((w.shape[0],pad),dtype=w.dtype)],axis=-1)
                    packed,scales,biases=mx.quantize(w,group_size=group,bits=bits)
                    mx.eval(packed,scales,biases)
                    self.packed[n]=(packed,scales,biases,pad,bits,kind)
                    del self.weights[key]
                    self.layout.append(dict(name=n,kind=kind,bits=bits,in_features=orig,padded_features=orig+pad,out_features=int(w.shape[0]),bytes=sum(x.nbytes for x in (packed,scales,biases))))
                    continue
            mx.eval(w); self.weights[key]=w
        if keep and not matched_keep: raise ValueError('keep-fp16 regex matched no eligible layer')
        if promote and not matched_promote: raise ValueError('int8-regex matched no eligible unprotected layer')
        self.weight_bytes=sum(x.nbytes for x in self.weights.values())+sum(x.nbytes for q in self.packed.values() for x in q[:3])
        if self.bits is not None and not self.packed: raise RuntimeError('No layers quantized')

    def _matmul(self,x,n):
        m=self.mx; w,s,b,pad,bits,kind=self.packed[n]
        if pad: x=m.concatenate([x,m.zeros((*x.shape[:-1],pad),dtype=x.dtype)],axis=-1)
        y=m.quantized_matmul(x,w,s,b,transpose=True,group_size=self.group,bits=bits)
        return y+self.weights[n+'.bias'] if n+'.bias' in self.weights else y

    def linear(self,x,n):
        return self._matmul(x,n) if n in self.packed else super().linear(x,n)

    def conv(self,x,n):
        if n not in self.packed: return super().conv(x,n)
        spec=self.spec[n]; kind=self.packed[n][-1]
        if kind=='pointwise': return self._matmul(x,n)
        # Port.conv uses valid convolution; the caller supplies causal/adapter padding.
        k,s,d=spec['kernel'],spec['stride'],spec['dilation']
        count=(x.shape[1]-d*(k-1)-1)//s+1
        if count<=0: raise ValueError('Empty dense convolution output')
        # MLX Conv1d weights are [out,kernel,in]. Match that flattening order.
        windows=self.mx.concatenate([x[:,j*d:j*d+count*s:s,:] for j in range(k)],axis=-1)
        return self._matmul(windows,n)

    def logits(self,x,left,cache):
        return super().logits(x.astype(self.mx.float16),left,cache)
