"""Application-facing local PCM session; no network or file dependencies."""
import torch
from unified_frontend import AudioFrontend
from unified_stream import CacheSession, GreedyCTC

class LiveSession:
    def __init__(self,m,processor,mean,std,chunk=32,left=200):
        self.front=AudioFrontend(processor.feature_extractor,mean,std)
        self.encoder=CacheSession(m,chunk,left)
        self.decoder=GreedyCTC(m.config.pad_token_id)
        self.tokenizer=processor.tokenizer
        self.device=next(m.parameters()).device
        self.buffer=None; self.chunk=chunk; self.closed=False
    @torch.inference_mode()
    def push(self,pcm,final=False):
        """Accept arbitrary 16kHz mono float32 PCM. Return newly emitted logits and cumulative text."""
        if self.closed: raise RuntimeError('Session closed')
        x=self.front.push(pcm,final=final)
        self.buffer=x if self.buffer is None else torch.cat((self.buffer,x),1)
        outputs=[]
        while self.buffer.shape[1]>=self.chunk or (final and self.buffer.shape[1]>0):
            n=min(self.chunk,self.buffer.shape[1]); x=self.buffer[:,:n].to(self.device)
            self.buffer=self.buffer[:,n:].contiguous().clone()
            y=self.encoder.push(x,final=final and self.buffer.shape[1]==0)
            outputs.append(y); self.decoder.update(y)
        self.closed=final
        if final: self.encoder.closed=True
        return outputs,self.decoder.text(self.tokenizer)
