"""Streaming 16 kHz mono log-mel extraction, fixed train-only per-mel CMVN.
Use the pinned HF fbank kernel; retain 240 samples between extraction calls.
Drop incomplete final two-frame stack, matching HF valid-frame convention.
"""
import numpy as np
import torch


def check_fe(fe):
    assert type(fe).__name__=='SeamlessM4TFeatureExtractor' and fe.sampling_rate==16000 and fe.stride==2


def raw_frames(fe,audio):
    check_fe(fe)
    a=np.asarray(audio,dtype=np.float32)
    assert a.ndim==1 and np.isfinite(a).all()
    if len(a)<400: return np.empty((0,fe.num_mel_bins),np.float32)
    x=fe._extract_fbank_features(a).astype(np.float32)
    assert x.shape==((len(a)-400)//160+1,fe.num_mel_bins)
    return x


def stack(raw,mean,std):
    x=((raw-mean)/std).astype(np.float32)
    x=x[:len(x)//2*2].reshape(-1,2*x.shape[1])
    return torch.from_numpy(np.ascontiguousarray(x))[None]


def stream_features(fe,audio,mean,std): return stack(raw_frames(fe,audio),mean,std)


class AudioFrontend:
    def __init__(self,fe,mean,std):
        check_fe(fe); self.fe=fe; self.mean=mean; self.std=std
        self.samples=np.empty(0,np.float32); self.pending=np.empty((0,fe.num_mel_bins),np.float32); self.closed=False
    def push(self,audio,final=False):
        assert not self.closed
        self.samples=np.concatenate((self.samples,np.asarray(audio,np.float32)))
        x=raw_frames(self.fe,self.samples)
        self.samples=self.samples[len(x)*160:].copy()
        x=np.concatenate((self.pending,x),axis=0)
        n=len(x)//2*2; self.pending=x[n:].copy()
        self.closed=final
        return stack(x[:n],self.mean,self.std)


def offline_features(fe,audio):
    b=fe(audio,sampling_rate=16000,return_attention_mask=True,return_tensors='pt')
    mask=b['attention_mask'][0].bool(); assert mask.sum()>0
    assert torch.equal(mask,torch.arange(len(mask))<mask.sum())
    return b['input_features'][:,:int(mask.sum())]
