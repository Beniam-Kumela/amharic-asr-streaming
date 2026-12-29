"""Test replay wiring without Apple Silicon; native numerical parity is in runner."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import numpy as np
from ttft_mlx import offline_logits, replay


class FakePort:
    blank=0
    mx=SimpleNamespace(array=np.array,argmax=np.argmax,eval=lambda *a:None)
    def logits(self,x,left,state):
        assert left==0 and state=={} and x.dtype==np.float32
        return np.array([[[0.,1.],[1.,0.],[0.,1.]]],dtype=np.float32)


class Test(unittest.TestCase):
    def test_offline_and_streaming_bridges(self):
        from mlx_stream import Decoder
        port=FakePort(); p=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids,group_tokens=False:','.join(map(str,ids))))
        stream=ModuleType('unified_stream'); live=ModuleType('unified_live'); b=ModuleType('bench')
        stream.forward_logits=None; stream.GreedyCTC=None; live.LiveSession=None
        fake_audio=np.ones(32000,np.float32)
        def run_audio(m,p,mu,sig,audio,mode,c,l,device,packet,pace,measure_memory):
            self.assertFalse(measure_memory); self.assertEqual(pace,'fast')
            if mode=='offline':
                d=stream.GreedyCTC(m.config.pad_token_id)
                x=SimpleNamespace(numpy=lambda:np.ones((1,3,2),np.float32))
                d.update(stream.forward_logits(m,x)); return d.text(p.tokenizer)
            s=live.LiveSession(None,None,None,None,None,None); return s.push(audio,True)
        b.run_audio=run_audio
        import mlx_stream
        class FakeLive:
            def __init__(self,*a): self.decoder=Decoder(0,p.tokenizer)
            def push(self,audio,final): return 1,'ok'
        with patch.dict(sys.modules,{'bench':b,'unified_stream':stream,'unified_live':live}),patch.object(mlx_stream,'Live',FakeLive):
            self.assertEqual(replay(port,p,None,None,fake_audio,'offline',64,100),'1,1')
            self.assertEqual(replay(port,p,None,None,fake_audio,'cached',64,100),([True],'ok'))
        self.assertIsNone(stream.forward_logits); self.assertIsNone(live.LiveSession)
        self.assertEqual(offline_logits(port,np.ones((1,3,2))).shape,(1,3,2))

if __name__=='__main__': unittest.main()
