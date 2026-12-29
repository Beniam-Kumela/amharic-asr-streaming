"""Mandatory real Transformers architecture integration test, before any training."""
import torch
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
from model import compact
from unified_stream import check_model,forward_logits,CacheSession,Unified,mask_for
from unified_job import ctc,consistency

torch.set_num_threads(2); torch.manual_seed(42)
c=Wav2Vec2BertConfig(hidden_size=32,output_hidden_size=32,feature_projection_input_dim=16,num_attention_heads=4,num_hidden_layers=3,intermediate_size=64,conv_depthwise_kernel_size=5,add_adapter=True,num_adapter_layers=1,adapter_kernel_size=3,adapter_stride=2,position_embeddings_type='relative_key',left_max_position_embeddings=16,right_max_position_embeddings=8,vocab_size=20,pad_token_id=0,apply_spec_augment=False,layerdrop=0.,hidden_dropout=0.,attention_dropout=0.,activation_dropout=0.,feat_proj_dropout=0.,final_dropout=0.,conformer_conv_dropout=0.)
m=Wav2Vec2BertForCTC(c); plan={'layers':[{'ffn1':list(range(17+i*3)),'ffn2':list(range(31+i*5)),'heads':list(range(i+1)),'conv':i!=1} for i in range(3)]}; compact(m,plan); check_model(m); m.eval()
with torch.inference_mode():
    for n in (1,8,31,32,33,69):
        x=torch.randn(1,n,16); ref=m(input_features=x,attention_mask=torch.ones(1,n,dtype=torch.long)).logits
        torch.testing.assert_close(forward_logits(m,x),ref,atol=2e-5,rtol=2e-4)
        for chunk,left in ((8,0),(8,16),(16,-1),(32,8)):
            hooks=[]
            def install(a,cs,ls):
                def hook(mod,args,kw):
                    z=kw.get('hidden_states',args[0] if args else None); allowed=mask_for(z.shape[1],cs,ls,z.device); old=kw.get('attention_mask'); old=z.new_zeros(1,1,z.shape[1],z.shape[1]) if old is None else old; kw['attention_mask']=old.masked_fill(~allowed,float('-inf')); return args,kw
                hooks.append(a.register_forward_pre_hook(hook,with_kwargs=True))
            for l in m.wav2vec2_bert.encoder.layers: install(l.self_attn,chunk,left)
            install(m.wav2vec2_bert.adapter.layers[0].self_attn,chunk//2,left//2 if left>=0 else -1)
            try: ref=m(input_features=x,attention_mask=torch.ones(1,n,dtype=torch.long)).logits
            finally:
                for h in hooks:h.remove()
            out=forward_logits(m,x,chunk,left); torch.testing.assert_close(out,ref,atol=2e-5,rtol=2e-4)
            s=CacheSession(m,chunk,left); cached=torch.cat([s.push(x[:,i:i+chunk],final=i+chunk>=n) for i in range(0,n,chunk)],1); torch.testing.assert_close(cached,out,atol=2e-5,rtol=2e-4)
m.train(); x=torch.randn(1,33,16); o,s=Unified(m)(x,x,8,16); y=torch.tensor([1,2,2,3,4]); l1,ok=ctc(o,y,0); l2,ok2=ctc(s,y,0); assert ok and ok2; loss=l1*.5+l2+.1*consistency(s,o); loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
print('UNIFIED HF SELFTEST PASS')
