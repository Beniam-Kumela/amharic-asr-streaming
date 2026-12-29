"""Cluster entry point: calibration, parity, unified training, evaluation."""
import argparse, contextlib, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from unified_stream import Unified, check_model, forward_logits, CacheSession, GreedyCTC
from unified_frontend import raw_frames, offline_features, stream_features, AudioFrontend


def atomic_json(path,obj):
    p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n'); tmp.replace(p)


def atomic_torch(path,obj):
    p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(obj,tmp); tmp.replace(p)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def load(path,device):
    from model import load_dense,count
    from transformers import AutoProcessor
    m=load_dense(path); check_model(m); m=m.to(device).eval(); proc=AutoProcessor.from_pretrained(path)
    print('PARAMETERS',count(m),flush=True)
    return m,proc


def calibrate(a):
    if Path(a.stats).exists(): raise FileExistsError(a.stats)
    from data import Speech
    from transformers import AutoProcessor
    fe=AutoProcessor.from_pretrained(a.model).feature_extractor
    ds=Speech(a.data,'train',max_sec=40,limit=a.limit,seed=42)
    n=0; s=np.zeros(fe.num_mel_bins,np.float64); ss=s.copy()
    for audio,_,_ in ds:
        x=raw_frames(fe,audio).astype(np.float64); n+=len(x); s+=x.sum(0); ss+=(x*x).sum(0)
    assert n>1
    mean=s/n; std=np.sqrt(np.maximum(ss/n-mean**2,1e-7))
    atomic_json(a.stats,dict(mean=mean.tolist(),std=std.tolist(),frames=n,utterances=len(ds),seed=42,train_manifest_sha256=sha(Path(a.data)/'train.jsonl'),frontend='hf-fbank-global-cmvn-v1'))
    print('CALIBRATION PASS',n,flush=True)


def stats(a):
    d=json.loads(Path(a.stats).read_text()); assert d['frontend']=='hf-fbank-global-cmvn-v1'
    if sha(Path(a.data)/'train.jsonl')!=d['train_manifest_sha256']: raise RuntimeError('Training manifest differs from calibration')
    mu,sig=(np.asarray(d[k],np.float32) for k in ('mean','std'))
    assert np.isfinite(mu).all() and np.isfinite(sig).all() and (sig>0).all()
    return mu,sig


def close(a,b,label,rtol=3e-4,atol=3e-4):
    assert a.shape==b.shape,(label,a.shape,b.shape)
    err=(a-b).float().norm()/b.float().norm().clamp_min(1e-8)
    print('PARITY',label,'relative_l2',float(err),'max',float((a-b).abs().max()),flush=True)
    if not torch.allclose(a,b,rtol=rtol,atol=atol):
        # Deep encoders can accumulate floating point GEMM differences. Also require tight relative L2 and argmax agreement.
        agreement=(a.argmax(-1)==b.argmax(-1)).float().mean()
        assert err<0.0003 and agreement>=0.999,(label,float(err),float(agreement))


@torch.inference_mode()
def parity(a):
    from data import Speech
    from unified_live import LiveSession
    if Path(a.marker).exists(): raise FileExistsError(a.marker)
    m,p=load(a.model,a.device); mu,sig=stats(a); fe=p.feature_extractor
    ds=Speech(a.data,'validation',limit=a.limit,seed=42)
    for j in range(len(ds)):
        audio,_,key=ds[j]; off=offline_features(fe,audio).to(a.device)
        ref=m(input_features=off,attention_mask=torch.ones(off.shape[:2],device=off.device,dtype=torch.long)).logits
        close(forward_logits(m,off),ref,'HF offline '+str(key))
        x=stream_features(fe,audio,mu,sig)
        assert x.shape==off.shape,(x.shape,off.shape)
        front=AudioFrontend(fe,mu,sig); ys=[]
        for i in range(0,len(audio),733): ys.append(front.push(audio[i:i+733],final=i+733>=len(audio)))
        close(torch.cat(ys,1),x,'incremental fbank',1e-5,1e-5)
        x=x.to(a.device)
        live=LiveSession(m,p,mu,sig,32,200); live_parts=[]
        for i in range(0,len(audio),997):
            part,text=live.push(audio[i:i+997],final=i+997>=len(audio)); live_parts.extend(part)
        close(torch.cat(live_parts,1),forward_logits(m,x,32,200),'PCM end-to-end')
        for c,l in ((16,0),(32,200),(64,400),(128,-1),(32,-1)):
            y=forward_logits(m,x,c,l); sess=CacheSession(m,c,l)
            cached=torch.cat([sess.push(x[:,i:i+c],final=i+c>=x.shape[1]) for i in range(0,x.shape[1],c)],1)
            close(cached,y,f'cached {c}/{l}')
            dec=GreedyCTC(m.config.pad_token_id); dec.update(cached)
            assert dec.text(p.tokenizer)==p.batch_decode(cached.argmax(-1).cpu())[0]
            # Compare a nonterminal prefix whose length is a complete chunk.
            if x.shape[1]>c:
                close(forward_logits(m,x[:,:c],c,l),y[:,:c//2],f'prefix invariance {c}/{l}')
    atomic_json(a.marker,dict(model=str(Path(a.model).resolve()),weights_sha256=sha(Path(a.model)/'weights.pt'),stats_sha256=sha(a.stats),utterances=len(ds),status='pass'))
    print('UNIFIED PARITY PASS',flush=True)


def ctc(logits,y,blank):
    y=y.reshape(-1); y=y[y>=0]; n=int(y.numel()); req=n+int((y[1:]==y[:-1]).sum())
    if not n or req>logits.shape[1]: return logits.float().sum()*0,False
    with torch.backends.cudnn.flags(enabled=False):
        loss=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),y,torch.tensor([logits.shape[1]],device=logits.device),torch.tensor([n],device=logits.device),blank=blank,reduction='mean',zero_infinity=False)
    return loss,True


def consistency(stream,teacher,temp=2.):
    assert stream.shape==teacher.shape
    return temp**2*F.kl_div((stream.float()/temp).log_softmax(-1),(teacher.detach().float()/temp).softmax(-1),reduction='sum')/stream.shape[1]


def one(items):
    assert len(items)==1
    return items[0]


def target_builder(proc,model,prefix):
    # Same tokenizer and filtering as original CollateBert. No feature recomputation.
    from data import text_clean
    tok=proc.tokenizer; vocab=tok.get_vocab(); blank=model.config.pad_token_id
    assert blank==tok.pad_token_id
    tag=[] if prefix=='none' else [vocab[prefix]]
    def make(text):
        clean=''.join(c for c in text_clean(text).lower() if c==' ' or (c in vocab and c!='|'))
        seq=tag+tok(clean,add_special_tokens=False).input_ids
        if not seq or any(v<0 or v>=model.config.vocab_size or v in (blank,tok.unk_token_id) for v in seq): raise ValueError('Invalid CTC target')
        return torch.tensor(seq,dtype=torch.long)
    return make


def parse_modes(a):
    chunks=[int(x) for x in a.chunks.split(',')]; lefts=[int(x) for x in a.lefts.split(',')]
    assert chunks and all(c>0 and c%2==0 for c in chunks)
    assert lefts and all(l==-1 or l>=0 and l%2==0 for l in lefts)
    return chunks,lefts


@torch.inference_mode()
def validate(m,p,ds,mu,sig,modes,device,cache=False):
    from data import score_clean
    from jiwer import wer,cer
    refs=[]; hyps={str(k):[] for k in modes}; timings={str(k):[] for k in modes}; dur=0.; cache_max={str(k):0 for k in modes}
    rows=[]; fe=p.feature_extractor
    m.eval()
    def sync():
        if str(device).startswith('cuda'): torch.cuda.synchronize(device)
    for j,(audio,text,key) in enumerate(ds):
        off=offline_features(fe,audio).to(device); x=stream_features(fe,audio,mu,sig).to(device)
        refs.append(text); dur+=len(audio)/16000; row={'id':key,'reference':text,'seconds':len(audio)/16000,'hypotheses':{}}
        for c,l in modes:
            k=str((c,l)); sync(); t=time.perf_counter()
            if c and cache:
                sess=CacheSession(m,c,l); dec=GreedyCTC(m.config.pad_token_id)
                for i in range(0,x.shape[1],c): dec.update(sess.push(x[:,i:i+c],final=i+c>=x.shape[1]))
                hyp=dec.text(p.tokenizer); cache_max[k]=max(cache_max[k],sess.bytes())
            else:
                pred=forward_logits(m,x if c or l==-2 else off,c,-1 if l==-2 else l).argmax(-1).cpu(); hyp=p.batch_decode(pred)[0]
            sync(); timings[k].append(time.perf_counter()-t); hyps[k].append(hyp); row['hypotheses'][k]=hyp
        rows.append(row)
        if (j+1)%100==0: print('VALIDATION',j+1,len(ds),flush=True)
    out={}
    for c,l in modes:
        k=str((c,l)); rn=[score_clean(r,True) for r in refs]; hn=[score_clean(h,True) for h in hyps[k]]
        out[k]=dict(chunk_frames=c,left_frames=l,frontend='global_cmvn' if c or l==-2 else 'utterance_cmvn',normalized_wer=100*wer(rn,hn),normalized_cer=100*cer(rn,hn),wer=100*wer([score_clean(r) for r in refs],[score_clean(h) for h in hyps[k]]),cer=100*cer([score_clean(r) for r in refs],[score_clean(h) for h in hyps[k]]),compute_decode_rtf=sum(timings[k])/dur,cache_bytes_max=cache_max[k],utterances=len(refs),audio_hours=dur/3600)
    return out,rows


def train(a):
    from data import Speech
    from model import count,save_dense,base_model
    from train import detect_prefix
    from datetime import timedelta
    assert a.epochs>0 and a.steps>=0 and a.accum>0 and a.save_every>0 and a.val_limit>0 and a.lr>0 and 0<a.warmup<1 and min(a.offline_weight,a.consistency,a.teacher_weight)>=0
    rank=int(os.environ.get('RANK',0)); world=int(os.environ.get('WORLD_SIZE',1)); local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local); device=torch.device('cuda',local)
    if world>1: dist.init_process_group('nccl',timeout=timedelta(hours=2))
    torch.manual_seed(a.seed+rank); random.seed(a.seed+rank); np.random.seed(a.seed+rank)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    marker=json.loads(Path(a.marker).read_text()); assert marker['status']=='pass' and marker['model']==str(Path(a.model).resolve()) and marker['stats_sha256']==sha(a.stats) and marker['weights_sha256']==sha(Path(a.model)/'weights.pt'), 'Parity gate failed or stale'
    m,p=load(a.model,device); raw=Unified(m); n=count(m); plan=json.loads((Path(a.model)/'architecture.json').read_text()); mu,sig=stats(a); fe=p.feature_extractor
    chunks,lefts=parse_modes(a); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    ds=Speech(a.data,'train',max_sec=a.max_sec,limit=a.train_limit,seed=a.seed)
    vd=Speech(a.data,'validation',limit=a.val_limit,seed=a.seed) if rank==0 else None
    prefix=a.prefix
    if prefix=='auto':
        obj=[detect_prefix(m,p,ds,device) if rank==0 else None]
        if world>1: dist.broadcast_object_list(obj,src=0)
        prefix=obj[0]
    make_target=target_builder(p,m,prefix)
    teacher=None
    if a.teacher_weight>0:
        if not a.teacher: raise ValueError('Specify --teacher')
        teacher=base_model(a.teacher).to(device).eval().requires_grad_(False); check_model(teacher)
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=a.seed,drop_last=True)
    loader=DataLoader(ds,batch_size=1,sampler=sampler,collate_fn=one,num_workers=a.workers)
    per_epoch=len(loader)//a.accum; assert per_epoch>0
    total=a.epochs*per_epoch if not a.steps else a.steps
    opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=a.lr,weight_decay=.01)
    ddp=DDP(raw,device_ids=[local],find_unused_parameters=False) if world>1 else raw
    state=out/'last.pt'; step=0; best=float('inf')
    meta={k:v for k,v in vars(a).items() if k not in ('resume','func','workers','save_every')}; meta.update(world=world,prefix_resolved=prefix,stats_sha256=sha(a.stats),train_manifest_sha256=sha(Path(a.data)/'train.jsonl'),validation_manifest_sha256=sha(Path(a.data)/'validation.jsonl'),total_steps=total,parameters=n)
    if a.resume:
        ck=torch.load(state,map_location='cpu',weights_only=False); assert ck['meta']==meta,'Resume settings changed'
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step=ck['step']; best=ck['best']; del ck
    elif state.exists() or (out/'args.json').exists(): raise FileExistsError(out)
    if rank==0: atomic_json(out/'args.json',meta)
    if world>1: dist.barrier()
    modes=[(0,-1)]+[(c,a.val_left) for c in chunks]
    if a.mode=='fixed': modes=[(0,-1),(chunks[0],a.val_left)]
    skipped=0
    while step<total:
        epoch=step//per_epoch; offset=(step%per_epoch)*a.accum; sampler.set_epoch(epoch); m.train(); opt.zero_grad(set_to_none=True)
        for j,(audio,text,key) in enumerate(loader):
            if j<offset: continue
            if j>=per_epoch*a.accum: break
            off=offline_features(fe,audio).to(device); x=stream_features(fe,audio,mu,sig).to(device)
            assert off.shape==x.shape,(key,off.shape,x.shape)
            y=make_target(text).to(device)
            rng=random.Random(a.seed+1000003*step+1009*(j%a.accum)+rank)
            c=0 if a.mode=='offline' else chunks[0] if a.mode=='fixed' else rng.choice(chunks)
            l=lefts[0] if a.mode=='fixed' else rng.choice(lefts)
            sync=(j+1)%a.accum==0
            with (ddp.no_sync() if world>1 and not sync else contextlib.nullcontext()):
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.amp=='bf16'):
                    o,s=ddp(off,x,c,l)
                    lo,ok=ctc(o,y,m.config.pad_token_id); skipped+=int(not ok)
                    if c:
                        ls,ok2=ctc(s,y,m.config.pad_token_id); assert ok==ok2
                        kd=consistency(s,o) if a.consistency else s.float().sum()*0
                        loss=ls+a.offline_weight*lo+a.consistency*kd
                        if teacher is not None:
                            with torch.no_grad(): t=forward_logits(teacher,off)
                            loss=loss+a.teacher_weight*consistency(s,t)
                    else: loss=lo; ls=lo.detach()*0; kd=ls
                assert torch.isfinite(loss),f'Nonfinite loss {key}'
                (loss/a.accum).backward()
            if not sync: continue
            step+=1
            warm=max(1,int(total*a.warmup)); scale=min(step/warm,1.)*max(0.1,(total-step)/max(1,total-warm)) if step>warm else step/warm
            for pg in opt.param_groups: pg['lr']=a.lr*scale
            grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.); assert torch.isfinite(grad)
            opt.step(); opt.zero_grad(set_to_none=True)
            if rank==0 and (step==1 or step%20==0): print('STEP',step,'/',total,'chunk',c,'left',l,'loss',float(loss),'offline',float(lo),'stream',float(ls),'consistency',float(kd),'infeasible_local',skipped,flush=True)
            if step%a.save_every==0 or step==total:
                if world>1: dist.barrier()
                if rank==0:
                    # Publish last before validation; best selection is on validation only.
                    atomic_torch(state,dict(model=m.state_dict(),opt=opt.state_dict(),step=step,best=best,meta=meta))
                    scores,_=validate(m,p,vd,mu,sig,modes,device)
                    streaming=[v['normalized_wer'] for k,v in scores.items() if v['chunk_frames']]
                    score=scores[str((0,-1))]['normalized_wer'] if a.mode=='offline' else (sum(streaming)/len(streaming)+scores[str((0,-1))]['normalized_wer'])/2
                    atomic_json(out/f'val_{step:07d}.json',dict(step=step,score=score,metrics=scores))
                    print('VALIDATION RESULT',step,score,json.dumps(scores),flush=True)
                    if score<best:
                        best=score; save_dense(m,plan,out/'best',p)
                        atomic_json(out/'best'/'streaming.json',dict(frontend='hf-fbank-global-cmvn-v1',chunks=chunks,lefts=lefts,parameters=n,step=step,stats=json.loads(Path(a.stats).read_text())))
                        atomic_torch(state,dict(model=m.state_dict(),opt=opt.state_dict(),step=step,best=best,meta=meta))
                if world>1: dist.barrier()
                m.train()
            if step>=total: break
    if rank==0: print('UNIFIED TRAIN PASS',step,'parameters',count(m),flush=True)
    if world>1: dist.destroy_process_group()


def evaluate(a):
    from data import Speech
    m,p=load(a.model,a.device); mu,sig=stats(a); chunks,lefts=parse_modes(a)
    ds=Speech(a.data,a.split,limit=a.limit,seed=42)
    out=Path(a.out); assert not out.exists(); out.mkdir(parents=True)
    modes=[(0,-1),(0,-2)]+[(c,l) for c in chunks for l in lefts]
    results,rows=validate(m,p,ds,mu,sig,modes,a.device,cache=a.cached)
    atomic_json(out/'metrics.json',dict(metrics=results,cached=a.cached,model=a.model,split=a.split,manifest_sha256=sha(Path(a.data)/f'{a.split}.jsonl'),stats_sha256=sha(a.stats),timing='precomputed features; forward+greedy decode; no real-time audio arrival'))
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print('UNIFIED EVAL PASS',json.dumps(results),flush=True)


def main():
    p=argparse.ArgumentParser(); sp=p.add_subparsers(dest='action',required=True)
    for name,fn in [('calibrate',calibrate),('parity',parity),('train',train),('eval',evaluate)]:
        q=sp.add_parser(name); q.set_defaults(func=fn)
        for k in ('model','data','stats'): q.add_argument('--'+k,required=True)
        q.add_argument('--threads',type=int,default=4); q.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        if name=='parity': q.add_argument('--marker',required=True)
        if name!='train': q.add_argument('--limit',type=int,default=512 if name=='calibrate' else 3 if name=='parity' else 400)
        if name in ('train','eval'):
            q.add_argument('--out',required=True); q.add_argument('--chunks',default='16,32,64,128'); q.add_argument('--lefts',default='200,400,-1')
        if name=='eval': q.add_argument('--split',choices=['validation','test'],default='validation'); q.add_argument('--cached',action='store_true')
        if name=='train':
            q.add_argument('--marker',required=True)
            q.add_argument('--mode',choices=['offline','fixed','unified'],default='unified'); q.add_argument('--teacher',default=''); q.add_argument('--prefix',default='auto'); q.add_argument('--amp',choices=['bf16','none'],default='bf16'); q.add_argument('--resume',action='store_true')
            for k,v in [('epochs',10),('steps',0),('accum',4),('seed',42),('workers',2),('val-limit',400),('train-limit',0),('save-every',500),('val-left',200)]: q.add_argument('--'+k,type=int,default=v)
            for k,v in [('lr',2e-5),('offline-weight',.5),('consistency',.1),('teacher-weight',0.),('max-sec',40.),('warmup',.05)]: q.add_argument('--'+k,type=float,default=v)
    a=p.parse_args(); torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    a.func(a)
if __name__=='__main__': main()
