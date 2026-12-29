import argparse, contextlib, json, os, random, time, shutil
from pathlib import Path
from datetime import timedelta
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from transformers import AutoProcessor
from jiwer import wer, cer
from data import Speech, score_clean
from bert_data import CollateBert
from model import Gated, base_model, compact, count, load_dense, save_dense


def atomic(obj,path):
    path=Path(path); tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def forward(model,x,mask,hidden=False):
    return model(input_features=x,attention_mask=mask,output_hidden_states=hidden,return_dict=True)


def loss_fn(s,t,m,mask,y,ids):
    # Encoder states are pre-adapter; logits are post-adapter. Different time axes!
    lengths=m._get_feat_extract_output_lengths(mask.sum(-1)).long()
    assert s.logits.shape==t.logits.shape and int(lengths.max())<=s.logits.shape[1]
    valid=torch.arange(s.logits.shape[1],device=mask.device)[None,:]<lengths[:,None]
    target_lengths=y.ge(0).sum(-1)
    repeats=((y[:,1:]==y[:,:-1]) & y[:,1:].ge(0)).sum(-1)
    ok=(target_lengths+repeats<=lengths) & (target_lengths>0)
    logits=s.logits.float()
    for i in (~ok).nonzero(as_tuple=True)[0].tolist():
        print(f'CTC_SKIP id={ids[i]} frames={lengths[i].item()} required={(target_lengths+repeats)[i].item()}',flush=True)
    if bool(ok.any()):
        yy=y[ok]
        with torch.backends.cudnn.flags(enabled=False):
            ctc=F.ctc_loss(logits[ok].log_softmax(-1).transpose(0,1),yy[yy>=0],lengths[ok],target_lengths[ok],blank=m.config.pad_token_id,reduction='mean',zero_infinity=False)*ok.float().mean()
    else: ctc=logits.sum()*0
    temp=2.
    kd=F.kl_div((logits[valid]/temp).log_softmax(-1),(t.logits.float()[valid]/temp).softmax(-1),reduction='batchmean')*temp**2
    assert len(s.hidden_states)==len(t.hidden_states)==m.config.num_hidden_layers+1
    # Fixed residual size => identity projection. All encoder layer outputs, excluding input.
    feat=logits.new_zeros(())
    for u,v in zip(s.hidden_states[1:],t.hidden_states[1:]):
        assert u.shape==v.shape and u.shape[:2]==mask.shape
        feat=feat+F.mse_loss(u[mask.bool()].float(),v[mask.bool()].float())
    return ctc,kd,feat/m.config.num_hidden_layers


@torch.no_grad()
def validate(model,loader,proc,device):
    model.eval(); refs=[]; hyps=[]
    for x,mask,_,texts,ids in loader:
        output=forward(model,x.to(device),mask.to(device))
        if isinstance(output,tuple): output=output[0]
        pred=output.logits.argmax(-1).cpu()
        refs.extend(score_clean(s) for s in texts)
        hyps.extend(score_clean(s) for s in proc.batch_decode(pred))
    rn=[score_clean(s,True) for s in refs]; hn=[score_clean(s,True) for s in hyps]
    w=100*wer(rn,hn); c=100*cer(rn,hn)
    return dict(wer=100*wer(refs,hyps),cer=100*cer(refs,hyps),normalized_wer=w,normalized_cer=c,selection_score=(w+c)/2)


@torch.no_grad()
def detect_prefix(teacher,proc,ds,device):
    # Monolingual checkpoints may omit a language tag. Inspect raw greedy CTC output.
    vocab=proc.tokenizer.get_vocab()
    if '[AMH]' not in vocab or vocab['[AMH]']>=teacher.config.vocab_size: return 'none'
    tag=vocab['[AMH]']; blank=teacher.config.pad_token_id; votes=0
    for i in range(min(8,len(ds))):
        audio,_,_=ds[i]
        b=proc(audio=audio,sampling_rate=16000,return_tensors='pt')
        x=b['input_features'].to(device); mask=b.get('attention_mask',torch.ones(x.shape[:2],dtype=torch.long)).to(device)
        p=forward(teacher,x,mask).logits.argmax(-1)[0]
        nonblank=p[p!=blank]
        votes+=int(nonblank.numel()>0 and int(nonblank[0])==tag)
    print('PREFIX AUDIT',votes,'of',min(8,len(ds)),'start with [AMH]',flush=True)
    return '[AMH]' if votes>min(8,len(ds))/2 else 'none'


def strict_fp32():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


@torch.no_grad()
def export(raw,ck,loader,proc,device,out):
    raw.load_state_dict(ck['state'],strict=True); raw.eval(); raw.harden(ck['keep'])
    strict_fp32()
    samples=[]
    for x,mask,*_ in loader:
        x=x.to(device); mask=mask.to(device)
        ref=forward(raw,x,mask)[0].logits.float().cpu()
        samples.append((x,mask,ref))
        if len(samples)==3: break
    plan=ck['plan']; raw.detach_hooks(); m=compact(raw.model,plan).eval()
    assert count(m)==plan['predicted_params']
    for x,mask,ref in samples:
        pred=forward(m,x,mask).logits.float().cpu()
        print('EXPORT max_abs_error',float((pred-ref).abs().max()),flush=True)
        torch.testing.assert_close(pred,ref,atol=3e-3,rtol=3e-3)
    staged=out/'dense_staging'
    if staged.exists(): shutil.rmtree(staged)
    save_dense(m,plan,staged,proc)
    reloaded=load_dense(staged).to(device).eval()
    for x,mask,_ in samples:
        torch.testing.assert_close(forward(m,x,mask).logits,forward(reloaded,x,mask).logits,atol=1e-4,rtol=1e-4)
    print('DENSE VALIDATION',validate(reloaded,loader,proc,device),flush=True)
    dest=out/'dense'
    if dest.exists():
        backup=out/f'dense_previous_{int(time.time())}'
        dest.rename(backup)
    staged.rename(dest)
    print('DENSE EXPORT',count(m),'sparsity',1-count(m)/raw.total,'HARD MASK / DENSE / RELOAD PASS',flush=True)


def main():
    p=argparse.ArgumentParser()
    for name in ('teacher','data','out'): p.add_argument('--'+name,required=True)
    p.add_argument('--stage',choices=['prune','recover'],required=True); p.add_argument('--init')
    for name,default in [('steps',50000),('ramp',10000),('batch',1),('accum',4),('workers',2),('val-limit',400),('train-limit',0),('save-every',1000),('seed',42),('group',64)]: p.add_argument('--'+name,type=int,default=default)
    for name,default in [('sparsity',.5),('lr',2e-5),('gate-lr',.01),('dual-lr',.01),('rho-init',10.),('feat-weight',1.),('kd-weight',0.),('max-sec',40.),('keep-tol',.03),('hard-wer-max',70.)]: p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--prefix',default='auto'); p.add_argument('--amp',choices=['bf16','none'],default='bf16'); p.add_argument('--resume',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    assert a.steps>0 and a.batch==1 and a.accum>0 and a.save_every>0 and a.ramp>0 and 0<a.sparsity<1
    if a.stage=='prune': assert a.steps>=a.ramp
    if a.stage=='recover': assert a.init
    rank=int(os.environ.get('RANK',0)); local=int(os.environ.get('LOCAL_RANK',0)); world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(local); device=torch.device('cuda',local)
    if world>1: dist.init_process_group('nccl',timeout=timedelta(hours=2))
    torch.manual_seed(a.seed+rank); np.random.seed(a.seed+rank); random.seed(a.seed+rank)
    torch.backends.cuda.matmul.allow_tf32=True
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if not a.resume and (out/'last.pt').exists(): raise RuntimeError('Run already exists; set RESUME=1 or change RUN')
    proc=AutoProcessor.from_pretrained(a.teacher)
    teacher=base_model(a.teacher).to(device).eval().requires_grad_(False)
    if rank==0: print('TEACHER',count(teacher),'position',teacher.config.position_embeddings_type,'blank',teacher.config.pad_token_id,'vocab',teacher.config.vocab_size,flush=True)
    if a.stage=='recover':
        model=load_dense(a.init); plan=json.loads((Path(a.init)/'architecture.json').read_text())
    else: model=base_model(a.teacher); plan=None
    # Disable LayerDrop and SpecAugment so masks and same-frame feature matching are well-defined.
    model.config.layerdrop=0.; model.config.apply_spec_augment=False
    if model.wav2vec2_bert.adapter is not None: model.wav2vec2_bert.adapter.layerdrop=0.
    if hasattr(model.wav2vec2_bert,'masked_spec_embed'): model.wav2vec2_bert.masked_spec_embed.requires_grad_(False)
    raw=Gated(model,a.group) if a.stage=='prune' else model
    raw.to(device)
    groups=[{'params':[p for p in model.parameters() if p.requires_grad],'lr':a.lr}]
    if a.stage=='prune':
        groups.append({'params':raw.gates.parameters(),'lr':a.gate_lr,'weight_decay':0.})
        raw.plan(a.sparsity) # Fail early if budget is infeasible.
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    # Eq. 7 using normalized retained fraction. Two learned multipliers, dual ascent.
    dual=nn.Parameter(torch.tensor([0.,a.rho_init],device=device))
    dual_opt=torch.optim.AdamW([dual],lr=a.dual_lr,weight_decay=0.,maximize=True)
    ds=Speech(a.data,'train',a.max_sec,a.train_limit,a.seed)
    vd=Speech(a.data,'validation',limit=a.val_limit,seed=a.seed) if rank==0 else None
    prefix=a.prefix
    if prefix=='auto':
        obj=[detect_prefix(teacher,proc,vd,device) if rank==0 else None]
        if world>1: dist.broadcast_object_list(obj,src=0)
        prefix=obj[0]
    if rank==0: print('LABEL PREFIX',prefix,flush=True)
    collate=CollateBert(proc,model.config.vocab_size,model.config.pad_token_id,prefix)
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=a.seed)
    loader=DataLoader(ds,batch_size=a.batch,sampler=sampler,collate_fn=collate,num_workers=a.workers,pin_memory=True)
    val=DataLoader(vd,batch_size=1,collate_fn=collate,num_workers=0) if rank==0 else None
    step=epoch=offset=0; best=float('inf')
    if a.resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        for k,v in ck['args'].items():
            if k in ('resume','save_every','workers','hard_wer_max','keep_tol'): continue
            if k=='steps' and a.steps>=v: continue
            if getattr(a,k)!=v: raise ValueError(f'resume argument changed: {k}')
        assert ck['world']==world and ck['prefix']==prefix
        raw.load_state_dict(ck['state']); opt.load_state_dict(ck['opt']); dual.data.copy_(ck['dual']); dual_opt.load_state_dict(ck['dual_opt'])
        step,epoch,offset,best=(ck[k] for k in ('step','epoch','offset','best')); del ck
    ddp=DDP(raw,device_ids=[local],find_unused_parameters=True) if world>1 else raw
    if rank==0:
        print('PARAMS',count(model),'WORLD',world,'EFFECTIVE BATCH',world*a.batch*a.accum,'RESUME STEP',step,flush=True)
        (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    opt.zero_grad(set_to_none=True); micro=0; begin=time.time(); raw.train()
    while step<a.steps:
        sampler.set_epoch(epoch)
        for j,b in enumerate(loader):
            if j<offset: continue
            x,mask,y=[v.to(device,non_blocking=True) for v in b[:3]]
            last=(micro+1)%a.accum==0
            ctx=ddp.no_sync() if world>1 and not last else contextlib.nullcontext()
            with ctx:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.amp=='bf16'):
                    t=forward(teacher,x,mask,True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.amp=='bf16'):
                    s=forward(ddp,x,mask,True)
                if a.stage=='prune': s,remain=s
                else: remain=torch.ones((),device=device)
                ctc,kd,feat=loss_fn(s,t,model,mask,y,b[4])
                loss=ctc+a.kd_weight*kd+a.feat_weight*feat
                target=1-a.sparsity*min(1.,(step+1)/a.ramp)
                error=remain-target
                if a.stage=='prune': loss=loss+dual[0].detach()*error+dual[1].detach()*error.square()
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
                (loss/a.accum).backward()
            micro+=1
            if not last: continue
            torch.nn.utils.clip_grad_norm_(raw.parameters(),5.,error_if_nonfinite=True)
            opt.step(); opt.zero_grad(set_to_none=True)
            if a.stage=='prune':
                # Constraint is identical across ranks because gate parameters are synchronized.
                dual_opt.zero_grad(set_to_none=True)
                e=raw.expected().detach()-target
                (dual[0]*e+dual[1]*e.square()).backward(); dual_opt.step()
                with torch.no_grad(): dual[1].clamp_(min=0.)
            step+=1
            if rank==0 and (step==1 or step%25==0):
                print(f'{a.stage} step={step}/{a.steps} loss={loss.item():.4f} ctc={ctc.item():.4f} kd={kd.item():.4f} feat={feat.item():.4f} expected_keep={remain.item():.4f} target_keep={target:.4f} dual={dual.detach().tolist()} elapsed={time.time()-begin:.0f}s',flush=True)
            if step%a.save_every==0 or step==a.steps:
                if world>1: dist.barrier()
                if rank==0:
                    if a.stage=='prune':
                        raw.eval(); ex=float(raw.expected().detach()); soft=validate(raw,val,proc,device)
                        hp,keep=raw.plan(a.sparsity); raw.harden(keep); hard=validate(raw,val,proc,device); raw.hard=None
                        actual=hp['predicted_params']/raw.total
                        eligible=a.smoke or (step>=a.ramp and abs(ex-(1-a.sparsity))<=a.keep_tol and abs(actual-(1-a.sparsity))<=.01 and hard['normalized_wer']<=a.hard_wer_max)
                        metrics=dict(step=step,expected_keep=ex,target_keep=target,actual_keep=actual,soft=soft,hard=hard,eligible=eligible)
                        print('PRUNE VALIDATION',json.dumps(metrics),flush=True)
                        if eligible and hard['selection_score']<best:
                            best=hard['selection_score']; atomic(dict(state=raw.state_dict(),plan=hp,keep=keep,step=step,metrics=metrics),out/'best_gated.pt')
                    else:
                        metrics=dict(step=step,**validate(raw,val,proc,device)); print('VALIDATION',json.dumps(metrics),flush=True)
                        if metrics['selection_score']<best:
                            best=metrics['selection_score']; save_dense(raw,plan,out/'best',proc)
                    with (out/'validation.jsonl').open('a') as f: f.write(json.dumps(metrics)+'\n')
                    atomic(dict(state=raw.state_dict(),opt=opt.state_dict(),dual=dual.detach(),dual_opt=dual_opt.state_dict(),step=step,epoch=epoch,offset=j+1,best=best,args=vars(a),world=world,prefix=prefix),out/'last.pt')
                if world>1: dist.barrier()
                raw.train()
            if step>=a.steps: break
        offset=0; epoch+=1
    if world>1: dist.barrier()
    if a.stage=='prune' and rank==0:
        if not (out/'best_gated.pt').exists():
            raise RuntimeError('No eligible hard-mask checkpoint; inspect validation.jsonl and resume pruning. No dense export made.')
        del opt,ddp,teacher
        torch.cuda.empty_cache()
        ck=torch.load(out/'best_gated.pt',map_location='cpu',weights_only=False)
        print('EXPORTING BEST STEP',ck['step'],flush=True)
        export(raw,ck,val,proc,device,out)
    if world>1: dist.destroy_process_group()

if __name__=='__main__': main()
