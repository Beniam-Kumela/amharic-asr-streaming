#!/usr/bin/env python3
"""Frozen ASR-only paper evaluation. Additive; never changes prior gates or models."""
import argparse, csv, gc, json, random, sys, time
from pathlib import Path
from unittest.mock import patch

CPU = ('base', 'trained', 'cpu-buffered', 'cpu-cached-original', 'cpu-cached-memo')
GPU = ('fp32', 'fp16', 'int8', 'int4')


def read_manifest(path):
    rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
    ids = [str(r['id']) for r in rows]
    speakers = [str(r.get('speaker_id', '')) for r in rows]
    if not rows or len(ids) != len(set(ids)) or any(s in ('', 'None') for s in speakers):
        raise ValueError(f'Empty manifest, duplicate ID or missing speaker: {path}')
    return rows, set(ids), set(speakers)


def audit_test(root, data, sha):
    path = data / 'test.jsonl'
    rows, ids, speakers = read_manifest(path)
    audit = dict(test_sha256=sha(path), count=len(rows), speakers=len(speakers),
                 manifest_audio_hours=sum(float(r['duration']) for r in rows)/3600,
                 checked_against=[], missing_manifests=[])
    original = root / 'data/provenance/test.original.jsonl'
    if original.exists():
        orig, _, _ = read_manifest(original)
        clean = lambda rs: [{k:v for k,v in r.items() if k != 'audio'} for r in rs]
        if clean(orig) != clean(rows):
            raise RuntimeError('Test transfer changed fields other than audio paths')
        audit['test_original_sha256'] = sha(original)
    else:
        audit['test_original_sha256'] = None
    for split in ('validation', 'train'):
        p = data / f'{split}.jsonl'
        if not p.exists():
            p = root / 'data/provenance' / f'{split}.original.jsonl'
        if not p.exists():
            if split == 'validation': raise RuntimeError('Missing validation manifest')
            audit['missing_manifests'].append(split)
            continue
        _, other_ids, other_sp = read_manifest(p)
        if ids & other_ids or speakers & other_sp:
            raise RuntimeError(f'Test ID or speaker overlap with {split}')
        audit['checked_against'].append(dict(split=split,sha256=sha(p)))
    return audit


def setup(a):
    import bench
    import mlx_stage as base
    a.model = 'pruned303m' if a.variant == 'base' else 'unified303m'
    # Keep existing validation gate identity intact; evaluate test separately below.
    a.device = 'cpu'; a.split = 'validation'
    m,p,mu,sig,data,meta = bench.setup(a)
    base.require_cpu_gate(a,meta)
    port = None; prov = {'cpu':base.identity(meta)}
    if a.variant in GPU:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        from mlx_stream import Port
        g = Path(a.mlx_gate)
        if json.loads((g/'status.json').read_text())['status'] != 'pass' or json.loads((g/'provenance.json').read_text()) != base.signature(meta,mx):
            raise RuntimeError('MLX parity gate mismatch')
        a.precision = a.variant
        if a.variant == 'int4':
            import mlx_quant_search as q
            a.group=32; a.policy='denseconv'; a.keep_fp16=''; a.int8_regex=''
        else:
            import mlx_quant_stage as q
        prov = q.config_signature(meta,mx,a)
        g = Path(a.accuracy_gate)
        status = json.loads((g/'status.json').read_text())
        if (status['status'] != 'pass' or status['kind'] != 'accuracy_completed' or
            status['count'] < 400 or status['left_ms'] != a.left or
            not set(bench.numbers(a.chunks)).issubset(status['chunks']) or
            json.loads((g/'provenance.json').read_text()) != prov):
            raise RuntimeError('Validation accuracy gate missing or mismatched')
        if a.variant == 'fp32': port=Port(m,mx)
        elif a.variant == 'int4': port=q.SearchPort(m,mx,'int4',32,'denseconv','','')
        else: port=q.ReducedPort(m,mx,a.variant)
        weight_bytes = port.weight_bytes
        del m; m=None; gc.collect()
        if hasattr(mx,'clear_cache'): mx.clear_cache()
    else:
        weight_bytes=sum(x.numel()*x.element_size() for x in m.state_dict().values())
    return m,p,mu,sig,data,meta,port,prov,weight_bytes


def accuracy(a, out, m,p,mu,sig,data,port,weight_bytes):
    import bench, torch
    from unified_frontend import offline_features, stream_features
    from mlx_quant_stage import decode_features
    ds=bench.cohort(data,'test',0)
    if a.limit: # deterministic smoke only, never label a subset as final
        if a.limit>len(ds): raise ValueError('limit exceeds test size')
        ds.rows=ds.rows[:a.limit]
    cases = []
    for mode in a.modes.split(','):
        if mode in ('offline','offline_global'):
            if port is not None: raise ValueError('Offline controls use PyTorch')
            cases.append((mode,0,-1))
        elif mode=='cached':
            cases.extend((mode,c,a.left) for c in bench.numbers(a.chunks))
        else: raise ValueError(f'Unknown mode {mode}')
    if len(set(cases))!=len(cases): raise ValueError('Duplicate cases')
    summaries=[]
    for mode,cm,lm in cases:
        c=bench.frames(cm) if cm else 0; l=bench.frames(lm) if lm>=0 else -1
        key=f'{mode}_c{cm}_l{lm}'; rows=[]
        with (out/f'{key}.jsonl').open('x',encoding='utf-8') as f, torch.inference_mode():
            for i,(audio,ref,uid) in enumerate(ds):
                t=time.perf_counter()
                x=offline_features(p.feature_extractor,audio) if mode=='offline' else stream_features(p.feature_extractor,audio,mu,sig)
                prep=time.perf_counter()-t
                if port is None:
                    hyp,elapsed,cache=bench.feature_infer(m,p,x,mode,c,l,'cpu')
                else:
                    hyp,elapsed,cache=decode_features(port,p,x,c,l)
                r=dict(id=str(uid),speaker_id=str(ds.rows[i]['speaker_id']),reference=ref,hypothesis=hyp,
                       audio_seconds=len(audio)/16000,prep_seconds=prep,decode_seconds=elapsed,cache_bytes=cache)
                rows.append(r); f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
                if i%50==0 or i+1==len(ds): print(a.variant,key,i+1,'/',len(ds),flush=True)
        dur=sum(r['audio_seconds'] for r in rows)
        s=dict(variant=a.variant,mode=mode,chunk_ms=cm,left_ms=lm,count=len(rows),audio_hours=dur/3600,
               frontend='utterance_cmvn' if mode=='offline' else 'global_cmvn',weight_bytes=weight_bytes,
               cache_bytes=max(r['cache_bytes'] for r in rows),
               **bench.error_metrics([r['reference'] for r in rows],[r['hypothesis'] for r in rows]))
        summaries.append(s); bench.write_csv(out/'summary.csv',summaries); print(s,flush=True)
    bench.write_json(out/'status.json',dict(status='pass',kind='heldout_accuracy',full_test=not bool(a.limit),cases=len(cases),count=len(ds)))


def cpu_replay(m,p,mu,sig,audio,c,l,variant,pace):
    import bench, unified_live
    from cache_profile import DecodeMemo
    if variant=='cpu-buffered':
        parent=bench.RecomputeSession
        class MemoBuffered(parent):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                assert self.mode=='buffered'
                self.decoder.text=DecodeMemo(self.decoder,self.decoder.text)
        with patch.object(bench,'RecomputeSession',MemoBuffered):
            return bench.run_audio(m,p,mu,sig,audio,'buffered',c,l,'cpu',40,pace)
    if variant=='cpu-cached-original':
        return bench.run_audio(m,p,mu,sig,audio,'cached',c,l,'cpu',40,pace)
    parent=unified_live.LiveSession
    class MemoLive(parent):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.decoder.text=DecodeMemo(self.decoder,self.decoder.text)
    with patch.object(unified_live,'LiveSession',MemoLive):
        return bench.run_audio(m,p,mu,sig,audio,'cached',c,l,'cpu',40,pace)


def timing(a,out,m,p,mu,sig,data,port,weight_bytes):
    import bench, mlx_stage as base
    ds=bench.cohort(data,'validation',0)
    starts=random.Random(42).sample(range(len(ds)),a.total_repeats)
    chosen=range(a.total_repeats) if a.repeat_index is None else [a.repeat_index]
    l=bench.frames(a.left); rows=[]
    def run(audio,c,pace):
        if port is not None: return base.run_mlx(port,p,mu,sig,audio,c,l,pace)
        return cpu_replay(m,p,mu,sig,audio,c,l,a.variant,pace)
    for cm in bench.numbers(a.chunks):
        c=bench.frames(cm)
        warm,_,_=bench.make_audio(ds,2,starts[0],complete=False); run(warm,c,'fast')
        for d in bench.numbers(a.durations):
            for rep in chosen:
                audio,ref,ids=bench.make_audio(ds,d,starts[rep],complete=True)
                print('START',a.variant,cm,d,rep,flush=True)
                r=run(audio,c,a.pace)
                r.update(variant=a.variant,target_seconds=d,repeat=rep,chunk_ms=cm,left_ms=a.left,
                         pace=a.pace,weight_bytes=weight_bytes,recording_ids=ids,
                         **bench.error_metrics([ref],[r['hypothesis']]))
                bench.write_json(out/f'{d}s_r{rep}_c{cm}.json',r)
                rows.append({k:v for k,v in r.items() if k not in ('hypothesis','recording_ids')})
                bench.write_csv(out/'summary.csv',rows)
                print('DONE',r['compute_rtf'],r['wall_rtf'],flush=True)
    bench.write_json(out/'status.json',dict(status='pass',kind='paper_timing',cases=len(rows)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['accuracy','timing']); ap.add_argument('--root',required=True)
    ap.add_argument('--gate',required=True); ap.add_argument('--mlx-gate'); ap.add_argument('--accuracy-gate')
    ap.add_argument('--out',required=True); ap.add_argument('--variant',choices=CPU+GPU,required=True)
    ap.add_argument('--chunks',default='1280'); ap.add_argument('--left',type=int,default=2000)
    ap.add_argument('--modes'); ap.add_argument('--limit',type=int,default=0,help='Test smoke only; default full test')
    ap.add_argument('--durations',default='10,60,600'); ap.add_argument('--total-repeats',type=int,default=3)
    ap.add_argument('--repeat-index',type=int); ap.add_argument('--pace',choices=['fast','real'],default='fast')
    ap.add_argument('--threads',type=int,default=4); a=ap.parse_args()
    if sys.platform!='darwin': ap.error('Run on the benchmark Mac')
    if a.variant in GPU and not (a.mlx_gate and a.accuracy_gate): ap.error('MLX requires both gates')
    if a.action=='accuracy' and a.variant.startswith('cpu-'): ap.error('Use base/trained for CPU accuracy')
    if a.action=='timing' and a.variant in ('base','trained'): ap.error('Use explicit CPU timing variant')
    if a.limit<0 or a.left<0 or a.total_repeats<1 or a.threads<1 or (a.repeat_index is not None and not 0<=a.repeat_index<a.total_repeats): ap.error('Invalid count/context')
    a.modes=a.modes or ('offline,offline_global,cached' if a.variant in ('base','trained') else 'cached')
    import bench
    for c in bench.numbers(a.chunks): bench.frames(c)
    bench.frames(a.left)
    if any(d<=0 for d in bench.numbers(a.durations)): ap.error('Invalid duration')
    out=Path(a.out).expanduser().resolve(); out.mkdir(parents=True,exist_ok=False)
    m,p,mu,sig,data,meta,port,prov,weights=setup(a)
    info=dict(model_provenance=prov,validation_setup=meta,runner_sha256=bench.sha(Path(__file__)),
              memo_sha256=bench.sha(Path(__file__).with_name('cache_profile.py')),variant=a.variant,weight_bytes=weights)
    if a.action=='accuracy':
        info['test_audit']=audit_test(Path(a.root).expanduser().resolve(),data,bench.sha)
        print('TEST AUDIT',info['test_audit'],flush=True)
    bench.write_json(out/'provenance.json',info)
    if a.action=='accuracy': accuracy(a,out,m,p,mu,sig,data,port,weights)
    else: timing(a,out,m,p,mu,sig,data,port,weights)

if __name__=='__main__': main()
