import argparse, io, json, os, unicodedata, re, random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
import torch
from torch.utils.data import Dataset

DATA='badrex/waxalNLP-ethiopic-final'; CONFIG='amh_asr_v2'
# Explicit, approximate Ge'ez homophone families (not verified against authors' script).
HOMOPHONES=str.maketrans({chr(ord(src)+i):chr(ord(dst)+i) for src,dst in [('ሐ','ሀ'),('ኀ','ሀ'),('ሠ','ሰ'),('ዐ','አ'),('ፀ','ጸ')] for i in range(7)})

def text_clean(s):
    return ' '.join(unicodedata.normalize('NFC',s).split())

def score_clean(s, normalized=False):
    s=re.sub(r'\[(?:AMH|TIR|ORM|SID|WAL|PAD)\]|</?s>', '', s)
    if normalized: s=s.translate(HOMOPHONES)
    if normalized: s=''.join(' ' if c=='፡' else '' if unicodedata.category(c).startswith('P') else c for c in s)
    return text_clean(s)

def waveform(path):
    x,sr=sf.read(path,dtype='float32',always_2d=True); x=x.mean(1)
    if sr!=16000:
        g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g).astype('float32')
    return x

def prepare(root, splits, revision, limit, source):
    from datasets import load_dataset, Audio
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    for split in splits:
        args=[source] if source==DATA else [source,CONFIG]
        ds=load_dataset(*args,split=split,streaming=True,revision=revision).cast_column('audio',Audio(decode=False))
        folder=root/split; folder.mkdir(exist_ok=True); tmp=root/f'{split}.jsonl.tmp'; seconds=0; ids=set(); speakers=set(); n=0
        with tmp.open('w') as f:
            for i,row in enumerate(ds):
                if source==DATA and row['language']!='amh': continue
                if limit and n>=limit: break
                key=str(row['id']); assert key not in ids; ids.add(key)
                audio=row['audio']; x,sr=sf.read(io.BytesIO(audio['bytes']) if audio.get('bytes') is not None else audio['path'],dtype='float32',always_2d=True)
                x=x.mean(1); g=gcd(sr,16000)
                if sr!=16000: x=resample_poly(x,16000//g,sr//g).astype('float32')
                text=text_clean(row.get('transcription') or row.get('text') or '')
                if not text or len(x)<400 or not np.isfinite(x).all(): raise ValueError(f'invalid row {split} {key}')
                path=folder/f'{n:07d}.wav'; sf.write(path,x,16000,subtype='FLOAT')
                speaker=str(row['speaker_id']); speakers.add(speaker)
                rec=dict(audio=str(path.relative_to(root)),text=text,id=key,speaker_id=speaker,duration=len(x)/16000)
                f.write(json.dumps(rec,ensure_ascii=False)+'\n'); seconds+=rec['duration']; n+=1
                if n%1000==0: print(split,n,round(seconds/3600,2),flush=True)
        tmp.replace(root/f'{split}.jsonl'); print(split,n,seconds/3600,flush=True)
    audit(root)

def audit(root):
    root=Path(root); split_ids={}; split_speakers={}
    for split in ('train','validation','test'):
        p=root/f'{split}.jsonl'
        if not p.exists(): continue
        rows=[json.loads(l) for l in p.open()]; assert rows
        ids={r['id'] for r in rows}; assert len(ids)==len(rows)
        sp={r['speaker_id'] for r in rows}; assert '' not in sp and 'None' not in sp
        for other in split_ids:
            assert not ids & split_ids[other], f'ID leakage {split} {other}'
            assert not sp & split_speakers[other], f'speaker leakage {split} {other}'
        split_ids[split]=ids; split_speakers[split]=sp
        print(f'{split}: {len(rows)} rows, {sum(r["duration"] for r in rows)/3600:.2f} h, {len(sp)} speakers')

class Speech(Dataset):
    def __init__(self, root, split, max_sec=0, limit=0, seed=42):
        self.root=Path(root); allrows=[json.loads(l) for l in (self.root/f'{split}.jsonl').open()]
        self.rows=[r for r in allrows if not max_sec or r['duration']<=max_sec]
        print(f'{split}: using {len(self.rows)}/{len(allrows)} after duration filter',flush=True)
        if limit and limit<len(self.rows): self.rows=random.Random(seed).sample(self.rows,limit)
        assert self.rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return waveform(self.root/r['audio']),r['text'],r['id']

class Collate:
    def __init__(self,processor): self.p=processor
    def __call__(self,items):
        audio, texts, ids=zip(*items)
        # Normalize separately before padding; padding still affects temporal GroupNorm.
        x=self.p.feature_extractor(list(audio),sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
        labels=[]; tok=self.p.tokenizer
        for text in texts:
            # Keep original references for scoring; lowercase Latin and strip unsupported characters for CTC.
            vocab=tok.get_vocab(); clean=''.join(c for c in text.lower() if c==' ' or (c in vocab and c!='|'))
            seq=tok(clean,add_special_tokens=False).input_ids
            if not seq or any(t in (407,408,409,410,411,412,413,414,415) for t in seq): raise ValueError(f'Unexpected CTC labels for {text!r}')
            labels.append([409]+seq)
        y=torch.full((len(labels),max(map(len,labels))),-100,dtype=torch.long)
        for i,seq in enumerate(labels): y[i,:len(seq)]=torch.tensor(seq)
        return x.input_values,x.attention_mask,y,texts,ids

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['prepare','audit']); p.add_argument('--root',required=True); p.add_argument('--source',choices=[DATA,'google/WaxalNLP'],default=DATA); p.add_argument('--revision',default='main'); p.add_argument('--limit',type=int,default=0); p.add_argument('--splits',nargs='+',default=['train','validation','test']); a=p.parse_args()
    if a.mode=='prepare': prepare(a.root,a.splits,a.revision,a.limit,a.source)
    else: audit(a.root)
