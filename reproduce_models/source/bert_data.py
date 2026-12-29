import torch
from data import text_clean

class CollateBert:
    def __init__(self, proc, vocab_size, blank, prefix='none'):
        self.proc=proc
        self.tok=proc.tokenizer
        self.vocab=self.tok.get_vocab()
        self.blank=blank
        self.vocab_size=vocab_size
        self.prefix=None if prefix=='none' else self.vocab[prefix]
        assert self.tok.pad_token_id==blank
        if self.prefix is not None:
            assert 0<=self.prefix<vocab_size and self.prefix!=blank

    def __call__(self,items):
        audio,texts,ids=zip(*items)
        # Same feature extraction as the independently benchmarked checkpoint.
        b=self.proc.feature_extractor(list(audio),sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
        x=b['input_features']; mask=b['attention_mask'].long()
        assert mask.shape==x.shape[:2]
        seqs=[]
        for t in texts:
            # Match old pipeline's lowercase and vocabulary filtering. Do not normalize homophones in targets.
            clean=''.join(c for c in text_clean(t).lower() if c==' ' or (c in self.vocab and c!='|'))
            seq=self.tok(clean,add_special_tokens=False).input_ids
            if self.prefix is not None: seq=[self.prefix]+seq
            if not seq or any(v<0 or v>=self.vocab_size or v==self.blank or v==self.tok.unk_token_id for v in seq):
                raise ValueError(f'invalid CTC label id={ids[len(seqs)]}: {seq}')
            seqs.append(seq)
        y=torch.full((len(seqs),max(map(len,seqs))),-100,dtype=torch.long)
        for i,s in enumerate(seqs): y[i,:len(s)]=torch.tensor(s)
        return x,mask,y,texts,ids
