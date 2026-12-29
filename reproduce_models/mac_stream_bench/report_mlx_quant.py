#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('root',type=Path); ap.add_argument('--prefix',default='mlx_quant'); ap.add_argument('--precisions',default='fp32,fp16,int8,int4'); a=ap.parse_args()
    variants=a.precisions.split(','); ref={}
    for precision in variants:
        folder=a.root/f'{a.prefix}_{precision}_accuracy'; path=folder/'summary.csv'
        if not path.exists(): continue
        for r in read(path):
            key=(r['chunk_ms'],r['left_ms']); wer=float(r['normalized_wer']); size=int(r['weight_bytes'])
            if precision=='fp32': ref[key]=(wer,size)
            delta=wer-ref[key][0] if key in ref else None
            print(precision, 'chunk',key[0], 'NWER',f'{wer:.3f}', 'delta pp',f'{delta:+.3f}' if delta is not None else 'NA','weight MB',f'{size/1e6:.2f}')
    for precision in variants:
        path=a.root/f'{a.prefix}_{precision}_bench'/'summary.csv'
        if not path.exists(): continue
        for r in read(path):
            rtf=float(r['compute_rtf']); print(precision,'duration',r['target_seconds'],'chunk',r['chunk_ms'],'RTF',f'{rtf:.5f}','throughput',f'{1/rtf:.2f}x','cache MiB',f'{int(r["state_bytes_max"])/2**20:.2f}')
if __name__=='__main__':main()
