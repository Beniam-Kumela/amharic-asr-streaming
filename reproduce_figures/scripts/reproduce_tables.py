#!/usr/bin/env python3
"""Generate manuscript numerical tables from archived aggregates (no inference)."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
def read(name):
    with (D/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
acc={(r['variant'],r['mode']):r for r in read('heldout_accuracy.csv')}
assert len(acc)==10 and all(int(r['count'])==3420 for r in acc.values())
assert len({r['test_manifest_sha256'] for r in acc.values()})==1
rows=[]
for variant in ('base','trained'):
    for mode in ('offline','offline_global','cached'):
        a=acc[variant,mode];rows.append(dict(checkpoint=variant,mode=mode,nWER_pct=f"{float(a['normalized_wer']):.3f}",nCER_pct=f"{float(a['normalized_cer']):.3f}"))
write('table_adaptation.csv',rows)
timing={(r['variant'],r['pace'],int(r['target_seconds'])):r for r in read('timing_summary.csv')}
assert len(timing)==28 and all(int(r['n'])==3 for r in timing.values())
buffer=None
if (D/'buffered_accuracy.csv').exists():
    buf=read('buffered_accuracy.csv');assert len(buf)==1;buffer=buf[0]
    assert (buffer['variant'],buffer['mode'],buffer['count'],buffer['chunk_ms'],buffer['left_ms'])==('cpu-buffered','buffered','3420','1280','2000')
    assert buffer['test_manifest_sha256']==acc['trained','cached']['test_manifest_sha256']
rows=[]
for v in ('cpu-buffered','cpu-cached-original','cpu-cached-memo','fp32','fp16','int8','int4'):
    a=buffer if v=='cpu-buffered' else acc[('trained' if v.startswith('cpu-') else v,'cached')]
    fast,real=timing[v,'fast',600],timing[v,'real',60]
    rows.append(dict(implementation=v,nWER_pct=f"{float(a['normalized_wer']):.3f}" if a else '',nCER_pct=f"{float(a['normalized_cer']):.3f}" if a else '',weights_MB=f"{float(fast['weight_bytes'])/1e6:.1f}",state_MB=f"{float(fast['state_bytes_max_mean'])/1e6:.2f}",RTF=f"{float(fast['compute_rtf_mean']):.5f}",first_text_s=f"{float(real['first_text_s_mean']):.3f}",finalization_ms=f"{float(real['final_after_audio_end_s_mean'])*1000:.1f}"))
write('table_deployment.csv',rows)
print('Generated adaptation and deployment tables; buffered accuracy:', 'included' if buffer else 'pending')
