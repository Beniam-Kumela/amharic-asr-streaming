"""Compare a matched MLX FP32 run against the saved optimized CPU replay."""
import argparse,json,math
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--cpu',required=True,type=Path);p.add_argument('--mlx',required=True,type=Path);p.add_argument('--duration',type=int,default=600);p.add_argument('--chunk',type=int,default=1280);p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
stem=f'{a.duration}s_r{a.repeat}_c{a.chunk}'
x=json.loads((a.cpu/(stem+'_memo.json')).read_text()); y=json.loads((a.mlx/(stem+'.json')).read_text())
for k in ('recording_ids','audio_seconds','chunk_ms','left_ms','repeat'):
    if x[k]!=y[k]:raise RuntimeError('Different inputs/configuration: '+k)
if y['pace']!='fast':raise RuntimeError('Compare unpaced runs only')
print(json.dumps(dict(audio_seconds=x['audio_seconds'],cpu_rtf=x['compute_rtf'],mlx_rtf=y['compute_rtf'],compute_speedup=x['compute_rtf']/y['compute_rtf'],cpu_wall_seconds=x['wall_seconds'],mlx_wall_seconds=y['wall_seconds'],wall_speedup=x['wall_seconds']/y['wall_seconds'],exact_final_transcript=x['hypothesis']==y['hypothesis'],cpu_wer=x['wer'],mlx_wer=y['wer'],cpu_cache_bytes=x['state_bytes_max'],mlx_cache_bytes=y['state_bytes_max']),indent=2))
if x['hypothesis']!=y['hypothesis']:raise SystemExit('Long-run output differs: inspect before claiming exact accuracy parity')
