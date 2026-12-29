#!/usr/bin/env python3
"""Print readable summary of per-stage diagnostic bins (standard library)."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

path=Path(sys.argv[1]); groups=defaultdict(list)
with (path/'windows.csv').open() as f:
    for row in csv.DictReader(f):
        groups[tuple(row[k] for k in ('target_seconds','repeat','chunk_ms','left_ms','variant'))].append(row)
for key,rows in groups.items():
    rows.sort(key=lambda x:float(x['window_start_s']))
    full=[r for r in rows if float(r['audio_s'])>=.95*max(float(q['audio_s']) for q in rows)]
    first,last=full[0],full[-1]
    print('\nTarget / repeat / chunk / left / variant:',*key)
    print(f"{'stage':<15} {'total sec':>12} {'first RTF':>12} {'last RTF':>12}")
    for name in ('frontend','encoder','ctc_update','tokenizer','session'):
        col=name+'_s'
        print(f'{name:<15} {sum(float(r[col]) for r in rows):12.4f} {float(first[col])/float(first["audio_s"]):12.6f} {float(last[col])/float(last["audio_s"]):12.6f}')
    print('Full windows:',len(full),'first/last cumulative token count:',first['end_token_count'],last['end_token_count'])
