#!/usr/bin/env python3
"""Static release audit. Does not certify native parity or licensing."""
import ast,hashlib,json,subprocess,csv,sys
from pathlib import Path
r=Path(__file__).resolve().parents[1]
def included(p):
    parts=p.relative_to(r).parts
    if any(x.startswith('.venv') or x in ('.git','__pycache__') for x in parts): return False
    if parts[:2] in [('reproduce_models','data'),('reproduce_models','results'),('reproduce_models','runs'),('reproduce_models','logs'),('reproduce_figures','figures')]: return False
    if parts[:2]==('reproduce_models','models') and p.name!='cmvn512.json': return False
    if p.name in ('env.sh','config.local.sh','env.local.sh'): return False
    return p.is_file()
paths=[p for p in r.rglob('*') if included(p)]
py=[p for p in paths if p.suffix=='.py']
for p in py:ast.parse(p.read_text(),filename=str(p))
for p in paths:
    if p.suffix in ('.sh','.sbatch'):subprocess.run(['bash','-n',str(p)],check=True)
    if p.relative_to(r).parts[0]!='models' or p.name=='cmvn512.json':
        assert p.stat().st_size<20*1024**2,p
        assert p.suffix not in ('.pt','.safetensors','.jsonl','.wav','.flac','.ckpt'),p
assert hashlib.sha256((r/'reproduce_models/models/cmvn512.json').read_bytes()).hexdigest()==json.loads((r/'reproduce_figures/data/args.json').read_text())['stats_sha256']
with (r/'reproduce_figures/data/unified_training_losses.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==1189 and max(abs(float(x['total_loss'])-float(x['streaming_ctc'])-.5*float(x['offline_ctc'])-.1*float(x['kl_loss'])) for x in rows)<1e-5
for variant,files in json.loads((r/'reproduce_models/evidence/source_hashes_from_runs.json').read_text()).items():
    for n,h in files.items():assert hashlib.sha256((r/'reproduce_models/source'/n).read_bytes()).hexdigest()==h,(variant,n)
print(f'PASS: {len(py)} Python files; shell syntax, retained gate hashes, CMVN and training objective verified')
print('NOT VERIFIED: native training/inference, dataset revision, licensing (Figure 3 numerical reconciliation is a separate evidence check)')
