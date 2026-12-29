#!/usr/bin/env python3
"""Check the archived research evidence; native hardware parity is separate."""
import csv, json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
d=r/'reproduce_figures/data'
issues=[]
if not (d/'buffered_accuracy.csv').exists(): issues.append('Missing buffered held-out accuracy aggregate')
with (d/'context_figure3.csv').open() as f:
    if any(x['status']!='verified' for x in csv.DictReader(f)): issues.append('Figure 3 primary-data reconciliation incomplete')
if not json.loads((r/'reproduce_models/evidence/dataset_manifest_sha256.json').read_text()).get('historical_revision'): issues.append('Historical WAXAL revision unknown (document limitation)')
for x in issues: print('REVIEW:',x)
print('Manual checks: native parity, resource links, final paper.')
raise SystemExit(1 if issues else 0)
