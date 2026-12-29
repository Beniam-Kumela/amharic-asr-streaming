#!/usr/bin/env python3
"""Report known release blockers; do not certify licensing or hardware parity."""
import csv, json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
d=r/'reproduce_figures/data'
issues=[]
if not (d/'buffered_accuracy.csv').exists(): issues.append('Missing buffered held-out accuracy aggregate')
with (d/'context_figure3.csv').open() as f:
    if any(x['status']!='verified' for x in csv.DictReader(f)): issues.append('Figure 3 primary-data reconciliation incomplete')
if not json.loads((r/'reproduce_models/evidence/dataset_manifest_sha256.json').read_text()).get('historical_revision'): issues.append('Historical WAXAL revision unknown (document limitation)')
if not any(p.is_file() and p.name!='README.md' for p in (r/'LICENSES').rglob('*')): issues.append('Full upstream license texts not bundled (see LICENSES/README.md; rights and notices review remains)')
for x in issues: print('REVIEW:',x)
print('Manual checks: native parity, resource links, final paper, rights and notices.')
raise SystemExit(1 if issues else 0)
