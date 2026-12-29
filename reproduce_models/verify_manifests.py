#!/usr/bin/env python3
"""Verify local historical manifests; never copy audio or transcript data."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('data',type=Path);a=p.parse_args()
expected=json.loads((Path(__file__).resolve().parent/'evidence/dataset_manifest_sha256.json').read_text())['manifests']
ok=True
for n,h in expected.items():
    f=a.data/n; actual=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else 'missing';same=actual==h;ok &= same;print(n,'PASS' if same else 'MISMATCH',actual)
raise SystemExit(0 if ok else 1)
