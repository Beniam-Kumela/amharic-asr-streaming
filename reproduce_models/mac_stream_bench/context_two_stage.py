#!/usr/bin/env python3
"""Two-stage validation-only context search using the unchanged bench.py runner."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

CHUNKS = (80, 160, 320, 640, 1280, 2560)
LEFTS = (320, 640, 1000, 2000, 4000, 8000, -1)
IDENTITY = ('model', 'device', 'weights_sha256', 'stats_sha256',
            'source_sha256', 'benchmark_sha256', 'torch', 'transformers',
            'manifest_sha256', 'original_manifest_sha256', 'threads')


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def select(rows, tolerance):
    masked = [r for r in rows if r['mode'] == 'masked']
    expected = {(c, l) for c in CHUNKS for l in LEFTS}
    actual = {(r['chunk_ms'], r['left_ms']) for r in masked}
    if actual != expected or len(masked) != len(expected):
        raise ValueError('Expected exactly 42 distinct masked configurations')
    if not all(math.isfinite(r['normalized_wer']) and r['normalized_wer'] >= 0 for r in masked):
        raise ValueError('Invalid normalized WER')
    result = []
    for c in CHUNKS:
        group = [r for r in masked if r['chunk_ms'] == c]
        best = min(r['normalized_wer'] for r in group)
        acceptable = [r for r in group if r['normalized_wer'] <= best + tolerance + 1e-9]
        chosen = min(acceptable, key=lambda r: (r['left_ms'] == -1, r['left_ms'], r['normalized_wer']))
        result.append(dict(chunk_ms=c, left_ms=chosen['left_ms'],
                           screen_normalized_wer=chosen['normalized_wer'],
                           best_screen_normalized_wer=best,
                           screen_penalty_pp=chosen['normalized_wer'] - best))
    return result


def load_run(path, gate, n):
    if not (path / 'status.json').is_file():
        raise RuntimeError(f'Incomplete run: {path}. Move it aside before rerunning; do not delete your results blindly.')
    if read(path / 'status.json')['status'] != 'pass':
        raise RuntimeError(f'Run did not pass: {path}')
    meta = read(path / 'provenance.json')
    if meta['split'] != 'validation' or meta['args']['action'] != 'accuracy' or meta['args'].get('profile'):
        raise ValueError(f'Not a completed validation accuracy run: {path}')
    for k in IDENTITY:
        if meta[k] != gate[k]:
            raise ValueError(f'{path}: parity gate mismatch in {k}')
    cohort = read(path / 'cohort.json')
    rows = read(path / 'summary.json')
    if len(cohort) != n or len(set(cohort)) != n or not rows or any(r['utterances'] != n for r in rows):
        raise ValueError(f'{path}: unexpected cohort size (expected {n})')
    for row in rows:
        if row['mode'] == 'masked':
            c, l = row['chunk_ms'] // 20, row['left_ms']
            l = l // 20 if l >= 0 else l
            with (path / f'masked_c{c}_l{l}.jsonl').open() as f:
                ids = [json.loads(line)['id'] for line in f]
            if ids != cohort:
                raise ValueError(f'{path}: transcript/cohort mismatch')
    return rows, cohort


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--gate', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--stage', choices=('all', 'screen', 'confirm'), default='all')
    p.add_argument('--screen-limit', type=int, default=20, choices=(20, 50))
    p.add_argument('--screen-dir', type=Path, help='Reuse a completed external 20- or 50-recording sweep; match --screen-limit')
    p.add_argument('--tolerance-pp', type=float, default=1.0)
    a = p.parse_args()
    if not math.isfinite(a.tolerance_pp) or a.tolerance_pp < 0:
        p.error('Tolerance must be finite and nonnegative')
    root, gate_dir, out = (x.expanduser().resolve() for x in (a.root, a.gate, a.out))
    bench = Path(__file__).resolve().with_name('bench.py')
    gate = read(gate_dir / 'provenance.json')
    parity = read(gate_dir / 'parity.json')
    if read(gate_dir / 'status.json')['status'] != 'pass' or parity['status'] != 'pass' or parity['utterances'] < 3:
        raise RuntimeError('A successful real-checkpoint parity gate is required')
    if gate['model'] != 'unified303m' or gate['split'] != 'validation':
        raise ValueError('Use the unified303m validation gate')
    if hashlib.sha256(bench.read_bytes()).hexdigest() != gate['benchmark_sha256']:
        raise ValueError('bench.py differs from parity gate; verify again before proceeding')
    out.mkdir(parents=True, exist_ok=True)
    screen = a.screen_dir.expanduser().resolve() if a.screen_dir else out / 'screen'
    settings = dict(root=str(root), gate=str(gate_dir), screen=str(screen), screen_limit=a.screen_limit,
                    tolerance_pp=a.tolerance_pp, chunks=list(CHUNKS), lefts=list(LEFTS),
                    confirm_limit=400, identity={k: gate[k] for k in IDENTITY})
    config = out / 'search_config.json'
    if config.exists() and read(config) != settings:
        raise ValueError('Search settings changed; use a new --out directory')
    write(config, settings)

    def run(path, limit, chunks, lefts):
        cmd = [sys.executable, str(bench), 'accuracy', '--root', str(root), '--model', 'unified303m',
               '--device', gate['device'], '--threads', str(gate['threads']), '--gate', str(gate_dir),
               '--out', str(path), '--split', 'validation', '--limit', str(limit), '--modes', 'masked',
               '--chunks', ','.join(map(str, chunks)), '--lefts', ','.join(map(str, lefts)), '--warmup', '0']
        if path.exists():
            print('Reusing completed run:', path, flush=True)
        else:
            print('Running:', ' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        return load_run(path, gate, limit)

    if a.stage == 'confirm' or a.screen_dir:
        rows, ids = load_run(screen, gate, a.screen_limit)
    else:
        rows, ids = run(screen, a.screen_limit, CHUNKS, LEFTS)
    selected = select(rows, a.tolerance_pp)
    selection = out / 'selected.json'
    if selection.exists() and read(selection) != selected:
        raise ValueError('Screen selection changed; use a new --out directory')
    write(selection, selected)
    print('\nSelected configurations (ms):', flush=True)
    for r in selected:
        print(f"  chunk={r['chunk_ms']:4d} left={r['left_ms']:5d}  screen WER={r['screen_normalized_wer']:.2f}%", flush=True)
    if a.stage == 'screen':
        return

    confirmed = []
    matched = None
    for s in selected:
        c, l = s['chunk_ms'], s['left_ms']
        path = out / f'confirm_c{c}_l{l}'
        result, full_ids = run(path, 400, [c], [l])
        if full_ids[:len(ids)] != ids or (matched is not None and full_ids != matched):
            raise ValueError('Confirmation cohort does not match nested screening cohort')
        matched = full_ids
        if len(result) != 1 or (result[0]['mode'], result[0]['chunk_ms'], result[0]['left_ms']) != ('masked', c, l):
            raise ValueError(f'Wrong confirmation configuration: {path}')
        confirmed.append({**s, **result[0], 'run_dir': str(path)})
        write(out / 'confirmed.json', confirmed)
        with (out / 'confirmed.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(confirmed[0])); w.writeheader(); w.writerows(confirmed)
    write(out / 'status.json', {'status': 'pass', 'configurations': len(confirmed), 'utterances_per_configuration': 400})
    print('\nTWO-STAGE CONTEXT SEARCH PASS', flush=True)
    print(out / 'confirmed.csv', flush=True)


if __name__ == '__main__':
    main()
