#!/usr/bin/env python3
"""Measure only the missing buffered CPU accuracy row on the original held-out cohort.
Run with the Mac benchmark project's Python environment. No new weights or timing runs.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

EXPECTED_TEST_SHA = '6bfc69ee77097dd19c508e938b498e57dabed088542ac1396b16a8711c2b9382'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--gate', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path,
                        help='Original trained/cached_c1280_l2000.jsonl')
    parser.add_argument('--out', required=True, type=Path)
    a = parser.parse_args()
    root = a.root.expanduser().resolve()
    out = a.out.expanduser().resolve()
    sys.path.insert(0, str(root / 'mac_stream_bench'))
    import bench
    import paper_asr
    from cache_profile import DecodeMemo
    import torch
    args = SimpleNamespace(root=str(root), gate=str(a.gate.expanduser().resolve()),
                           variant='cpu-buffered', threads=4, chunks='1280', left=2000)
    m, p, mu, sig, data, meta, port, prov, weights = paper_asr.setup(args)
    assert port is None
    audit = paper_asr.audit_test(root, data, bench.sha)
    if audit['test_sha256'] != EXPECTED_TEST_SHA or audit['count'] != 3420:
        raise RuntimeError('Test manifest differs from original held-out evaluation')
    reference = [json.loads(line) for line in a.reference.expanduser().read_text().splitlines() if line.strip()]
    ds = bench.cohort(data, 'test', 0)
    if len(reference) != len(ds) or len(ds) != 3420:
        raise RuntimeError('Held-out cohort size differs')
    if len({str(r['id']) for r in reference}) != len(ds):
        raise RuntimeError('Duplicate reference IDs')
    out.mkdir(parents=True, exist_ok=False)
    bench.write_json(out/'provenance.json', dict(model_provenance=prov, validation_setup=meta,
        test_audit=audit, reference_sha256=bench.sha(a.reference.expanduser()),
        evaluator_sha256=bench.sha(Path(__file__)), variant='cpu-buffered',
        chunk_ms=1280, left_ms=2000, packet_ms=40))
    rows = []
    c, l = bench.frames(1280), bench.frames(2000)
    with (out/'predictions.jsonl').open('x', encoding='utf-8') as f, torch.inference_mode():
        for i, (audio, ref, uid) in enumerate(ds):
            old = reference[i]
            if str(uid) != str(old['id']) or ref != old['reference'] or str(ds.rows[i]['speaker_id']) != str(old['speaker_id']):
                raise RuntimeError(f'Held-out reference mismatch at row {i}')
            # Same bounded-window recomputation and memoized decoder as timing baseline.
            sess = bench.RecomputeSession(m, p, mu, sig, c, l, 'buffered')
            sess.decoder.text = DecodeMemo(sess.decoder, sess.decoder.text)
            hyp = ''
            for start in range(0, len(audio), 640):
                stop = min(len(audio), start + 640)
                _, hyp = sess.push(audio[start:stop], final=stop == len(audio))
            r = dict(id=str(uid), speaker_id=str(ds.rows[i]['speaker_id']), reference=ref,
                     hypothesis=hyp, audio_seconds=len(audio)/16000)
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False)+'\n'); f.flush()
            if (i+1) % 50 == 0 or i+1 == len(ds):
                print('CPU BUFFERED', i+1, '/', len(ds), flush=True)
    metrics = bench.error_metrics([r['reference'] for r in rows], [r['hypothesis'] for r in rows])
    summary = dict(variant='cpu-buffered', mode='buffered', chunk_ms=1280, left_ms=2000,
                   count=len(rows), audio_hours=sum(r['audio_seconds'] for r in rows)/3600,
                   frontend='global_cmvn', weight_bytes=weights, test_manifest_sha256=audit['test_sha256'],
                   **metrics)
    bench.write_csv(out/'summary.csv', [summary])
    bench.write_json(out/'status.json', dict(status='pass', count=len(rows), kind='buffered_heldout_accuracy'))
    print('BUFFERED ACCURACY COMPLETE', json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
