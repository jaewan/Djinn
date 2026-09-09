#!/usr/bin/env python3
"""Reduce completed N-CAP captures; incomplete campaigns cannot produce a ratio.

Replicates are fresh processes, not individual tokens or warm calls. No
statistical-significance claim follows from the small number of paired runs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def validate_resources(rows, budget):
    assert rows, 'missing resource observations'
    observed_children = {p['pid'] for row in rows for p in row['processes']}
    for row in rows:
        assert not row.get('error'), 'resource observer failed'
        assert not row['unexpected_gpu_pids'], 'foreign GPU process'
        gpu = [(int(line.split(',')[0]), int(line.split(',')[1].strip().split()[0])*2**20)
               for line in row['gpu'].splitlines()]
        assert all(pid in observed_children for pid, _ in gpu), 'GPU PID absent from observed child tree'
        assert row['gpu_bytes_sum'] == sum(value for _, value in gpu), 'GPU reduction differs'
        assert row['host_rss_sum'] == sum(p['rss'] for p in row['processes']), 'host reduction differs'
        assert row['gpu_bytes_sum'] <= budget['gpu_bytes'], 'GPU budget exceeded'
        assert row['host_rss_sum'] <= budget['host_rss_bytes'], 'host budget exceeded'
    return len(rows)


def verify_inventory(directory):
    hashes = json.loads((directory/'SHA256.json').read_text())
    assert hashes, 'empty capture inventory'
    for name, expected in hashes.items():
        path = (directory/name).resolve()
        assert path.is_relative_to(directory.resolve()), 'inventory escapes capture'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f'artifact changed: {name}'


def summarize_calls(arm, calls, workers, reference):
    expected = reference['generated_ids']
    warm = calls if arm == 'flexgen' else [c for c in calls if not c['cold']]
    assert warm, 'no warm calls'
    if arm == 'djinn':
        assert len(workers) == len(calls), 'missing worker observations'
        selected = [(c, w) for c, w in zip(calls, workers) if not c['cold']]
    else:
        selected = [(c, None) for c in calls]
    durations, prefill, decode, copies, execution, reserved = [], [], [], [], [], []
    for call, worker in selected:
        reply = call if arm == 'flexgen' else call['reply']
        assert reply['generated_ids'] == expected, 'generated IDs differ'
        if arm == 'djinn':
            assert reply['generated_token_count'] == len(expected), 'wrong token count'
            assert reply['session_closed'] is True, 'session did not close'
            seconds = reply['elapsed_ms'] / 1000
            steps = [s / 1000 for s in worker['forward_cuda_ms']]
            copied = worker['copied_weight_bytes']
            execution.append(worker['generation_ms'] / 1000)
            reserved.append(worker['peak_reserved_bytes'])
        else:
            seconds = call['request_seconds']
            steps = call['step_seconds']
            copied = call['weight_h2d_bytes']
            execution.append(sum(steps))
            reserved.append(call['peak_reserved'])
        assert math.isfinite(seconds) and seconds > 0, 'invalid request duration'
        assert len(steps) == len(expected), 'missing step durations'
        assert all(math.isfinite(s) and s > 0 for s in steps), 'invalid step duration'
        assert copied > 0, 'no observed weight copies'
        durations.append(seconds)
        prefill.append(steps[0])
        decode.append(statistics.mean(steps[1:]))
        copies.append(copied / len(expected))
    return dict(warm_calls=len(warm), request_median_s=statistics.median(durations),
                request_min_s=min(durations), request_max_s=max(durations),
                prefill_step_median_s=statistics.median(prefill),
                decode_step_mean_then_median_s=statistics.median(decode),
                observed_execution_median_s=statistics.median(execution),
                weight_h2d_bytes_per_pass=sorted(set(copies)),
                peak_reserved_bytes=max(reserved),
                step_scope=('CUDA events around model forward; not public TTFT'
                            if arm == 'djinn' else 'canonical FlexGen step timers; not public TTFT'))


def paired_ratios(records):
    lookup = {r['name']: r for r in records}
    assert len(lookup) == len(records), 'duplicate capture name'
    ratios = []
    for i in range(1, 4):
        names = [f'pair{i}_{arm}' for arm in ('djinn', 'flexgen')]
        assert all(name in lookup for name in names), 'missing paired capture'
        d, f = [lookup[name] for name in names]
        for record in (d, f):
            assert record['capture_status'] == 'PASS', 'invalid paired capture'
            assert record['resource_violation_count'] == 0, 'resource violation'
            assert record['resource_samples'] > 0, 'missing resource observations'
        ratios.append(d['summary']['request_median_s'] / f['summary']['request_median_s'])
    return dict(djinn_over_flexgen_by_pair=ratios, minimum=min(ratios), maximum=max(ratios),
                geometric_mean=math.exp(statistics.mean(math.log(r) for r in ratios)),
                note='Three process pairs; warm calls are not independent replicate processes.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture', type=Path)
    a = ap.parse_args()
    read = lambda path: json.loads(path.read_text())
    declaration = read(a.capture/'declaration.json')
    assert declaration['status'] == 'PASS', 'campaign incomplete'
    records = read(a.capture/'records.json')
    assert len(records) == 9, 'missing screen or pair'
    identities = {}
    for record in records:
        directory = a.capture/record['name']
        verify_inventory(directory)
        resources = [json.loads(line) for line in
                     (a.capture/(record['name']+'_resources.jsonl')).read_text().splitlines()]
        assert validate_resources(resources, declaration['budgets']) == record['resource_samples']
        assert record['returncode'] == 0 and record['resource_violation_count'] == 0
        manifest = read(directory/'manifest.json')
        assert manifest['status'] == 'PASS' and not manifest['source_drift'], 'invalid source/capture'
        assert manifest['reference_sha256'] == declaration['reference_sha256'], 'reference changed'
        arm = record['arm']
        if arm in identities:
            assert identities[arm] == manifest['source_sha256'], 'source differs between arm repeats'
        identities[arm] = manifest['source_sha256']
        calls = read(directory/'calls.json')
        workers = read(directory/'worker_calls.json') if arm == 'djinn' else []
        record['summary'] = summarize_calls(arm, calls, workers, read(directory/'reference.json'))
        count = 3 if record['name'].startswith('screen_') else 5
        assert record['summary']['warm_calls'] == count, 'wrong repetition count'
        assert record['summary']['peak_reserved_bytes'] <= declaration['budgets']['gpu_bytes'], 'allocator peak exceeds budget'
        assert record['summary']['request_median_s'] == record['median_request_seconds'], 'record/reduction mismatch'
    screens = [r for r in records if r['name'].startswith('screen_')]
    assert sorted(r['weight_gpu_percent'] for r in screens) == [50, 60, 66]
    selected = min(screens, key=lambda r: (r['summary']['request_median_s'], r['weight_gpu_percent']))['weight_gpu_percent']
    assert selected == declaration['selected_policy'], 'selection rule changed'
    print(json.dumps(dict(records=records, paired=paired_ratios(records),
                          scope='Warm single-request latency at one checkpoint, prompt and common budget; no C2 or throughput claim.'), indent=2))


if __name__ == '__main__':
    main()
