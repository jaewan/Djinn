"""Reduce raw GPU activities once; never sum CPU attribution with GPU events."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def interval_union(intervals):
    total = 0.0
    end = None
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError('negative interval')
        total += stop-start if end is None or start >= end else max(0, stop-end)
        end = stop if end is None else max(end, stop)
    return total


def classify(event):
    category = event['cat']
    name = event['name'].lower()
    if category != 'kernel':
        return category
    if 'flash' in name or 'attention' in name:
        return 'attention'
    if 'gemm' in name or 'gemv' in name or 'cutlass' in name:
        return 'matrix_multiplication'
    if 'catarray' in name:
        return 'concatenation'
    if 'direct_copy' in name:
        return 'direct_copy'
    return 'other_kernels'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text())
    rows = []
    for cell in report['cells']:
        before, profile, after = cell['runs']
        if not all(r['exact_ids_vs_control'] and r['exact_logits_vs_control'] for r in cell['runs']):
            raise ValueError('observer changed outputs')
        events = json.loads(Path(profile['trace']).read_text())['traceEvents']
        gpu = [e for e in events if e.get('ph') == 'X' and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
        if not gpu:
            raise ValueError('missing GPU activities')
        groups = defaultdict(lambda: {'milliseconds': 0.0, 'count': 0})
        for event in gpu:
            group = groups[classify(event)]
            group['milliseconds'] += event['dur']/1000
            group['count'] += 1
        intervals = [(e['ts'], e['ts']+e['dur']) for e in gpu]
        mean = (before['seconds']+after['seconds'])/2
        rows.append({'phase': cell['phase'], 'native_gqa': cell['native_gqa'],
            'control_mean_seconds': mean,
            'control_drift_fraction': after['seconds']/before['seconds']-1,
            'profile_overhead_fraction': profile['seconds']/mean-1,
            'gpu_activity_sum_ms': sum(e['dur'] for e in gpu)/1000,
            'gpu_busy_union_ms': interval_union(intervals)/1000,
            'gpu_first_to_last_ms': (max(b for a,b in intervals)-min(a for a,b in intervals))/1000,
            'categories': dict(groups)})
    Path(args.output).write_text(json.dumps({'scope': __doc__, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
