#!/usr/bin/env python3
"""Read-only strict reduction of ring-layout captures; no discarded slow calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reduce_capture(manifest, calls, worker, reference, oracle, gpu_samples):
    require(manifest.get('status') == 'PASS', 'capture not qualified')
    require(not manifest.get('source_drift'), 'source drift')
    require(bool(gpu_samples), 'missing continuous GPU observation')
    require(all('unexpected' in s and not s['unexpected'] and 'error' not in s
                for s in gpu_samples), 'GPU overlap or missing observation')
    require(bool(reference.get('logits_last')), 'empty oracle')
    require(all(math.isfinite(v) for v in reference['logits_last']), 'nonfinite oracle')
    require(oracle.get('logits_last') == reference['logits_last'], 'oracle mismatch')
    require(bool(reference.get('generated_ids')), 'empty reference sequence')
    require(len(calls) == len(worker) and len(calls) >= 2, 'missing calls')
    require([c['index'] for c in calls] == list(range(len(calls))), 'call order/identity')
    require([c['cold'] for c in calls] == [True] + [False] * (len(calls) - 1), 'warm/cold labels')
    require(len({c['request']['session_id'] for c in calls}) == len(calls), 'reused session')
    layout = worker[0]['layout']
    n = len(reference['generated_ids'])
    for c, w in zip(calls, worker):
        reply = c['reply']
        require(c['request']['input_ids'] == reference['prompt_ids'], 'input mismatch')
        require(reply.get('generated_ids') == reference['generated_ids'], 'output mismatch')
        require(reply.get('generated_token_count') == n, 'token count mismatch')
        require(reply.get('session_closed') is True, 'session cleanup failed')
        require(reply.get('contract_present') is True, 'contract missing')
        require(w['layout'] == layout and w['backing'] == 'vmu_text_tail', 'layout/backing changed')
        require(len(w['forward_cuda_ms']) == n, 'forward count mismatch')
        require(w['copied_weight_bytes'] == n * layout['streamed_weight_bytes_per_pass'], 'copy accounting mismatch')
        times = [reply['elapsed_ms'], w['generation_ms']] + w['forward_cuda_ms']
        require(all(math.isfinite(t) and t > 0 for t in times), 'invalid timing')
    client_ms = [c['reply']['elapsed_ms'] for c in calls[1:]]
    generation_ms = [w['generation_ms'] for w in worker[1:]]
    return {
        'layout': layout, 'warm_calls': len(client_ms),
        'client_ms_all': client_ms, 'client_median_ms': statistics.median(client_ms),
        'generation_ms_all': generation_ms,
        'generation_median_ms': statistics.median(generation_ms),
        'prefill_cuda_ms_all': [w['forward_cuda_ms'][0] for w in worker[1:]],
        'decode_cuda_ms_per_step_all': [statistics.mean(w['forward_cuda_ms'][1:]) for w in worker[1:]],
        'peak_allocated_bytes_all': [w['peak_allocated_bytes'] for w in worker[1:]],
        'peak_reserved_bytes_all': [w['peak_reserved_bytes'] for w in worker[1:]],
        'copy_bytes_per_request': worker[1]['copied_weight_bytes'],
        'oracle': 'exact last-position logits and all generated ids',
    }


def read_capture(path):
    path = Path(path)
    require(not (path / 'QUALIFICATION_CORRECTION.md').exists(), 'capture has a qualification correction')
    hashes = json.loads((path / 'SHA256.json').read_text())
    for rel, sha in hashes.items():
        require(hashlib.sha256((path / rel).read_bytes()).hexdigest() == sha, f'artifact hash changed: {rel}')
    names = ['manifest', 'calls', 'worker_calls', 'reference', 'oracle_forward', 'gpu_process_samples']
    return reduce_capture(*(json.loads((path / f'{name}.json').read_text()) for name in names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', nargs='+', type=Path)
    args = parser.parse_args()
    result = {str(path): read_capture(path) for path in args.captures}
    require(len({r['layout']['capacity_bytes'] for r in result.values()}) == 1,
            'ring capacities differ; not a matched layout comparison')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
