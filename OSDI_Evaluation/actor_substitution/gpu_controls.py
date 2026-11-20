"""GPU qualification of existing endpoints, histories and real completion fences."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import torch
from .contract import capture_source_manifest, require
from .runner_cpu import execute_history, execute_negative_controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['actor', 'djinn'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    require(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, 'driver must be GPU-free')
    os.environ['DJINN_ACTOR_GPU_DIAGNOSTIC'] = '1'
    os.environ['DJINN_ACTOR_ASYNC_CONTROL'] = '1'
    os.environ.pop('DJINN_ACTOR_CLEAN_TIMING', None)
    torch.set_num_threads(1)
    from .adapters.actor import ActorAdapter
    from .adapters.djinn import DjinnAdapter
    cls = ActorAdapter if args.arm == 'actor' else DjinnAdapter
    histories = json.loads(Path('artifacts/actor_substitution_20260929/HISTORIES_PUBLIC.json').read_text())['histories']
    manifest = capture_source_manifest(Path.cwd())
    report = dict(arm=args.arm, status='running', source=manifest, started_ns=time.monotonic_ns(), results=[])
    report['single_write_eager'] = os.environ.get('DJINN_ACTOR_SINGLE_WRITE_EAGER') == '1'
    path = args.output/'RESULTS.json'
    path.write_text(json.dumps(report, indent=2))
    try:
        for history in histories:
            backend = cls('cuda:0', args.output/history['id'], timeout=30)
            try:
                row = execute_history(backend, history)
                diagnostic = (backend._call('inventory')['gpu_diagnostic'] if args.arm == 'actor'
                              else backend._sample('worker')['gpu_diagnostic'])
                row['gpu_diagnostic'] = diagnostic
                report['results'].append(row)
                path.write_text(json.dumps(report, indent=2))
                require(row['status'] == 'passed', str(row.get('failure')))
                require(diagnostic['cuda_initialized'], 'worker did not execute CUDA')
                if history['id'] in ('H2', 'H3a'):
                    require(diagnostic['delayed_native_writes'] > 0, 'no delayed real tensor mutation')
                    events = diagnostic['events']
                    issued = [e for e in events if e['name']=='cuda_event_issued']
                    joined = [e for e in events if e['name']=='cuda_event_after_native_fence']
                    require(issued and len(issued)==len(joined) and all(not e['complete'] for e in issued), 'each native write, including the failed write, must actually be pending')
                    require(any(e['name']=='cuda_event_after_native_fence' and e['complete'] for e in events), 'no completed CUDA fence')
                    require(not any(e['name']=='cuda_event_after_native_fence' and not e['complete'] for e in events), 'custody fence returned before CUDA completed')
                print(json.dumps(dict(arm=args.arm, history=history['id'], status=row['status'])), flush=True)
            finally:
                backend.shutdown()
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', failure=str(error), traceback=traceback.format_exc())
        raise
    finally:
        report['finished_ns'] = time.monotonic_ns()
        report['source_unchanged'] = capture_source_manifest(Path.cwd()) == manifest
        path.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
