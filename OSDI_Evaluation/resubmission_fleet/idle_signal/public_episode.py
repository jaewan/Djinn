"""Bounded two-agent public diagnostic; not comparative launch qualification."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
FLEET, REPO = HERE.parent, HERE.parents[2]
sys.path[:0] = [str(REPO), str(FLEET), str(FLEET / 'public_resource_gate'),
    str(FLEET / 'service_projection'), str(FLEET / 'quick_pilot')]
from public_resource_gate import public_gate as previous
from fleet_common import capture, digest, seal, verify, write_json
from monitor import Config, run
from OSDI_Evaluation.resubmission_fleet.merged_replay.observer import DecodedCapture
from OSDI_Evaluation.resubmission_fleet.idle_signal.public_adapter import PublicAdapter
from OSDI_Evaluation.resubmission_fleet.idle_signal.schedule import Agent, run_episode


async def acquire_episode(io, cases, stage):
    if len(cases) != 2:
        raise ValueError('two fixed histories required')
    policy = os.environ['DJINN_IDLE_EPISODE_POLICY']
    io.report.update(schema='idle-signal-public/1', stage='idle-signal', policy=policy)
    adapter = PublicAdapter(io, cases, hints=previous.generation_hints,
        boundary=previous.generation_boundary)
    result = await run_episode(adapter, [Agent('s000', 0., 'tool', .25),
        Agent('s001', .05, 'tool', .25)], policy)
    io.report['schedule'] = result
    write_json(io.out / 'schedule.json', result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=('acquire', 'run', 'worker', 'client'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--oracle', type=Path)
    p.add_argument('--policy', choices=('signal', 'boundary'))
    a = p.parse_args()
    out = a.out.resolve()
    if a.role in ('acquire', 'run'):
        if a.reference is None or a.oracle is None or a.policy is None:
            p.error('explicit references and policy required')
        reference, oracle = a.reference.resolve(), a.oracle.resolve()
    if a.role == 'acquire':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('parent must hide CUDA')
        verify(reference); verify(oracle)
        capture(out, extra=list(FLEET.rglob('*.py')) + list(HERE.glob('*.md')) + [
            REPO / 'OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/owned_capture.py'])
        source = json.loads((out / 'source_manifest.json').read_text())
        command = [sys.executable, '-B', str(Path(__file__).resolve()), 'run', '--out', str(out / 'acquisition'),
            '--reference', str(reference), '--oracle', str(oracle), '--policy', a.policy]
        write_json(out / 'scope.json', dict(schema='idle-signal-diagnostic/1', policy=a.policy,
            arrivals_s=[0., .05], tool_s=[.25, .25], pressure=False,
            performance_comparison=False, command=command, reference=str(reference), oracle=str(oracle),
            reference_sha256=digest(reference / 'manifest.json'), oracle_sha256=digest(oracle / 'manifest.json')))
        status, failure = None, None
        try:
            status = run(command, out / 'worker.log', config=Config(timeout=1500, host_rss_gib=96,
                min_available_gib=8), extra_env=dict(CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        except BaseException as exc:
            failure = repr(exc)
        finally:
            changed = [r['original'] for r in source['files'] if digest(r['original']) != r['sha256']]
            passed = bool(status and status['valid_capture'] and failure is None and not changed)
            write_json(out / 'result.json', dict(acquisition_completed=passed, qualified=False,
                failure=failure, source_changed=changed))
            seal(out)
        return 0 if passed else 2
    if a.role == 'run':
        original_write = previous.write_json
        cases = json.loads((reference / 'reference.json').read_text())['fixture']['rows'][:2]
        def write(path, value):
            if Path(path).name == 'input.json':
                value = dict(value, cases=cases, idle_policy=a.policy)
            if Path(path).name == 'protocol.json':
                value = dict(value, schema='idle-signal-public-protocol/1',
                    offered_calls=['s000_v0', 's001_v0', 's000_v1', 's001_v1'],
                    scope='two distinct histories, synthetic timers, no pressure or performance qualification')
            return original_write(path, value)
        with patch.object(previous, '__file__', str(Path(__file__).resolve())), \
             patch.object(previous, 'write_json', write), \
             patch.dict(os.environ, {'DJINN_IDLE_EPISODE_POLICY': a.policy}):
            return previous.driver(out, 'small', reference, oracle)
    if a.role == 'client':
        with patch.object(previous, 'DecodedCapture', DecodedCapture), \
             patch.object(previous, 'acquire_shutdown', acquire_episode):
            asyncio.run(previous.client(out))
        return 0
    with patch.object(sys, 'argv', [str(previous.__file__), 'worker', '--out', str(out)]):
        return previous.main()


if __name__ == '__main__':
    raise SystemExit(main())
