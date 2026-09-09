"""Sequential R9-E gates. Fresh captures; source-frozen, no retry on failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from evidence import REPO, snapshot, seal, verify, digest, write_json

HERE = Path(__file__).resolve().parent
ART = REPO / 'artifacts/resubmission'
SCOPES = {'gpt2': ('20260907_r9_scope_v1', '20260907_r9_gpt2_reference_v1'),
          'opt': ('20260907_r9_4_scope_v1', '20260907_r9_4_reference_v2')}
CPU = [HERE / x for x in ('test_comparison_campaign.py', 'test_comparison_backend.py',
    'test_regions.py', 'test_runtime_continuation.py', 'test_reference_baseline.py')]
CPU += [REPO / 'tests' / x for x in ('test_vmu_text_capacity_cap.py',
    'test_asplos_vmu_shared_gpu_sizing.py', 'test_asplos_vmu_reclaim.py',
    'test_asplos_vmu_tied_weight_dedup.py', 'test_asplos_m0_text_segment_aliasing.py',
    'test_ring_backing_no_silent_fallback.py')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['cpu', 'qualify', 'pilot'], required=True)
    ap.add_argument('--tag', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gate', type=Path)
    a = ap.parse_args()
    if not a.tag.isalnum(): raise ValueError('simple fresh tag required')
    protocol_path = HERE / 'efficiency_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if a.stage != 'cpu':
        if a.gate is None: raise ValueError('completed preceding stage required')
        verify(a.gate); gate = json.loads((a.gate / 'campaign.json').read_text())
        expected = 'cpu' if a.stage == 'qualify' else 'qualify'
        if gate['stage'] != expected or not gate['completed']: raise ValueError('wrong/incomplete preceding gate')
        for entry in json.loads((a.gate / 'source_manifest.json').read_text())['files']:
            path = Path(entry['original'])
            if path.suffix in ('.py', '.json') and (not path.exists() or digest(path) != entry['sha256']):
                raise ValueError('source changed since gate: ' + str(path))
        if a.stage == 'pilot':
            audit_path = Path(gate['audit']); verify(audit_path)
            if not json.loads((audit_path / 'summary.json').read_text())['qualified']:
                raise ValueError('qualification audit failed')
    out = snapshot(a.out, CPU)
    commands, captures = [], []
    def cpu(label, args):
        commands.append([sys.executable, str(HERE / 'run_cpu.py'), '--out', str(ART / f'20260907_r9e_{label}_command_{a.tag}'),
                         '--', sys.executable] + args)
    if a.stage == 'cpu':
        for index, file in enumerate(CPU):
            cpu(f'cpu_{index:02d}', ['-m', 'pytest', '-p', 'no:cacheprovider', str(file), '-vv', '-rf'])
        cpu('previous_audit', [str(HERE / 'reaudit_previous.py'), '--original', str(ART / '20260907_r9_5_pilot_audit_v2'),
            '--out', str(ART / f'20260907_r9e_previous_audit_{a.tag}')])
    else:
        for model, configurations in protocol['configurations'].items():
            scope, reference = [ART / name for name in SCOPES[model]]
            verify(scope); verify(reference)
            orders = [list(configurations)] if a.stage == 'qualify' else protocol['arm_orders'][model]
            for block, order in enumerate(orders):
                if set(order) != set(configurations) or len(order) != len(configurations): raise ValueError('incomplete arm order')
                for configuration in order:
                    arm = configurations[configuration]['arm']
                    name = f'20260907_r9e_{model}_{a.stage}_b{block}_{configuration}_{a.tag}'
                    capture = ART / name; captures.append(capture)
                    commands.append([sys.executable, str(REPO / 'OSDI_Evaluation/resubmission_pilot/run_guarded.py'),
                        '--exclusive-host', '--timeout', '3600', '--log', str(ART / f'20260907_r9e_gpu_logs_{a.tag}' / (name + '.log')),
                        '--', sys.executable, str(HERE / 'comparison_run.py'), 'run', '--protocol', str(protocol_path),
                        '--arm', arm, '--configuration', configuration, '--mode', a.stage, '--block', str(block),
                        '--scope', str(scope), '--reference', str(reference), '--out', str(capture)])
        audit = ART / f'20260907_r9e_{a.stage}_audit_{a.tag}'
        cpu(a.stage + '_audit', [str(HERE / 'comparison_reduce.py'), '--captures', *map(str, captures), '--mutations', '--out', str(audit)])
    write_json(out / 'planned_commands.json', commands)
    report = {'stage': a.stage, 'completed': False, 'commands': [], 'captures': list(map(str, captures)),
              'audit': str(audit) if a.stage != 'cpu' else None}
    try:
        with (out / 'progress.jsonl').open('x') as progress:
            for index, command in enumerate(commands):
                print(json.dumps({'starting': index, 'total': len(commands), 'command': command}), flush=True)
                start = time.monotonic()
                with (out / f'command_{index:02d}.log').open('x') as log:
                    run = subprocess.run(command, cwd=REPO, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=log, stderr=subprocess.STDOUT)
                row = {'index': index, 'returncode': run.returncode, 'elapsed_s': time.monotonic() - start}
                report['commands'].append(row); progress.write(json.dumps(row) + '\n'); progress.flush()
                print(json.dumps(row), flush=True)
                if run.returncode: raise RuntimeError('stopped at failed command ' + str(index))
        report['completed'] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        write_json(out / 'campaign.json', report); seal(out)
    return 0 if report['completed'] else 2


if __name__ == '__main__': raise SystemExit(main())
