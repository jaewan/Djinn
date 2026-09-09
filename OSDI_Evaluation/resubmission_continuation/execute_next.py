"""Sequential, fail-closed execution of the remaining approved A40 packets.

Each child uses the existing host/GPU guard; a failed child stops the queue. No
retry, background competitor, cloud purchase, commit or artifact overwrite.
"""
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
# Keep the venv entry point. Resolving this symlink selects the base interpreter
# and silently drops the qualified environment for child processes.
PYTHON = sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['qualify', 'services', 'pilot'], required=True)
    ap.add_argument('--tag', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--qualification', type=Path)
    ap.add_argument('--mechanics-audit', type=Path)
    a = ap.parse_args()
    if not a.tag.isalnum(): raise ValueError('simple fresh tag required')
    opt_scope, opt_ref = ART / '20260907_r9_4_scope_v1', ART / '20260907_r9_4_reference_v2'
    resident_scope, resident_ref = ART / '20260907_r9_scope_v1', ART / '20260907_r9_gpt2_reference_v1'
    for p in [opt_scope, opt_ref, resident_scope, resident_ref]: verify(p)
    mechanics_gate = None
    if a.stage == 'services':
        if a.mechanics_audit is None: raise ValueError('completed oversized mechanics audit required')
        verify(a.mechanics_audit)
        audit = json.loads((a.mechanics_audit / 'audit.json').read_text())
        if not audit.get('qualified'): raise ValueError('mechanics audit not qualified')
        # Resume only from the declared two oversized captures, not an arbitrary
        # passing resident audit. Each capture must retain the frozen inputs.
        for entry in audit['inputs']:
            capture = REPO / entry['path']
            verify(capture)
            if digest(capture / 'manifest.json') != entry['manifest_sha256']:
                raise ValueError('mechanics capture identity changed')
            identity = json.loads((capture / 'reference_identity.json').read_text())
            if (identity['scope_sha256'] != digest(opt_scope / 'manifest.json')
                    or identity['reference_sha256'] != digest(opt_ref / 'manifest.json')):
                raise ValueError('mechanics audit is not the frozen oversized operation')
        if len(audit['inputs']) != 2: raise ValueError('two mechanics replicates required')
        mechanics_gate = {'path': str(a.mechanics_audit), 'manifest_sha256': digest(a.mechanics_audit / 'manifest.json')}
    if a.stage == 'pilot':
        if a.qualification is None: raise ValueError('qualification capture required')
        verify(a.qualification)
        qualification = json.loads((a.qualification / 'campaign.json').read_text())
        if not qualification['completed'] or qualification['stage'] not in ('qualify', 'services'): raise ValueError('qualification incomplete')
        for entry in json.loads((a.qualification / 'source_manifest.json').read_text())['files']:
            p = Path(entry['original'])
            if p.suffix in ('.py', '.json') and p.exists() and digest(p) != entry['sha256']:
                raise ValueError('source changed since qualification: ' + str(p))
    out = snapshot(a.out)
    commands = []
    def cpu(name, command):
        commands.append([PYTHON, str(HERE / 'run_cpu.py'), '--out', str(ART / (name + '_command_' + a.tag)), '--', PYTHON] + command)
    def gpu(name, command, timeout=1800):
        commands.append([PYTHON, str(REPO / 'OSDI_Evaluation/resubmission_pilot/run_guarded.py'), '--log',
            str(ART / '20260907_r9_5_gpu_logs' / (name + '_' + a.tag + '.log')), '--exclusive-host', '--timeout', str(timeout), '--', PYTHON] + command)
    if a.stage in ('qualify', 'services'):
        cpu('20260907_r9_5_cpu', ['-m', 'pytest', '-p', 'no:cacheprovider', str(HERE / 'test_comparison_backend.py'),
            str(HERE / 'test_regions.py'), str(HERE / 'test_runtime_continuation.py'), str(HERE / 'test_reference_baseline.py'), '-q', '-rf'])
    if a.stage == 'qualify':
        cpu('20260907_r9_4_reference_audit', [str(HERE / 'audit_offloaded.py'), '--capture', str(opt_ref), '--scope', str(opt_scope),
            '--out', str(ART / ('20260907_r9_4_reference_audit_' + a.tag))])
        cpu('20260907_r9_3_audit_refresh', [str(HERE / 'audit_public.py'), '--captures', str(ART / '20260907_r9_3_public_v1'),
            str(ART / '20260907_r9_3_public_v2'), '--scope', str(ART / '20260907_r9_3_scope_v1'), '--reference', str(resident_ref),
            '--out', str(ART / ('20260907_r9_3_audit_refresh_' + a.tag))])
        publics = []
        for replicate in [1, 2]:
            p = ART / f'20260907_r9_4_public_{a.tag}_r{replicate}'; publics.append(p)
            gpu(f'r9_4_public_r{replicate}', [str(HERE / 'public.py'), 'run', '--scope', str(opt_scope), '--reference', str(opt_ref), '--out', str(p)])
        cpu('20260907_r9_4_public_audit', [str(HERE / 'audit_public.py'), '--captures', *map(str, publics), '--scope', str(opt_scope),
            '--reference', str(opt_ref), '--out', str(ART / ('20260907_r9_4_public_audit_' + a.tag))])
    if a.stage in ('qualify', 'services'):
        captures = []
        for model, scope, reference in [('gpt2', resident_scope, resident_ref), ('opt', opt_scope, opt_ref)]:
            for arm in ['djinn', 'retained_stepwise', 'retained_bundled', 'recompute_bundled']:
                name = f'20260907_r9_5_{model}_qual_{arm}_{a.tag}'; p = ART / name; captures.append(p)
                gpu(name, [str(HERE / 'comparison_run.py'), 'run', '--arm', arm, '--mode', 'qualify',
                    '--scope', str(scope), '--reference', str(reference), '--out', str(p)], timeout=3200)
        cpu('20260907_r9_5_qualification_audit', [str(HERE / 'comparison_reduce.py'), '--captures', *map(str, captures),
            '--mutations', '--out', str(ART / ('20260907_r9_5_qualification_audit_' + a.tag))])
    else:
        protocol = json.loads((HERE / 'comparison_protocol.json').read_text()); captures = []
        for model, scope, reference in [('gpt2', resident_scope, resident_ref), ('opt', opt_scope, opt_ref)]:
            for block, arms in enumerate(protocol['arm_orders']):
                for arm in arms:
                    name = f'20260907_r9_5_{model}_b{block}_{arm}_{a.tag}'; p = ART / name; captures.append(p)
                    gpu(name, [str(HERE / 'comparison_run.py'), 'run', '--arm', arm, '--mode', 'pilot', '--block', str(block),
                        '--scope', str(scope), '--reference', str(reference), '--out', str(p)], timeout=3200)
        cpu('20260907_r9_5_pilot_audit', [str(HERE / 'comparison_reduce.py'), '--captures', *map(str, captures),
            '--mutations', '--out', str(ART / ('20260907_r9_5_pilot_audit_' + a.tag))])
    write_json(out / 'planned_commands.json', commands)
    report = {'stage': a.stage, 'tag': a.tag, 'completed': False, 'commands': [], 'mechanics_gate': mechanics_gate}
    try:
        with (out / 'progress.jsonl').open('x') as progress:
            for index, cmd in enumerate(commands):
                print(json.dumps({'starting': index, 'total': len(commands), 'command': cmd}), flush=True)
                start = time.monotonic()
                with (out / f'command_{index:02d}.log').open('x') as log:
                    run = subprocess.run(cmd, cwd=REPO, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=log, stderr=subprocess.STDOUT)
                row = {'index': index, 'returncode': run.returncode, 'elapsed_s': time.monotonic() - start}
                report['commands'].append(row); progress.write(json.dumps(row) + '\n'); progress.flush()
                print(json.dumps(row), flush=True)
                if run.returncode != 0: raise RuntimeError('queue stopped at failed command ' + str(index))
        report['completed'] = True
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        write_json(out / 'campaign.json', report); seal(out)
    return 0 if report['completed'] else 2


if __name__ == '__main__': raise SystemExit(main())
