"""Verify R9-P custody and selected-source preservation, then copy only.

No evidence is deleted, no destination is overwritten, and old unsealed
development records are not relabeled as prospectively sealed experiments.
"""
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    root = REPO / 'artifacts/resubmission'
    prefix = '20260908_r9p_'
    before = root / (prefix + 'head_before_v1')
    verify(before)
    source = json.loads((before / 'source_manifest.json').read_text())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if head != source['head']:
        raise ValueError('HEAD changed')
    allowed = {'DJINN_RESUBMISSION_MASTER_PLAN.md', 'djinn/server/head_continuation.py',
               'djinn/server/hybrid_executor.py',
               'OSDI_Evaluation/resubmission_continuation/test_head_continuation.py'}
    changed = {str(Path(entry['original']).relative_to(REPO)) for entry in source['files']
               if digest(entry['original']) != entry['sha256']}
    if changed != allowed:
        raise ValueError('unexpected selected-source delta: ' + repr(changed))
    old_patch = patch_sections((before / 'tracked.patch').read_text())
    new_patch = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    tracked = {p for p in old_patch.keys() | new_patch.keys() if old_patch.get(p) != new_patch.get(p)}
    if tracked != {'DJINN_RESUBMISSION_MASTER_PLAN.md', 'djinn/server/hybrid_executor.py'}:
        raise ValueError('unrelated tracked changes: ' + repr(tracked))

    launch = root / (prefix + 'gpu_launch_v1')
    status = json.loads((launch / 'probe.status.json').read_text())
    samples = [json.loads(line) for line in (launch / 'probe.census.jsonl').read_text().splitlines()]
    if (status['returncode'] != 0 or status['failure'] is not None or status['final_gpu_census']
            or not status['exclusive_host'] or not samples or any(row['foreign'] for row in samples)):
        raise ValueError('GPU launch incomplete/contaminated')
    if not (launch / 'manifest.json').exists():
        seal(launch)  # Launcher has exited; close its complete logs, not an active capture.
    gates = {}
    specs = {'head_continuation': 27, 'head_growing': 17, 'runtime_continuation': 36,
             'gpu_guard_cancellation': 10, 'generation_boundary_contract': 30,
             'generation_eos_accounting': 14, 'hybrid_executor_kv_residency': 2}
    for name, count in specs.items():
        capture = root / (prefix + 'final_' + name + '_v1')
        verify(capture)
        command = json.loads((capture / 'command.json').read_text())
        if command['returncode'] != 0 or command['cuda_visible_devices'] != '':
            raise ValueError('failed CPU gate: ' + name)
        if f'{count} passed' not in (capture / 'stdout.log').read_text():
            raise ValueError('reported CPU count mismatch: ' + name)
        gates[name] = {'passed': count, 'capture': capture.name}
    fence = root / (prefix + 'fence_green_v1')
    verify(fence)
    if (json.loads((fence / 'command.json').read_text())['returncode'] != 0
            or '8 passed' not in (fence / 'stdout.log').read_text()):
        raise ValueError('missing fence gate')
    gates['hybrid_failure_fence'] = {'passed': 8, 'capture': fence.name}
    for capture_name, relative in [(prefix + 'final_head_continuation_v1', 'djinn/server/head_continuation.py'),
                                   (prefix + 'final_runtime_continuation_v1', 'djinn/server/hybrid_executor.py'),
                                   (prefix + 'fence_green_v1', 'OSDI_Evaluation/resubmission_continuation/test_hybrid_failure_fence.py')]:
        if digest(root / capture_name / 'executed_source' / relative) != digest(REPO / relative):
            raise ValueError('qualified source changed: ' + relative)

    # Recheck a few decisive raw fields; selection remains researcher judgment.
    dev = REPO / 'artifacts/asplos/tp_ei_all_buffers_20260821'
    census = json.loads((dev / 'census.json').read_text())
    capacity = json.loads((dev / 'capacity.json').read_text())
    if not census['d_names_equal'] or census['D_bytes_delta'] != 0:
        raise ValueError('compiler partition evidence differs')
    curves = [[r['physical_state_bytes'] for r in capacity['arms'][arm]['rows']]
              for arm in ('djinn', 'ei_all_buffers')]
    if curves != [[500619216, 509498240, 519645696]] * 2:
        raise ValueError('compiler capacity records differ')
    n = root / '20260908_r9n_qualify_opt_djinn_exact_tail33_one_b0_v1'
    verify(n)
    meta = json.loads((n / 'result.json').read_text())['rows'][0]['metadata']
    private = sum(meta[k]['continuation']['tensor_bytes'] for k in ('donor', 'capture'))
    suffix_bytes = [meta[k]['continuation']['execution_region']['required_streamed_bytes']
                    for k in ('identity', 'donor_all_channels', 'donor_first_half_channels')]
    if private != 229826 or suffix_bytes != [0, 0, 0]:
        raise ValueError('N raw footprint/region records differ')

    backup = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9p_20260908')
    target = root / (prefix + 'closure_v1')
    if backup.exists() or target.exists():
        raise ValueError('fresh closure/backup required')
    captures = sorted(p for p in root.glob(prefix + '*') if p.is_dir())
    for capture in captures:
        if capture.is_symlink():
            raise ValueError('symlink capture refused')
        verify(capture)
    evidence_inputs = [dev / name for name in ('census.json', 'isolation.json', 'capacity.json')]
    evidence_inputs += [REPO / 'artifacts/asplos/tp_effect_census_20260821/summary.json', n / 'result.json']
    out = snapshot(target, extra=evidence_inputs)
    write_json(out / 'closure.json', {
        'packet': 'R9-P', 'head': head, 'selected_source_changes': sorted(changed),
        'tracked_patch_changes': sorted(tracked), 'other_captured_sources_and_tracked_patches_preserved': True,
        'cpu_gates': gates, 'focused_passes': sum(v['passed'] for v in gates.values()),
        'real_weight_eos_skipped': 2, 'whole_repository_regression_claim': False,
        'P0': 'SCOPED_REPAIRS_TESTED', 'P1': 'NO_CONSEQUENTIAL_CANDIDATE', 'P2': 'CLOSE_CANDIDATE',
        'P3_P4': 'NOT_SELECTED', 'P5': 'DEFERRED', 'scientific_disposition': 'NARROW',
        'assessment_not_automated_proof': True,
        'raw_crosschecks': {'compiler_curves': curves, 'N_private_bytes': private, 'N_suffix_bytes': suffix_bytes},
        'old_compiler_records_remain_unsealed_development_evidence': True,
        'gpu_audit_manifest': digest(root / (prefix + 'gpu_audit_v1') / 'manifest.json'),
        'backup': str(backup), 'independent_storage_replication': False,
        'captures': [p.name for p in captures]})
    seal(out)
    captures.append(out)
    receipt = []
    for capture in captures:
        copy = backup / capture.relative_to(REPO)
        shutil.copytree(capture, copy)
        verify(copy)
        if digest(capture / 'manifest.json') != digest(copy / 'manifest.json'):
            raise ValueError('backup manifest differs')
        receipt.append({'source': str(capture), 'copy': str(copy),
                        'manifest_sha256': digest(copy / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True,
               'independent_storage_replication': False, 'captures': receipt})
    print(json.dumps({'captures_verified_and_copied': len(captures),
                      'focused_passes': sum(v['passed'] for v in gates.values()),
                      'backup_receipt': str(backup / 'BACKUP_RECEIPT.json'), 'scientific_disposition': 'NARROW'}))


if __name__ == '__main__':
    main()
