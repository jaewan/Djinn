"""Copy-only R9-N custody; negative qualifications and failed attempts stay intact."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'backup', 'gpu-audit', 'audit-gate'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--timing-audit', type=Path)
    ap.add_argument('--timing-gate', type=Path)
    ap.add_argument('--cpu-gates', type=Path, nargs='+', required=True)
    a = ap.parse_args()
    root = REPO / 'artifacts/resubmission'; prefix = '20260908_r9n_'
    if bool(a.timing_audit) != bool(a.timing_gate):
        raise ValueError('timing audit and execution gate must be supplied together')
    if any(root.glob(prefix + 'pilot_*')) and not a.timing_audit:
        raise ValueError('pilot captures exist; their audit cannot be omitted from closure')
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup, out_path = a.backup.resolve(), a.out.resolve()
    if backup == approved or not backup.is_relative_to(approved) or backup.exists():
        raise ValueError('fresh approved backup child required')
    paths = [out_path, a.gpu_audit.resolve(), a.audit_gate.resolve(), *[p.resolve() for p in a.cpu_gates]]
    if a.timing_audit:
        paths += [a.timing_audit.resolve(), a.timing_gate.resolve()]
    if any(p.parent != root or not p.name.startswith(prefix) for p in paths) or out_path.exists():
        raise ValueError('fresh in-scope output and named R9-N gates required')
    prework = root / (prefix + 'prework_v1'); verify(prework)
    prior = json.loads((prework / 'source_manifest.json').read_text())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if head != prior['head']: raise ValueError('HEAD changed during packet')
    runtime = {e['original']: e['sha256'] for e in prior['files']
               if Path(e['original']).is_relative_to(REPO / 'djinn')}
    live = {str(p.resolve()): digest(p) for p in (REPO / 'djinn').rglob('*.py')}
    if not runtime or set(live) != set(runtime): raise ValueError('runtime inventory changed')
    changed_runtime = sorted(str(Path(p).relative_to(REPO)) for p in live if live[p] != runtime[p])
    if changed_runtime != ['djinn/backend/runtime/ring_buffer.py']:
        raise ValueError('expected exactly one bounded runtime repair')
    old = patch_sections((prework / 'tracked.patch').read_text())
    now = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
    if not set(changed) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md', *changed_runtime}:
        raise ValueError('unscoped tracked changes')
    tests = set()
    from r9n_diagnostic import source_binding
    binding = source_binding
    if a.timing_audit:
        from r9n_timing import timing_source_binding
        binding = timing_source_binding
    for gate in a.cpu_gates:
        verify(gate); command = json.loads((gate / 'command.json').read_text())
        if command['returncode'] != 0 or command.get('host_lock') != 'exclusive' or command.get('cuda_visible_devices') != '':
            raise ValueError('failed or unisolated final CPU gate')
        binding(gate, current=True)
        tests.update(Path(s.split('::', 1)[0]).name for s in command['command'])
    if not {'test_resident_alias_layout.py', 'test_resident_view_observation.py', 'test_r9n_diagnostic.py'} <= tests:
        raise ValueError('required named CPU tests absent')
    if a.timing_audit and 'test_r9n_timing.py' not in tests:
        raise ValueError('named timing CPU test absent')
    verify(a.gpu_audit); verify(a.audit_gate)
    report = json.loads((a.gpu_audit / 'summary.json').read_text())
    audit_command = json.loads((a.audit_gate / 'command.json').read_text())
    qualified = report['qualified']; checks = report['checks']; command = audit_command['command']
    if (type(qualified) is not bool or not checks or any(type(v) is not bool for v in checks.values())
            or qualified != all(checks.values()) or report['latency_claim'] is not False
            or report['application_value_claim'] is not False):
        raise ValueError('malformed diagnostic verdict, not an admissible negative result')
    if (audit_command['returncode'] != (0 if qualified else 2)
            or audit_command.get('host_lock') != 'exclusive' or audit_command.get('cuda_visible_devices') != ''
            or not any(Path(s).name == 'r9n_diagnostic.py' for s in command) or 'audit' not in command
            or command.count('--out') != 1 or Path(command[command.index('--out') + 1]).resolve() != a.gpu_audit.resolve()
            or command.count('--campaign') != 1 or Path(command[command.index('--campaign') + 1]).resolve() != Path(report['campaign']['path']).resolve()):
        raise ValueError('audit execution does not bind the named verdict')
    campaign = Path(report['campaign']['path']); verify(campaign)
    if digest(campaign / 'manifest.json') != report['campaign']['manifest_sha256']:
        raise ValueError('audited campaign changed')
    cost_qualified = None
    if a.timing_audit:
        verify(a.timing_audit); verify(a.timing_gate)
        cost = json.loads((a.timing_audit / 'summary.json').read_text())
        executed = json.loads((a.timing_gate / 'command.json').read_text())
        cost_qualified = cost['qualified']; checks = cost['checks']; command = executed['command']
        if (type(cost_qualified) is not bool or not checks or any(type(v) is not bool for v in checks.values())
                or cost_qualified != all(checks.values()) or cost['application_value_claim'] is not False
                or cost['statistical_significance_claim'] is not False
                or (not cost_qualified and cost['contrasts'])):
            raise ValueError('malformed cost verdict, not an admissible negative result')
        if (executed['returncode'] != (0 if cost_qualified else 2)
                or executed.get('host_lock') != 'exclusive' or executed.get('cuda_visible_devices') != ''
                or not any(Path(s).name == 'r9n_timing.py' for s in command) or 'audit' not in command
                or command.count('--out') != 1 or Path(command[command.index('--out') + 1]).resolve() != a.timing_audit.resolve()
                or command.count('--campaign') != 1 or Path(command[command.index('--campaign') + 1]).resolve() != Path(cost['campaign']['path']).resolve()):
            raise ValueError('timing audit execution does not bind the named verdict')
        cost_campaign = Path(cost['campaign']['path']); verify(cost_campaign)
        if digest(cost_campaign / 'manifest.json') != cost['campaign']['manifest_sha256']:
            raise ValueError('audited timing campaign changed')
        if (Path(cost['qualification']['path']).resolve() != a.gpu_audit.resolve()
                or cost['qualification']['manifest_sha256'] != digest(a.gpu_audit / 'manifest.json')):
            raise ValueError('cost comparison does not bind the named qualification')
        audit_sources = timing_source_binding(a.timing_audit, current=True)['sources']
        if (timing_source_binding(a.timing_gate, current=True)['sources'] != audit_sources
                or timing_source_binding(cost_campaign, current=True)['sources'] != audit_sources):
            raise ValueError('timing wrapper/execution/campaign source binding changed')
    captures = sorted(p for p in root.glob(prefix + '*') if p.is_dir())
    guard_records = []
    for capture in captures:
        if capture.is_symlink(): raise ValueError('capture directory symlink is not a custody source')
        unsealed = not (capture / 'manifest.json').exists()
        if unsealed or '_logs_' in capture.name:
            logs = list(capture.glob('*.log'))
            statuses = {p for p in capture.glob('*.status.json')}
            if '_logs_' not in capture.name or not logs or statuses != {p.with_suffix('.status.json') for p in logs}:
                raise ValueError('unfinished/unsealed capture: ' + str(capture))
            for log in logs:
                status_path = log.with_suffix('.status.json')
                status = json.loads(status_path.read_text())
                if (type(status.get('returncode')) is not int or status.get('final_gpu_census') != []
                        or status.get('exclusive_host') is not True or not log.with_suffix('.census.jsonl').is_file()):
                    raise ValueError('unfinished or unisolated GPU guard')
                guard_records.append({'path': str(status_path), 'returncode': status['returncode'], 'failure': status['failure']})
            # A completed failed attempt is evidence, not a reason to discard it.
            if unsealed: seal(capture)
        verify(capture)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        raise ValueError('GPU not idle; no process touched')
    out = snapshot(out_path, [Path(p) for p in live])
    write_json(out / 'closure.json', {'packet': 'R9-N', 'disposition': 'NARROW', 'backup': str(backup),
        'head': head, 'no_commits': True, 'runtime_files': len(runtime), 'runtime_changed': changed_runtime,
        'other_runtime_unchanged': len(runtime) - len(changed_runtime), 'tracked_changes': changed,
        'diagnostic_qualified': qualified, 'qualification_latency_claim': False, 'application_value_claim': False,
        'descriptive_cost_comparison_present': bool(a.timing_audit), 'cost_qualified': cost_qualified,
        'timing_audit': str(a.timing_audit) if a.timing_audit else None,
        'timing_gate': str(a.timing_gate) if a.timing_gate else None,
        'gpu_audit': str(a.gpu_audit), 'audit_gate': str(a.audit_gate), 'cpu_gates': [str(p) for p in a.cpu_gates],
        'guard_records': guard_records, 'independent_storage_replication': False,
        'captures': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in captures]})
    seal(out); backup.mkdir(parents=True, exist_ok=False); receipt = []
    for capture in captures + [out]:
        target = backup / capture.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(capture, target); verify(target)
        if digest(target / 'manifest.json') != digest(capture / 'manifest.json'): raise ValueError('copy mismatch')
        receipt.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': receipt})
    print(json.dumps({'verified_captures': len(receipt), 'diagnostic_qualified': qualified,
                      'receipt': str(backup / 'BACKUP_RECEIPT.json')}))


if __name__ == '__main__': main()
