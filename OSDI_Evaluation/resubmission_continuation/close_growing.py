"""Copy-only R9-L closure after public, application and CPU evidence gates."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--backup', type=Path, required=True)
    ap.add_argument('--qualification-audit', type=Path, required=True)
    ap.add_argument('--application-audit', type=Path, required=True)
    ap.add_argument('--cpu-gate', type=Path, required=True)
    a = ap.parse_args(); root = REPO/'artifacts/resubmission'; prefix = '20260908_r9l'
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup = a.backup.resolve()
    if backup == approved or not backup.is_relative_to(approved) or backup.exists():
        raise ValueError('fresh approved backup child required')
    for gate in (a.qualification_audit, a.application_audit, a.cpu_gate): verify(gate)
    q = json.loads((a.qualification_audit/'summary.json').read_text())
    app = json.loads((a.application_audit/'summary.json').read_text())
    if not q['qualified'] or not q['mutation_checks_pass']: raise ValueError('qualification gate')
    if not app['qualified'] or not app['mutation_checks_pass']: raise ValueError('application gate')
    qualified = q['qualification_binding']
    if app['qualification_binding'] != qualified: raise ValueError('application qualification binding mismatch')
    for path, expected in qualified['sources'].items():
        if digest(path) != expected: raise ValueError('live execution source differs from qualification: '+path)
    if json.loads((a.cpu_gate/'command.json').read_text())['returncode']: raise ValueError('CPU gate')
    before = root/(prefix+'_preintegration_v1'); verify(before)
    old = patch_sections((before/'tracked.patch').read_text())
    now = patch_sections(subprocess.check_output(['git','diff','HEAD'], cwd=REPO, text=True))
    changed = sorted(k for k in old.keys()|now.keys() if old.get(k) != now.get(k))
    if not set(changed) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}: raise ValueError('unscoped tracked edit')
    prior = root/'20260908_r9j_closure_v1'; verify(prior)
    entries = json.loads((prior/'source_manifest.json').read_text())['files']
    runtime = [e for e in entries if Path(e['original']).is_relative_to(REPO/'djinn')]
    actual = {str(p.resolve()) for p in (REPO/'djinn').rglob('*.py')}
    if actual != {e['original'] for e in runtime}: raise ValueError('runtime inventory changed')
    runtime_changed = [str(Path(e['original']).relative_to(REPO)) for e in runtime if digest(e['original']) != e['sha256']]
    if set(runtime_changed) != {'djinn/server/continuation_contract.py','djinn/server/head_continuation.py'}:
        raise ValueError('unexpected runtime changes from closed R9-J')
    for directory in sorted(root.glob(prefix+'*')):
        if directory.is_dir() and not (directory/'manifest.json').exists():
            if '_logs_' not in directory.name: raise ValueError('unsealed non-log capture '+str(directory))
            statuses = list(directory.glob('*.status.json'))
            if not statuses or len(statuses) != len(list(directory.glob('*.log'))):
                raise ValueError('incomplete log directory')
            for status_file in statuses:
                status = json.loads(status_file.read_text())
                if status['returncode'] or status['failure'] or status['final_gpu_census'] or not status['exclusive_host']:
                    raise ValueError('GPU guard incomplete')
            seal(directory)
    captures = sorted(p for p in root.glob(prefix+'*') if p.is_dir())
    for capture in captures: verify(capture)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('GPU not idle; no process touched')
    out = snapshot(a.out, [Path(p) for p in actual])
    write_json(out/'closure.json', {'packet': 'R9-L', 'backup': str(backup),
        'disposition': 'NARROW', 'runtime_changed': runtime_changed, 'runtime_inventory': len(runtime),
        'changed_tracked_patches': changed, 'other_tracked_patches_preserved': True,
        'independent_storage_replication': False, 'no_commits': True,
        'qualification_audit': {'path': str(a.qualification_audit), 'manifest_sha256': digest(a.qualification_audit/'manifest.json')},
        'application_audit': {'path': str(a.application_audit), 'manifest_sha256': digest(a.application_audit/'manifest.json')},
        'captures': [{'path': str(p), 'manifest_sha256': digest(p/'manifest.json')} for p in captures]})
    seal(out); backup.mkdir(parents=True, exist_ok=False); receipt=[]
    for capture in captures+[out]:
        target = backup/capture.resolve().relative_to(REPO); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(capture, target); verify(target)
        if digest(capture/'manifest.json') != digest(target/'manifest.json'): raise ValueError('copy mismatch')
        receipt.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': receipt})
    print(json.dumps({'verified_captures': len(receipt), 'receipt': str(backup/'BACKUP_RECEIPT.json')}))


if __name__ == '__main__': main()
