"""Copy-only R9-M closure; verify runtime stayed frozen and retain failed attempts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'backup', 'gpu-audit', 'cpu-gate', 'attribution'):
        ap.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup = a.backup.resolve()
    if backup == approved or not backup.is_relative_to(approved) or backup.exists():
        raise ValueError('fresh approved backup child required')
    root = REPO / 'artifacts/resubmission'; prefix = '20260908_r9m_'
    prework = root / (prefix + 'prework_v1'); verify(prework)
    prior = json.loads((prework / 'source_manifest.json').read_text())['files']
    runtime = {e['original']: e['sha256'] for e in prior if Path(e['original']).is_relative_to(REPO / 'djinn')}
    live = {str(p.resolve()): digest(p) for p in (REPO / 'djinn').rglob('*.py')}
    if live != runtime:
        raise ValueError('runtime changed during evaluation-only packet')
    old = patch_sections((prework / 'tracked.patch').read_text())
    now = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
    if not set(changed) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}:
        raise ValueError('unscoped tracked changes')
    for gate in (a.gpu_audit, a.cpu_gate, a.attribution): verify(gate)
    gpu = json.loads((a.gpu_audit / 'summary.json').read_text())
    if gpu['qualified'] is not True or gpu['timing_claim'] is not False:
        raise ValueError('fused qualification gate')
    from fused_audit import reduce
    if reduce(Path(gpu['capture']), Path(gpu['guard']['log'])) != gpu:
        raise ValueError('qualification or its bound guard changed since audit')
    if json.loads((a.cpu_gate / 'command.json').read_text())['returncode'] != 0:
        raise ValueError('CPU gate')
    for capture in sorted(root.glob(prefix + '*')):
        if not capture.is_dir(): continue
        if not (capture / 'manifest.json').exists():
            if '_gpu_logs_' not in capture.name:
                raise ValueError('unsealed capture: ' + str(capture))
            statuses = list(capture.glob('*.status.json'))
            if len(statuses) != 1 or len(list(capture.glob('*.log'))) != 1:
                raise ValueError('expected one GPU acquisition')
            status = json.loads(statuses[0].read_text())
            if status['returncode'] or status['failure'] or status['final_gpu_census'] or not status['exclusive_host']:
                raise ValueError('GPU guard failed')
            seal(capture)
        verify(capture)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        raise ValueError('GPU not idle; no process touched')
    captures = sorted(p for p in root.glob(prefix + '*') if p.is_dir())
    out = snapshot(a.out, [Path(p) for p in runtime])
    write_json(out / 'closure.json', {'packet': 'R9-M', 'disposition': 'NARROW',
        'runtime_unchanged': True, 'runtime_files': len(runtime), 'tracked_changes': changed,
        'gpu_audit': str(a.gpu_audit), 'cpu_gate': str(a.cpu_gate), 'attribution': str(a.attribution),
        'no_commits': True, 'independent_storage_replication': False,
        'captures': [{'path': str(c), 'manifest_sha256': digest(c / 'manifest.json')} for c in captures]})
    seal(out)
    backup.mkdir(parents=True, exist_ok=False); receipt = []
    for capture in captures + [out]:
        target = backup / capture.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(capture, target); verify(target)
        if digest(target / 'manifest.json') != digest(capture / 'manifest.json'):
            raise ValueError('copy mismatch')
        receipt.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': receipt})
    print(json.dumps({'verified_captures': len(receipt), 'receipt': str(backup / 'BACKUP_RECEIPT.json')}))


if __name__ == '__main__': main()
