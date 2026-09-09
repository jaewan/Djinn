"""Copy-only closure for the fixed R9-O source/CPU assessment; no GPU work."""
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    root = REPO / 'artifacts/resubmission'
    prefix = '20260908_r9o_'
    pre = root / (prefix + 'prework_v1')
    verify(pre)
    before = json.loads((pre / 'scope.json').read_text())['runtime']
    live = {str(p.relative_to(REPO)): digest(p) for p in sorted((REPO / 'djinn').rglob('*.py'))}
    if not before or before != live:
        raise ValueError('runtime inventory changed during assessment')
    source = json.loads((pre / 'source_manifest.json').read_text())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if source['head'] != head:
        raise ValueError('HEAD changed')
    for entry in source['files']:
        if Path(entry['original']) == REPO / 'DJINN_RESUBMISSION_MASTER_PLAN.md':
            continue
        if digest(entry['original']) != entry['sha256']:
            raise ValueError('pre-existing captured source changed: ' + entry['original'])
    old = patch_sections((pre / 'tracked.patch').read_text())
    new = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    delta = sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p))
    if delta != ['DJINN_RESUBMISSION_MASTER_PLAN.md']:
        raise ValueError('unexpected tracked delta: ' + repr(delta))
    gates = {}
    for name, test in (('djinn_cpu_v1', 'test_head_continuation.py'),
                       ('nn_cpu_v1', 'test_head_nnsight_backend.py')):
        gate = root / (prefix + name)
        verify(gate)
        command = json.loads((gate / 'command.json').read_text())
        if (command['returncode'] != 0 or command['cuda_visible_devices'] != ''
                or command['host_lock'] != 'exclusive'
                or not any(Path(arg).name == test for arg in command['command'])):
            raise ValueError('required CPU execution absent/failed')
        for entry in json.loads((gate / 'source_manifest.json').read_text())['files']:
            if Path(entry['original']).suffix == '.py' and digest(entry['original']) != entry['sha256']:
                raise ValueError('CPU-gated Python source changed')
        gates[name] = {'manifest_sha256': digest(gate / 'manifest.json'), 'command': command}
    audit = root / (prefix + 'source_audit_v1')
    verify(audit)
    inventory = json.loads((audit / 'source_audit.json').read_text())
    for stage in inventory['stages']:
        capture = root / stage['capture']
        verify(capture)
        if digest(capture / 'manifest.json') != stage['manifest_sha256']:
            raise ValueError('assessed capture changed')
    if inventory['runtime_unchanged_from_prework'] != len(live):
        raise ValueError('inventory/result disagreement')
    backup = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9o_20260908')
    out_path = root / (prefix + 'closure_v1')
    if backup.exists() or out_path.exists():
        raise ValueError('fresh copy-only destinations required')
    captures = sorted(p for p in root.glob(prefix + '*') if p.is_dir())
    for capture in captures:
        if capture.is_symlink():
            raise ValueError('symlink capture is not a custody source')
        verify(capture)
    out = snapshot(out_path, extra=tuple((REPO / 'djinn').rglob('*.py')))
    write_json(out / 'closure.json', {
        'packet': 'R9-O', 'disposition': 'NARROW',
        'implemented_producer_reuse': 'ESTABLISHED',
        'substantial_comparative_C3_value': 'UNESTABLISHED',
        'decision_is_research_assessment_not_automated_proof': True,
        'head': head, 'runtime_unchanged': len(live), 'tracked_delta': delta,
        'pre_existing_captured_sources_preserved_except_plan': True,
        'source_audit_manifest_sha256': digest(audit / 'manifest.json'),
        'cpu_gates': gates, 'new_gpu_experiment': False,
        'backup': str(backup), 'independent_storage_replication': False,
    })
    seal(out)
    captures.append(out)
    receipt = []
    for capture in captures:
        target = backup / capture.relative_to(REPO)
        shutil.copytree(capture, target)
        verify(target)
        if digest(capture / 'manifest.json') != digest(target / 'manifest.json'):
            raise ValueError('copied manifest differs')
        receipt.append({'source': str(capture), 'copy': str(target),
                        'manifest_sha256': digest(target / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {
        'verified': True, 'copy_only': True, 'independent_storage_replication': False,
        'captures': receipt,
    })
    print(json.dumps({'verified_captures': len(receipt), 'runtime_unchanged': len(live),
                      'receipt': str(backup / 'BACKUP_RECEIPT.json')}))


if __name__ == '__main__':
    main()
