"""Preserve bounded R9 packet evidence and unrelated patches, copy-only backup."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from evidence import REPO, digest, seal, snapshot, verify, write_json


def patch_sections(data):
    sections = {}
    for block in re.split(r'(?m)(?=^diff --git )', data):
        if not block.startswith('diff --git '):
            continue
        match = re.match(r'diff --git a/(.+) b/(.+)\n', block)
        if not match:
            raise ValueError('unexpected diff header')
        sections[match[2]] = block
    return sections


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backup', type=Path, required=True)
    ap.add_argument('--captures', nargs='+', type=Path, required=True)
    ap.add_argument('--packet', choices=['R9-0/1', 'R9-2', 'R9-3/4/5'], default='R9-0/1')
    a = ap.parse_args()
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z')
    if not a.backup.resolve().is_relative_to(approved.resolve()) or a.backup.resolve() == approved.resolve():
        raise ValueError('backup must be a new child of the already approved destination')
    if a.backup.exists():
        raise FileExistsError(a.backup)
    for capture in a.captures:
        if not capture.resolve().is_relative_to((REPO / 'artifacts/resubmission').resolve()):
            raise ValueError('out-of-scope artifact')
        if not (capture / 'manifest.json').exists():
            expected_logs = ({'20260907_r9_3_gpu_logs', '20260907_r9_4_gpu_logs', '20260907_r9_5_gpu_logs'}
                if a.packet == 'R9-3/4/5' else {'20260907_r9_gpu_logs' if a.packet == 'R9-0/1' else '20260907_r9_2_gpu_logs'})
            if capture.name not in expected_logs:
                raise ValueError('unexpected unsealed capture')
            statuses = list(capture.glob('*.status.json'))
            count = len(list(capture.glob('*.log'))) if a.packet == 'R9-3/4/5' else 4 if a.packet == 'R9-0/1' else 6
            if not statuses: raise ValueError('no completed GPU launches')
            if len(statuses) != count or any((a.packet == 'R9-0/1' and json.loads(p.read_text())['returncode'] != 0) or
                    json.loads(p.read_text())['failure'] is not None or json.loads(p.read_text())['final_gpu_census'] for p in statuses):
                raise ValueError('GPU status not clean')
            seal(capture)
        verify(capture)
    old = patch_sections((a.scope / 'tracked.patch').read_text())
    current = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(k for k in old.keys() | current.keys() if old.get(k) != current.get(k))
    allowed = ['DJINN_RESUBMISSION_MASTER_PLAN.md']
    if a.packet == 'R9-2':
        allowed += ['djinn/core/model_execution_serializer.py', 'djinn/server/server.py', 'djinn/server/hybrid_executor.py']
    if a.packet == 'R9-3/4/5':
        allowed += ['djinn/backend/runtime/weight_hooks.py', 'djinn/backend/runtime/weight_streamer.py']
    preserved = set(changed) == set(allowed)
    inspected = [REPO / p for p in ('djinn/handlers/agent_handler.py', 'djinn/server/server.py',
        'djinn/server/hybrid_executor.py', 'djinn/server/persistent_state_store.py',
        'djinn/server/multi_tenant/kv_session_manager.py', 'djinn/server/gpu_serialization.py',
        'djinn/server/gpu_reservation.py', 'djinn/backend/runtime/unified_vmu.py',
        'tests/test_session_kv_binding.py', 'tests/test_c3_streamed_activation_custody.py')]
    out = snapshot(a.out, inspected)
    write_json(out / 'closure.json', {'packet': a.packet, 'changed_tracked_patches': changed,
        'other_tracked_edits_preserved': preserved, 'runtime_edits_by_packet': a.packet in ('R9-2', 'R9-3/4/5'),
        'backup_destination': str(a.backup), 'independent_storage_replication': False,
        'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in a.captures]})
    seal(out)
    a.backup.mkdir(parents=True, exist_ok=False)
    entries = []
    for capture in a.captures + [out]:
        target = a.backup / capture.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(capture, target)
        verify(target)
        if digest(capture / 'manifest.json') != digest(target / 'manifest.json'):
            raise ValueError('backup manifest mismatch')
        entries.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json')})
    write_json(a.backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': entries})
    print(json.dumps({'backup_verified': True, 'capture_count': len(entries),
        'other_tracked_edits_preserved': preserved, 'changed_tracked_patches': changed, 'out': str(out), 'backup': str(a.backup)}))
    return 0 if preserved else 2


if __name__ == '__main__':
    raise SystemExit(main())
