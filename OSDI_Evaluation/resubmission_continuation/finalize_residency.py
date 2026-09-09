"""Copy final factual tracker updates after a verified R9-I/J/K custody receipt."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from evidence import REPO, snapshot, seal, verify, digest, write_json
from close_packet import patch_sections


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--closure', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.closure)
    closure = json.loads((a.closure / 'closure.json').read_text())
    packet = closure['packet']
    if packet not in ('R9-I', 'R9-J', 'R9-K', 'R9-L'): raise ValueError('R9-I/J/K/L only')
    backup = Path(closure['backup']).resolve()
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    if backup == approved or not backup.is_relative_to(approved): raise ValueError('unapproved backup')
    receipt_path = backup / 'BACKUP_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text())
    if not receipt['verified'] or not receipt['copy_only']: raise ValueError('custody not complete')
    copied_closure = backup / a.closure.resolve().relative_to(REPO)
    verify(copied_closure)
    if digest(copied_closure / 'manifest.json') != digest(a.closure / 'manifest.json'):
        raise ValueError('closure copy differs')
    allowed = {'DJINN_RESUBMISSION_MASTER_PLAN.md',
               f'OSDI_Evaluation/resubmission_continuation/RESULTS_{packet.replace("-", "")}_20260908.md'}
    for entry in json.loads((a.closure / 'source_manifest.json').read_text())['files']:
        path = Path(entry['original'])
        if str(path.relative_to(REPO)) not in allowed and digest(path) != entry['sha256']:
            raise ValueError('non-record source changed after closure: ' + str(path))
    old = patch_sections((a.closure / 'tracked.patch').read_text())
    new = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
    if not changed <= allowed: raise ValueError('non-record tracked patch changed')
    out_path = a.out.resolve()
    prefix = '20260908_' + packet.lower().replace('-', '') + '_'
    if out_path.parent != REPO / 'artifacts/resubmission' or not out_path.name.startswith(prefix):
        raise ValueError('fresh in-scope final record required')
    out = snapshot(a.out)
    write_json(out / 'final_record.json', {'closure_manifest_sha256': digest(a.closure / 'manifest.json'),
        'backup_receipt_sha256': digest(receipt_path), 'changed_tracked_after_closure': sorted(changed),
        'non_record_sources_unchanged': True, 'independent_storage_replication': False})
    seal(out)
    target = backup / out.resolve().relative_to(REPO)
    shutil.copytree(out, target); verify(target)
    if digest(out / 'manifest.json') != digest(target / 'manifest.json'): raise ValueError('final copy mismatch')
    write_json(backup / 'FINAL_RECORD_RECEIPT.json', {'verified': True, 'copy_only': True,
        'source': str(out), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json'),
        'base_backup_receipt_sha256': digest(receipt_path)})
    print(json.dumps({'final_record_preserved': True, 'receipt': str(backup / 'FINAL_RECORD_RECEIPT.json')}))


if __name__ == '__main__': main()
