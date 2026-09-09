"""Publish verified R9-S custody without relabeling failed/incomplete attempts.

Only invoke after the packet's writers and scientific work have stopped. Existing
artifacts are read/copied, never moved or sealed in place. Flat run records and
unsealed interrupted directories receive a new, independently sealed wrapper.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from close_packet import sections
from fleet_common import HERE, REPO, capture, digest, identity, seal, verify, write_json

APPROVED = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z')
RUNTIME_COUNT = 283
RECORD_NAME = 'CLOSURE_R9S_20260908.json'
ALLOWED_PATCH_DELTA = {'DJINN_RESUBMISSION_MASTER_PLAN.md'}


def git_state():
    return {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            'patch': subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True)}


def gpu_census():
    from run_bounded import census
    return census()


@contextmanager
def resource_locks():
    handles = []
    try:
        for name in ('host-performance.lock', 'gpu0.lock', 'gpu0-a40.lock'):
            handle = open('/tmp/djinn-resource-locks/' + name, 'a')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        for handle in reversed(handles):
            handle.close()


def _clean_gpu():
    observed = gpu_census()
    if type(observed) is not list or observed:
        raise ValueError('closure requires an observed empty live GPU census')
    return observed


def _file_rows(directory):
    directory = Path(directory)
    result = []
    for path in sorted(directory.rglob('*')):
        if path.is_symlink():
            raise ValueError('symlink in artifact input: ' + str(path))
        if path.is_file():
            result.append({'file': str(path.relative_to(directory)), 'bytes': path.stat().st_size,
                           'sha256': digest(path)})
        elif not path.is_dir():
            raise ValueError('unsupported artifact entry: ' + str(path))
    return result


def inventory(root, exclude=()):
    """All top-level input bytes, including interrupted/unsealed directories."""
    result = {'flat_files': [], 'sealed_captures': [], 'unsealed_directories': []}
    for path in sorted(Path(root).iterdir()):
        if path.name in exclude:
            continue
        if path.is_symlink():
            raise ValueError('symlink in artifact root: ' + str(path))
        if path.is_file():
            result['flat_files'].append({'file': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)})
        elif path.is_dir():
            files = _file_rows(path)
            if (path / 'manifest.json').is_file():
                verify(path)
                result['sealed_captures'].append({'directory': path.name, 'manifest_sha256': digest(path / 'manifest.json')})
            else:
                result['unsealed_directories'].append({'directory': path.name, 'files': files,
                    'empty_directories': sorted(str(p.relative_to(path)) for p in path.rglob('*')
                                                if p.is_dir() and not any(p.iterdir())),
                    'classification': 'unsealed_original_preserved_without_amendment'})
        else:
            raise ValueError('unsupported artifact root entry: ' + str(path))
    return result


def classify_status(value):
    """A zero process exit is only a launcher result, never scientific success."""
    if type(value) is not dict:
        return {'classification': 'malformed_status', 'issues': ['status is not an object']}
    issues = []
    code = value.get('returncode')
    if type(code) is not int:
        issues.append('missing_or_invalid_returncode')
    elif code != 0:
        issues.append('command_nonzero_exit')
    if 'failure' not in value:
        issues.append('missing_launcher_failure_field')
    elif value['failure'] is not None:
        issues.append('launcher_reported_failure')
    final = value.get('final_gpu_census')
    if type(final) is not list:
        issues.append('missing_or_invalid_final_gpu_census')
    elif final:
        issues.append('historical_final_gpu_census_not_empty')
    cleanup = value.get('owned_process_cleanup')
    if type(cleanup) is not dict or type(cleanup.get('after')) is not list:
        issues.append('missing_owned_cleanup_observation')
    elif cleanup['after']:
        issues.append('owned_processes_remained')
    command = value.get('command')
    if type(command) is not list or not command or any(type(part) is not str for part in command):
        issues.append('missing_or_invalid_command')
    return {'classification': 'completed_zero_exit' if not issues else 'failed_or_incomplete',
            'issues': issues, 'returncode': code, 'failure': value.get('failure'),
            'final_gpu_census': final, 'owned_process_cleanup': cleanup, 'command': command}


def classify_run_records(root, entries):
    statuses, censuses = [], []
    names = {r['file'] for r in entries}
    for entry in entries:
        path = Path(root) / entry['file']
        if path.name.endswith('.status.json') or path.name == 'status.json':
            try:
                result = classify_status(json.loads(path.read_text()))
            except (OSError, ValueError) as exc:
                result = {'classification': 'unreadable_status', 'issues': [repr(exc)]}
            statuses.append({'file': path.name, 'sha256': entry['sha256'], **result})
        elif path.name.endswith('.census.jsonl'):
            count, foreign, malformed = 0, 0, []
            with path.open() as stream:
                for number, line in enumerate(stream, 1):
                    count += 1
                    try:
                        sample = json.loads(line)
                        if type(sample) is not dict or type(sample.get('foreign')) is not list:
                            raise ValueError('missing/malformed foreign-process observation')
                        foreign += bool(sample['foreign'])
                    except ValueError as exc:
                        malformed.append({'line': number, 'error': str(exc)})
            censuses.append({'file': path.name, 'samples': count, 'foreign_samples': foreign,
                             'malformed_samples': malformed})
    stems = {name[:-4] for name in names if name.endswith('.log')}
    stems |= {name[:-13] for name in names if name.endswith('.census.jsonl')}
    stems |= {name[:-12] for name in names if name.endswith('.status.json')}
    gaps = [{'stem': stem, 'missing': [stem + suffix for suffix in ('.log', '.census.jsonl', '.status.json')
                                     if stem + suffix not in names]} for stem in sorted(stems)]
    gaps = [row for row in gaps if row['missing']]
    return {'statuses': statuses, 'status_class_counts': dict(Counter(r['classification'] for r in statuses)),
            'censuses': censuses, 'incomplete_launcher_record_groups': gaps,
            'all_recorded_launchers_zero_exit': bool(statuses) and not gaps and
                all(r['classification'] == 'completed_zero_exit' for r in statuses) and
                all(r['samples'] > 0 and not r['foreign_samples'] and not r['malformed_samples'] for r in censuses),
            'scientific_success_inferred': False}


def verify_scope(fixtures):
    verify(fixtures)
    source = json.loads((fixtures / 'source_manifest.json').read_text())
    runtime_root = (REPO / 'djinn').resolve()
    entries = [r for r in source['files'] if Path(r['original']).is_relative_to(runtime_root)]
    names = [str(Path(r['original']).resolve()) for r in entries]
    current_names = {str(p.resolve()) for p in runtime_root.rglob('*.py') if p.is_file()}
    if len(entries) != RUNTIME_COUNT or len(set(names)) != RUNTIME_COUNT or set(names) != current_names:
        raise ValueError('runtime source inventory differs from the required fixture baseline')
    if any(not Path(r['original']).is_file() or digest(r['original']) != r['sha256'] for r in entries):
        raise ValueError('runtime source content changed since fixtures_v1')
    current = git_state()
    if current['head'] != source['head']:
        raise ValueError('HEAD changed since fixtures_v1')
    old, new = sections((fixtures / 'tracked.patch').read_text()), sections(current['patch'])
    changed = sorted(path for path in old.keys() | new.keys() if old.get(path) != new.get(path))
    if not set(changed) <= ALLOWED_PATCH_DELTA:
        raise ValueError('preexisting tracked patches changed outside the master plan: ' + repr(changed))
    return {'runtime_sources_unchanged': len(entries), 'tracked_patch_changes_since_fixtures': changed,
            'other_tracked_patches_preserved': True, 'head': current['head'],
            'tracked_patch_sha256': hashlib_sha(current['patch'].encode()),
            'fixture_source_manifest_sha256': digest(fixtures / 'source_manifest.json')}


def hashlib_sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _fleet_sources():
    return {str(p.resolve()): digest(p) for pattern in ('*.py', '*.md') for p in HERE.glob(pattern)}


def _publish_record(path, value, expected_digest):
    # Atomic, exclusive publication: a failed/interrupted write cannot leave a
    # partial official closure JSON, and an existing record is never replaced.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if digest(temporary) != expected_digest:
            raise ValueError('official closure record differs from its verified backup copy')
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()


def close(root, backup, *, run_records_name='run_records_v1', closure_name='closure_v1'):
    root, backup = Path(root), Path(backup)
    approved = APPROVED.resolve()
    if root.is_symlink() or not root.is_dir() or not root.resolve().is_relative_to((REPO / 'artifacts/resubmission').resolve()):
        raise ValueError('out-of-scope/missing artifact root')
    root = root.resolve()
    if (not approved.is_dir() or backup.exists() or backup.is_symlink() or backup.resolve() == approved or
            not backup.resolve().is_relative_to(approved)):
        raise ValueError('backup must be a fresh child of the already approved destination')
    backup = backup.resolve()
    if (run_records_name == closure_name or any(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) is None
            for name in (run_records_name, closure_name))):
        raise ValueError('closure capture names must be distinct simple directory names')
    record_path = HERE / RECORD_NAME
    if record_path.exists() or record_path.is_symlink():
        raise FileExistsError(record_path)
    for name in (run_records_name, closure_name):
        if (root / name).exists() or (root / name).is_symlink():
            raise FileExistsError(root / name)
    with resource_locks():
        before_gpu = _clean_gpu()
        scope = verify_scope(root / 'fixtures_v1')
        initial = inventory(root)
        sources = _fleet_sources()
        classification = classify_run_records(root, initial['flat_files'])
        records = capture(root / run_records_name)
        flat = records / 'flat'
        flat.mkdir()
        for entry in initial['flat_files']:
            shutil.copy2(root / entry['file'], flat / entry['file'])
            if digest(flat / entry['file']) != entry['sha256']:
                raise ValueError('flat run record changed during copy')
        for item in initial['unsealed_directories']:
            destination = records / 'unsealed_originals' / item['directory']
            destination.parent.mkdir(exist_ok=True)
            shutil.copytree(root / item['directory'], destination)
            if _file_rows(destination) != item['files']:
                raise ValueError('unsealed interrupted input changed during copy')
        write_json(records / 'run_records.json', {'schema': 'r9s-run-records/1', 'original_root': str(root),
            'copy_only': True, 'originals_unmodified': True, 'input_inventory': initial,
            'launcher_classification': classification})
        seal(records)
        verify(records)
        inputs = [root / r['directory'] for r in initial['sealed_captures']] + [records]
        closure = capture(root / closure_name)
        write_json(closure / 'closure.json', {'schema': 'r9s-closure-plan/1', 'packet': 'R9-S', **scope,
            'backup_destination': str(backup), 'backup_verification_record_is_separate': True,
            'independent_storage_replication': False, 'launcher_classification': classification,
            'initial_gpu_census': before_gpu, 'unsealed_originals_archived': len(initial['unsealed_directories']),
            'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in inputs]})
        seal(closure)
        inputs.append(closure)
        backup.mkdir(parents=True, exist_ok=False)
        copies = []
        expected_backup_files = set()
        for source in inputs:
            verify(source)
            destination = backup / source.relative_to(REPO.resolve())
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
            verify(destination)
            if digest(source / 'manifest.json') != digest(destination / 'manifest.json'):
                raise ValueError('copied capture manifest differs from its source')
            expected_backup_files |= {str(p.relative_to(backup)) for p in destination.rglob('*') if p.is_file()}
            copies.append({'source': str(source), 'copy': str(destination),
                           'manifest_sha256': digest(destination / 'manifest.json')})
        if inventory(root, exclude=(run_records_name, closure_name)) != initial:
            raise ValueError('packet inputs changed or new attempts appeared during closure')
        if verify_scope(root / 'fixtures_v1') != scope or _fleet_sources() != sources:
            raise ValueError('source/patch state changed while closure was being captured')
        after_gpu = _clean_gpu()
        receipt = backup / 'BACKUP_RECEIPT.json'
        write_json(receipt, {'packet': 'R9-S', 'verified': True, 'copy_only': True, 'captures': copies,
                            'final_gpu_census': after_gpu, 'scientific_success_inferred': False})
        record = {'packet': 'R9-S', 'backup_verified': True, 'copy_only': True, 'capture_count': len(copies),
            'backup_destination': str(backup), 'backup_receipt_sha256': digest(receipt),
            'independent_storage_replication': False, **scope,
            'closure_capture': str(closure), 'closure_manifest_sha256': digest(closure / 'manifest.json'),
            'run_records_capture': str(records), 'flat_record_count': len(initial['flat_files']),
            'unsealed_originals_archived': len(initial['unsealed_directories']),
            'launcher_status_count': len(classification['statuses']),
            'launcher_status_class_counts': classification['status_class_counts'],
            'all_recorded_launchers_zero_exit': classification['all_recorded_launchers_zero_exit'],
            'scientific_success_inferred': False, 'final_gpu_census': after_gpu,
            'closed_at_utc': datetime.now(timezone.utc).isoformat()}
        backup_record = backup / RECORD_NAME
        write_json(backup_record, record)
        expected_backup_files |= {'BACKUP_RECEIPT.json', RECORD_NAME}
        actual_backup_files = {r['file'] for r in _file_rows(backup)}
        if actual_backup_files != expected_backup_files:
            raise ValueError('backup contains missing or unexpected files')
        if {p.name for p in (backup / root.relative_to(REPO.resolve())).iterdir()} != {p.name for p in inputs}:
            raise ValueError('backup capture inventory differs from final capture inventory')
        _publish_record(record_path, record, digest(backup_record))
        return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--backup', type=Path, required=True)
    ap.add_argument('--run-records-name', default='run_records_v1')
    ap.add_argument('--closure-name', default='closure_v1')
    args = ap.parse_args()
    print(json.dumps(close(args.root, args.backup, run_records_name=args.run_records_name,
                           closure_name=args.closure_name)), flush=True)


if __name__ == '__main__':
    main()
