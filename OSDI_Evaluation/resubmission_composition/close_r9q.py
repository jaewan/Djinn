"""Close the bounded R9-Q CPU packet and preserve it with a copy-only backup.

This checks custody, runtime/source preservation and this packet's reducer tests.
It does not qualify a scientific application, CUDA behavior or runtime repairs.
Failed checks leave a sealed local closure; they never authorize a green backup.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'OSDI_Evaluation/resubmission_continuation'))
from close_packet import patch_sections
from evidence import digest, seal, snapshot, verify, write_json

ARTIFACT_ROOT = REPO / 'artifacts/resubmission'
APPROVED_BACKUP = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z')
PLAN = 'DJINN_RESUBMISSION_MASTER_PLAN.md'


def child_path(path, root):
    if path.is_symlink():
        raise ValueError('symlink destination/capture refused: ' + str(path))
    path, root = path.resolve(), root.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('path is outside the declared child scope: ' + str(path))
    return path


def write_bytes(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def runtime_census(path):
    expected = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (djinn/.+\.py)', line)
        if not match or match[2] in expected:
            raise ValueError('invalid or duplicate runtime census row: ' + repr(line))
        relative = Path(match[2])
        if relative.as_posix() != match[2] or '..' in relative.parts:
            raise ValueError('non-canonical runtime source path')
        expected[match[2]] = match[1]
    if not expected:
        raise ValueError('empty runtime census')
    listed = subprocess.check_output(
        ['rg', '--files', 'djinn', '-g', '*.py', '-0'], cwd=REPO
    ).decode().split('\0')
    names = [name for name in listed if name]
    if len(names) != len(set(names)):
        raise ValueError('duplicate current runtime source path')
    current = {name: digest(REPO / name) for name in sorted(names)}
    changed = sorted(name for name in expected.keys() | current.keys()
                     if expected.get(name) != current.get(name))
    return current, changed


def check_tracked(first_capture):
    source = json.loads((first_capture / 'source_manifest.json').read_text())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if source['head'] != head:
        raise ValueError('HEAD changed since the first diagnostic capture')
    old = patch_sections((first_capture / 'tracked.patch').read_text())
    current = patch_sections(subprocess.check_output(
        ['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(name for name in old.keys() | current.keys()
                     if old.get(name) != current.get(name))
    if set(changed) - {PLAN}:
        raise ValueError('unrelated tracked patch drift: ' + repr(changed))
    return head, changed


def run_reducer_tests(out):
    if not (HERE / 'test_probe_composition_seams.py').is_file():
        raise FileNotFoundError('the bounded reducer unittest file is missing')
    command = [sys.executable, '-B', '-m', 'unittest', 'discover',
               '-s', str(HERE), '-p', 'test_probe_composition_seams.py', '-v']
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    timed_out = False
    try:
        result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, timeout=30)
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as error:
        stdout, stderr, returncode = error.stdout or b'', error.stderr or b'', None
        timed_out = True
    write_bytes(out / 'reducer.stdout.log', stdout)
    write_bytes(out / 'reducer.stderr.log', stderr)
    count = re.search(rb'(?m)^Ran ([1-9][0-9]*) tests? in ', stderr)
    plain_ok = re.search(rb'(?m)^OK\s*$', stderr) is not None
    record = {'command': command, 'cwd': str(REPO), 'returncode': returncode,
              'timeout_seconds': 30, 'timed_out': timed_out,
              'test_methods_run': int(count[1]) if count else None,
              'unittest_plain_ok_no_skips': plain_ok,
              'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
              'scope': 'new packet reducer unittest file only'}
    write_json(out / 'reducer_command.json', record)
    if timed_out or returncode != 0 or count is None or not plain_ok:
        raise RuntimeError('packet reducer tests failed, skipped, were empty, or timed out')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--runtime-before', type=Path, required=True)
    args = parser.parse_args()
    out = child_path(args.out, ARTIFACT_ROOT)
    backup = child_path(args.backup, APPROVED_BACKUP)
    captures = [child_path(path, ARTIFACT_ROOT) for path in args.captures]
    before = child_path(args.runtime_before, ARTIFACT_ROOT)
    if out.exists() or backup.exists():
        raise FileExistsError('closure and backup destinations must both be fresh')
    if len(captures) < 2 or len(captures) != len(set(captures)):
        raise ValueError('distinct diagnostic and prework captures are required')
    if before.parent not in captures or before.parent == captures[0]:
        raise ValueError('runtime census must be inside a later listed prework capture')
    all_artifacts = captures + [out]
    if any(a != b and (a.is_relative_to(b) or b.is_relative_to(a))
           for a in all_artifacts for b in all_artifacts):
        raise ValueError('captures and closure must not nest')

    completed = False
    try:
        snapshot(out, extra=[*HERE.glob('*.py'), *HERE.glob('*.md'), before])
        inputs = []
        for capture in captures:
            verify(capture)
            inputs.append({'path': str(capture),
                           'manifest_sha256': digest(capture / 'manifest.json')})
        # The census must itself be covered by its capture, not just reside nearby.
        census_seal = verify(before.parent)
        if str(before.relative_to(before.parent)) not in {
                entry['file'] for entry in census_seal['files']}:
            raise ValueError('runtime census is absent from the prework seal')
        head, tracked = check_tracked(captures[0])
        current, changed = runtime_census(before)
        write_bytes(out / 'runtime_current.sha256', ''.join(
            f'{sha}  {name}\n' for name, sha in current.items()).encode())
        runtime = {'file_count': len(current), 'changed_paths': changed,
                   'before_sha256': digest(before),
                   'current_sha256': digest(out / 'runtime_current.sha256'),
                   'file_set_and_hashes_match': not changed,
                   'scope': "rg --files djinn -g '*.py'",
                   'census_is_not_source_reconstruction': True}
        write_json(out / 'runtime_preservation.json', runtime)
        if changed:
            raise ValueError('runtime census drift: ' + repr(changed))
        tests = run_reducer_tests(out)
        # Recheck after tests so their success cannot hide concurrent/source drift.
        if check_tracked(captures[0]) != (head, tracked):
            raise ValueError('tracked patches changed during closure')
        if runtime_census(before) != (current, []):
            raise ValueError('runtime sources changed during closure')
        captured_sources = json.loads((out / 'source_manifest.json').read_text())['files']
        for entry in captured_sources:
            if digest(entry['original']) != entry['sha256']:
                raise ValueError('snapshot source changed during closure: ' + entry['original'])
        for capture, receipt in zip(captures, inputs):
            verify(capture)
            if digest(capture / 'manifest.json') != receipt['manifest_sha256']:
                raise ValueError('input capture changed during closure')
        write_json(out / 'closure.json', {
            'packet': 'R9-Q', 'head': head, 'checks_completed': True,
            'tracked_patch_changes': tracked, 'other_tracked_edits_preserved': True,
            'runtime_preservation': runtime, 'reducer_tests': tests,
            'runtime_correctness_qualified': False, 'application_or_gpu_qualified': False,
            'whole_repository_regression_claim': False, 'captures': inputs,
            'backup_destination': str(backup), 'backup_not_yet_verified': True,
            'independent_storage_replication': False,
        })
        completed = True
    except BaseException:
        if out.is_dir():
            write_json(out / 'error.json', {'traceback': traceback.format_exc(),
                                          'checks_completed': False})
        raise
    finally:
        if out.is_dir():
            seal(out)
            verify(out)

    if not completed:
        raise RuntimeError('closure did not complete')
    backup.mkdir(parents=True, exist_ok=False)
    copied = []
    try:
        for capture in captures + [out]:
            verify(capture)
            target = backup / capture.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(capture, target)
            verify(target)
            original_digest = digest(capture / 'manifest.json')
            if original_digest != digest(target / 'manifest.json'):
                raise ValueError('backup manifest mismatch: ' + str(capture))
            copied.append({'source': str(capture), 'copy': str(target),
                           'manifest_sha256': original_digest})
        write_json(backup / 'BACKUP_RECEIPT.json', {
            'verified': True, 'copy_only': True, 'independent_storage_replication': False,
            'captures': copied,
        })
    except BaseException:
        write_json(backup / 'BACKUP_ERROR.json', {'verified': False, 'copy_only': True,
                   'completed_copies': copied, 'traceback': traceback.format_exc()})
        raise
    print(json.dumps({'out': str(out), 'backup_receipt': str(backup / 'BACKUP_RECEIPT.json'),
                      'captures_verified_and_copied': len(copied),
                      'runtime_file_count': len(current), 'tracked_patch_changes': tracked,
                      'runtime_correctness_qualified': False, 'application_or_gpu_qualified': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
