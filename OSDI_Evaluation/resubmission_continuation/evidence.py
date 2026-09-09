"""Bounded immutable capture helpers. No runtime imports or GPU initialization."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME_SOURCES = [REPO / name for name in (
    'djinn/server/continuation_contract.py', 'djinn/server/continuation_executor.py',
    'djinn/server/head_continuation.py',
    'djinn/server/hybrid_executor.py', 'djinn/server/server.py',
    'djinn/server/persistent_state_store.py', 'djinn/server/gpu_reservation.py',
    'djinn/server/gpu_serialization.py', 'djinn/core/model_execution_serializer.py')]
RUNTIME_SOURCES += [REPO / ('djinn/backend/runtime/' + name + '.py')
                    for name in ('weight_hooks', 'weight_streamer', 'ring_buffer', 'weight_registry')]
RUNTIME_SOURCES += [REPO / name for name in (
    'djinn/config.py', 'djinn/backend/runtime/unified_vmu.py',
    'djinn/server/model_cache_v23.py', 'djinn/server/resilient_model_handler.py',
    'djinn/server/ring_buffer_model_cache.py')]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    # Every acquisition owns a fresh directory. Intermediate progress is kept
    # in events.jsonl; final JSON is created once, never used to erase failures.
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def snapshot(out, extra=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.json')) + list(HERE.glob('*.md'))
    paths += [REPO / 'DJINN_RESUBMISSION_MASTER_PLAN.md',
              REPO / 'OSDI_Evaluation/resubmission_pilot/native_quality.py',
              REPO / 'OSDI_Evaluation/resubmission_pilot/run_guarded.py',
              REPO / 'OSDI_Evaluation/resubmission_replay/whitebox_probe.py']
    paths += [Path(p) for p in extra]
    paths += [p for p in RUNTIME_SOURCES if p.exists()]
    entries = []
    for path in sorted(set(p.resolve() for p in paths)):
        relative = path.relative_to(REPO) if path.is_relative_to(REPO) else Path('external') / path.as_posix().lstrip('/')
        target = out / 'executed_source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if digest(path) != digest(target):
            raise RuntimeError(f'source changed during copy: {path}')
        entries.append({'original': str(path), 'file': str(target.relative_to(out)),
                        'sha256': digest(target), 'bytes': target.stat().st_size})
    (out / 'tracked.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO))
    (out / 'worktree_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=REPO))
    write_json(out / 'source_manifest.json', {'head': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(), 'invocation': sys.argv, 'files': entries})
    return out


def seal(out):
    out = Path(out)
    write_json(out / 'manifest.json', {'schema': 'r9-capture-manifest/1', 'files': [
        {'file': str(p.relative_to(out)), 'bytes': p.stat().st_size, 'sha256': digest(p)}
        for p in sorted(out.rglob('*')) if p.is_file() and p != out / 'manifest.json']})


def verify(out):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    names = [entry['file'] for entry in manifest['files']]
    actual = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and p != out / 'manifest.json'}
    if not names or len(names) != len(set(names)) or set(names) != actual:
        raise ValueError('manifest is empty, duplicate, or does not cover the complete capture')
    for entry in manifest['files']:
        p = out / entry['file']
        if not p.resolve().is_relative_to(out.resolve()) or not p.is_file():
            raise ValueError('missing/escaping artifact: ' + entry['file'])
        if p.stat().st_size != entry['bytes'] or digest(p) != entry['sha256']:
            raise ValueError('artifact drift: ' + entry['file'])
    return manifest
