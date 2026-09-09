"""Small CPU-only provenance controls; generated captures are explicitly synthetic."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from OSDI_Evaluation.resubmission_fleet.small_matched import compare
from OSDI_Evaluation.resubmission_fleet.small_matched.test_reduce import block
from fleet_common import digest, identity, seal, write_json


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def reseal(path):
    # Temporary synthetic fixture only; no actual capture is ever rewritten.
    (path / 'manifest.json').unlink()
    seal(path)


def fixture(tmp_path, *, revision_path=None, inventory_change=False, changed_runner_body=False,
            revision_index=0, observer_revision=False):
    root = tmp_path / 'selected'
    root.mkdir()
    live = tmp_path / 'synthetic_source.py'
    live.write_text('SYNTHETIC_CPU_FIXTURE = True\n')
    original_files = {str(live): live.read_bytes()}
    current_files = dict(original_files)
    if revision_path is not None:
        name = str(revision_path)
        original_files[name] = b'SYNTHETIC_READER_VERSION = 1\n'
        current_files[name] = b'SYNTHETIC_READER_VERSION = 2\n'
        if name == str(compare.launch.HERE / 'run.py'):
            current_files[name] = Path(name).read_bytes()
            original_files[name] = current_files[name] + b'\n# synthetic original reader comment\n'
            if changed_runner_body:
                original_files[name] += b'\ndef device_record():\n    return "different acquisition"\n'
    if inventory_change:
        changed_files = original_files if inventory_change == 'remove' else current_files
        changed_files[str(tmp_path / 'new_inventory.py')] = b'NEW_SOURCE = True\n'
    if observer_revision:
        for name in ('incumbent.py', 'test_incumbent.py'):
            path = str(compare.launch.HERE / name)
            original_files[path] = b'SYNTHETIC_OBSERVER = 1\n'
            current_files[path] = b'SYNTHETIC_OBSERVER = 2\n'
        for name in ('serial_utils.py', 'import_utils.py'):
            current_files[str(tmp_path / 'synthetic_installed' / name)] = b'SYNTHETIC_DEPENDENCY = 1\n'
    def file_freeze(files):
        return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    frozen = file_freeze(current_files)
    cells, attempts = block()
    audits, sources = [], []

    def source_copy(path, files):
        rows = []
        for name, content in files.items():
            target = path / 'executed_source' / Path(name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            rows.append(dict(original=name, file=str(target.relative_to(path)),
                sha256=digest(target), bytes=target.stat().st_size))
        write(path / 'source_manifest.json', dict(files=rows))

    for index, (cell, attempt) in enumerate(zip(cells, attempts)):
        source, audit = root / f'cell{index}', root / f'audit{index}'
        source.mkdir()
        audit.mkdir()
        acquisition = source / 'acquisition'
        acquisition.mkdir()
        write(acquisition / 'synthetic.json', {'not_a_gpu_capture': True})
        seal(acquisition)
        command = ['synthetic-no-execution', cell['arm']]
        acquisition_files = original_files if index == revision_index else current_files
        acquisition_frozen = file_freeze(acquisition_files)
        attempt.update(run_id=source.name, source_lock_sha256=identity(acquisition_frozen),
                       command=command, timings_reused_from=None)
        cell.update(run_id=source.name, source_lock_sha256=identity(frozen))
        write(source / 'attempt.json', attempt)
        write(source / 'result.json', dict(stage=cell['arm'], arm=cell['arm'], frozen_sources=acquisition_frozen, command=command))
        write(source / 'source_check.json', dict(unchanged=True, changed=[]))
        source_copy(source, acquisition_files)
        seal(source)
        cell.pop('audit_manifest_sha256')
        required = {'monitor', 'output', 'processes', 'endpoints'} | (
            {'lifecycle', 'execution', 'shutdown', 'owner_files'} if index == 0 else {'resources'})
        cell.update(schema='r9x-cell-audit/1', source_capture=str(source),
            source_manifest_sha256=digest(source / 'manifest.json'),
            capture_manifest_sha256=digest(source / 'manifest.json'), frozen_sources=frozen, attempt=attempt,
            acquisition_frozen_sources=acquisition_frozen,
            # A synthetic producer's assertion is deliberately not evaluated
            # here: protected changes must fail in the independent comparator.
            source_compatibility=dict(valid=True,
                changed_verification_paths=sorted(name for name in acquisition_frozen
                    if acquisition_frozen[name] != frozen.get(name)),
                original_source_lock_sha256=identity(acquisition_frozen),
                current_source_lock_sha256=identity(frozen),
                inner_arms_runtime_protocol_monitor_dependencies_unchanged=True,
                scope='R9-X audit-only revision; not identity of the whole executed checkout'),
            parts={name: {'valid': True, 'synthetic_only': True} for name in required},
            source_manifests={str(source): digest(source / 'manifest.json'),
                              str(acquisition): digest(acquisition / 'manifest.json')})
        write(audit / 'reduction.json', cell)
        source_copy(audit, current_files)
        seal(audit)
        audits.append(audit)
        sources.append(source)
    return root, frozen, audits, sources


def reduce(values):
    root, frozen, audits, _ = values
    return compare.reduce_audit_captures(audits, selected_root=root, expected_frozen=frozen)


def test_three_sealed_current_audits_are_reopened_not_ratio_copied(tmp_path):
    values = fixture(tmp_path)
    before = [(path / 'reduction.json').read_bytes() for path in values[2]]
    result = reduce(values)
    assert result['qualified'], result['errors']
    assert result['ratios']['incumbent_lmcache']['cohort_s'] == 1
    assert result['scientific_verdict'] == 'NARROW'
    assert len(result['audit_receipts']) == 3
    assert [(path / 'reduction.json').read_bytes() for path in values[2]] == before
    assert all('audit_manifest_sha256' not in json.loads(blob) for blob in before)


def test_corrected_reader_keeps_original_acquisition_bytes_and_attempt_lock(tmp_path):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'reduce.py')
    result = reduce(values)
    assert result['qualified'], result['errors']
    first = result['cells'][0]
    assert first['acquisition_frozen_sources'] != first['frozen_sources']
    assert first['attempt']['source_lock_sha256'] == identity(first['acquisition_frozen_sources'])
    assert first['source_lock_sha256'] == identity(values[1])
    assert result['audit_receipts'][0]['source_compatibility']['changed_verification_paths'] == [
        str(compare.launch.HERE / 'reduce.py')]
    assert all(not item['source_compatibility']['changed_verification_paths']
        for item in result['audit_receipts'][1:])
    assert (values[3][0] / 'executed_source/reduce.py').read_bytes() == b'SYNTHETIC_READER_VERSION = 1\n'
    assert (values[2][0] / 'executed_source/reduce.py').read_bytes() == b'SYNTHETIC_READER_VERSION = 2\n'


def test_runner_reader_change_requires_unchanged_acquisition_bodies(tmp_path):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'run.py')
    result = reduce(values)
    assert result['qualified'], result['errors']


def test_changed_runner_acquisition_body_is_not_a_reader_revision(tmp_path):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'run.py', changed_runner_body=True)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
    assert any('acquisition/environment/source-selection body changed' in error for error in result['errors'])


@pytest.mark.parametrize('relative', [
    'djinn/server/hybrid_executor.py',
    'OSDI_Evaluation/resubmission_fleet/small_matched/public_arm.py',
    'OSDI_Evaluation/resubmission_fleet/small_matched/PROTOCOL_R9X.md',
    'OSDI_Evaluation/resubmission_fleet/resource_lifecycle/monitor.py',
    'SYNTHETIC_INSTALLED_DEPENDENCY.py'])
def test_protected_source_change_cannot_be_laundered_as_reader_revision(tmp_path, relative):
    values = fixture(tmp_path, revision_path=compare.launch.REPO / relative)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
    assert any('non-auditor/execution source' in error for error in result['errors'])


@pytest.mark.parametrize('delta', ['add', 'remove'])
def test_source_inventory_must_be_identical_across_reader_revision(tmp_path, delta):
    result = reduce(fixture(tmp_path, inventory_change=delta))
    assert not result['qualified'] and result['ratios'] is None
    assert any('inventory' in error for error in result['errors'])


def select_synthetic_observer_revision(values, monkeypatch, index=0):
    """Substitute exact tiny hash pairs, never broaden the production rule."""
    before = json.loads((values[3][index] / 'result.json').read_text())['frozen_sources']
    current = values[1]
    pairs = {name: (before[name], current[name]) for name in before
        if before[name] != current[name] and name not in compare.launch.VERIFICATION_REVISION_FILES}
    additions = {name: current[name] for name in set(current) - set(before)}
    assert len(pairs) == len(additions) == 2
    monkeypatch.setattr(compare.launch, 'BASELINE_OBSERVER_REVISION', pairs)
    monkeypatch.setattr(compare.launch, 'BASELINE_OBSERVER_ADDITIONS', additions)
    return pairs, additions


def test_exact_nonexecuted_observer_revision_only_preserves_djinn_acquisition(tmp_path, monkeypatch):
    values = fixture(tmp_path, observer_revision=True)
    pairs, additions = select_synthetic_observer_revision(values, monkeypatch)
    audit = values[2][0]
    report = json.loads((audit / 'reduction.json').read_text())
    report['source_compatibility'] = compare.launch.source_compatibility(
        report['acquisition_frozen_sources'], values[1], acquisition_arm='djinn_park')
    write(audit / 'reduction.json', report)
    reseal(audit)
    result = reduce(values)
    assert result['qualified'], result['errors']
    receipt = result['cells'][0]['source_compatibility']
    assert receipt['inner_arms_runtime_protocol_monitor_dependencies_unchanged'] is False
    assert receipt['nonexecuted_baseline_revision']['original_acquisition_arm'] == 'djinn_park'
    assert receipt['nonexecuted_baseline_revision']['exact_changed_paths'] == sorted(pairs)
    assert receipt['nonexecuted_baseline_revision']['exact_added_paths'] == sorted(additions)


@pytest.mark.parametrize('revision_index', [1, 2])
def test_even_exact_observer_revision_cannot_requalify_an_old_baseline(tmp_path, monkeypatch, revision_index):
    values = fixture(tmp_path, observer_revision=True, revision_index=revision_index)
    select_synthetic_observer_revision(values, monkeypatch, index=revision_index)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None, result
    assert any('non-auditor/execution source or inventory changed' in error for error in result['errors'])


@pytest.mark.parametrize('change', ['old_hash', 'new_hash', 'added_hash'])
def test_matching_observer_filenames_cannot_excuse_arbitrary_bytes_for_djinn(tmp_path, monkeypatch, change):
    values = fixture(tmp_path, observer_revision=True)
    pairs, additions = select_synthetic_observer_revision(values, monkeypatch)
    if change == 'added_hash':
        additions[next(iter(additions))] = '0' * 64
    else:
        name = next(iter(pairs))
        old, new = pairs[name]
        pairs[name] = ('0' * 64, new) if change == 'old_hash' else (old, '0' * 64)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None, result
    assert any('exact reviewed bytes' in error for error in result['errors'])


def test_compatibility_receives_each_validated_acquisition_arm(tmp_path, monkeypatch):
    values = fixture(tmp_path)
    original = compare.launch.source_compatibility
    calls = []
    def observe(before, current, *, acquisition_arm=None):
        calls.append(acquisition_arm)
        return original(before, current, acquisition_arm=acquisition_arm)
    monkeypatch.setattr(compare.launch, 'source_compatibility', observe)
    result = reduce(values)
    assert result['qualified'], result['errors']
    assert calls == list(compare.ARMS)


@pytest.mark.parametrize('revision_index', [0, 1, 2])
@pytest.mark.parametrize('name', ['incumbent.py', 'test_incumbent.py'])
def test_arbitrary_baseline_source_changes_are_not_a_compatibility_exception(tmp_path, revision_index, name):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / name, revision_index=revision_index)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None, result


def test_source_cannot_claim_djinn_to_reuse_an_old_baseline(tmp_path, monkeypatch):
    values = fixture(tmp_path)
    audit, source = values[2][1], values[3][1]
    selected = json.loads((source / 'result.json').read_text())
    selected.update(stage='djinn_park', arm='djinn_park')
    write(source / 'result.json', selected)
    reseal(source)
    report = json.loads((audit / 'reduction.json').read_text())
    sha = digest(source / 'manifest.json')
    report.update(source_manifest_sha256=sha, capture_manifest_sha256=sha)
    report['source_manifests'][str(source)] = sha
    write(audit / 'reduction.json', report)
    reseal(audit)
    original = compare.launch.source_compatibility
    calls = []
    def observe(before, current, *, acquisition_arm=None):
        calls.append(acquisition_arm)
        return original(before, current, acquisition_arm=acquisition_arm)
    monkeypatch.setattr(compare.launch, 'source_compatibility', observe)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
    assert calls == ['djinn_park']  # The altered second acquisition never reaches the exception.
    assert any('source acquisition changed arm' in error for error in result['errors'])


@pytest.mark.parametrize('field', ['acquisition_frozen_sources', 'source_compatibility'])
def test_corrected_audit_must_explicitly_bind_both_source_identities(tmp_path, field):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'reduce.py')
    audit = values[2][0]
    report = json.loads((audit / 'reduction.json').read_text())
    report.pop(field)
    write(audit / 'reduction.json', report)
    reseal(audit)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
    assert any('original acquisition and current reader compatibility' in error for error in result['errors'])


def test_changed_receipt_is_recomputed_not_trusted(tmp_path):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'reduce.py')
    audit = values[2][0]
    report = json.loads((audit / 'reduction.json').read_text())
    report['source_compatibility']['changed_verification_paths'] = []
    write(audit / 'reduction.json', report)
    reseal(audit)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None


@pytest.mark.parametrize('mutation', ['attempt_relabel', 'executed_reader_replaced', 'audit_reader_is_old'])
def test_reader_revision_does_not_weaken_actual_source_or_attempt_custody(tmp_path, mutation):
    values = fixture(tmp_path, revision_path=compare.launch.HERE / 'reduce.py')
    audit, source = values[2][0], values[3][0]
    report = json.loads((audit / 'reduction.json').read_text())
    if mutation == 'attempt_relabel':
        attempt = json.loads((source / 'attempt.json').read_text())
        attempt['source_lock_sha256'] = identity(values[1])
        write(source / 'attempt.json', attempt)
        report['attempt'] = attempt
    elif mutation == 'executed_reader_replaced':
        (source / 'executed_source/reduce.py').write_bytes((audit / 'executed_source/reduce.py').read_bytes())
    else:
        (audit / 'executed_source/reduce.py').write_bytes((source / 'executed_source/reduce.py').read_bytes())
    if mutation != 'audit_reader_is_old':
        reseal(source)
        sha = digest(source / 'manifest.json')
        report.update(source_manifest_sha256=sha, capture_manifest_sha256=sha)
        report['source_manifests'][str(source)] = sha
    write(audit / 'reduction.json', report)
    reseal(audit)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
    expected = 'raw attempt/capture/source binding differs' if mutation == 'attempt_relabel' else 'source freeze not bound'
    assert any(expected in error for error in result['errors'])


@pytest.mark.parametrize('change', ['missing', 'order', 'duplicate', 'unsealed_audit', 'failed_audit',
                                  'stale_freeze', 'captured_source', 'wrong_source', 'source_attempt',
                                  'missing_component', 'fake_self_seal', 'symlink', 'outside_root'])
def test_invalid_provenance_or_partial_block_never_yields_ratios(tmp_path, change):
    values = fixture(tmp_path)
    root, frozen, audits, sources = values
    target = audits[1]
    report = json.loads((target / 'reduction.json').read_text())
    if change == 'missing':
        audits.pop()
    elif change == 'order':
        audits.reverse()
    elif change == 'duplicate':
        audits[1] = audits[0]
    elif change == 'unsealed_audit':
        write(target / 'reduction.json', dict(report, qualified=False))
    elif change == 'captured_source':
        (target / 'executed_source/synthetic_source.py').write_text('wrong current source\n')
        reseal(target)
    elif change == 'source_attempt':
        path = sources[1] / 'attempt.json'
        attempt = json.loads(path.read_text())
        attempt['run_id'] = 'some-other-acquisition'
        write(path, attempt)
        reseal(sources[1])
    elif change == 'symlink':
        link = root / 'audit-link'
        link.symlink_to(target, target_is_directory=True)
        audits[1] = link
    elif change == 'outside_root':
        audits[1] = tmp_path
    else:
        if change == 'failed_audit':
            report['qualified'] = False
        elif change == 'stale_freeze':
            report['frozen_sources'] = {'unqualified-new-source': 'f' * 64}
        elif change == 'wrong_source':
            report['source_capture'] = str(sources[0])
        elif change == 'missing_component':
            report['parts'].pop('resources')
        elif change == 'fake_self_seal':
            report['audit_manifest_sha256'] = 'f' * 64
        write(target / 'reduction.json', report)
        reseal(target)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None, result


def test_post_read_drift_is_detected(tmp_path, monkeypatch):
    values = fixture(tmp_path)
    original = compare.complete_block
    def mutate(cells, attempts):
        result = original(cells, attempts)
        (values[2][0] / 'executed_source/synthetic_source.py').write_text('changed during reduction\n')
        return result
    monkeypatch.setattr(compare, 'complete_block', mutate)
    result = reduce(values)
    assert not result['qualified'] and result['ratios'] is None
