"""CPU negative controls shared by reduction and read-only historical auditing."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from OSDI_Evaluation.managed_effect_comparison.audit import audit_packet
from OSDI_Evaluation.managed_effect_comparison.reduce import reduce_runs
from OSDI_Evaluation.managed_effect_comparison.validation import (EvidenceError, EXPECTED_CELLS, read_json,
                         validate_profile_flushes, verify_archive)

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / 'artifacts/managed_effect_comparison_20260926'


def reports():
    return [json.loads(path.read_text()) for path in sorted((PACKET / 'runs').glob('*/result.json'))]


@pytest.fixture
def current():
    rows = reports()
    for row in rows:
        row['config']['profile'] = False
    return rows


def test_verified_historical_adapter_and_checkout_divergence():
    result = audit_packet(PACKET, checkout=ROOT)
    assert result['archive_verified'] is True
    assert result['profile_adapter'] == 'original_20260926'
    assert result['summary']['measured_transactions'] == 480
    assert 'OSDI_Evaluation/managed_effect_comparison/reduce.py' in result['current_checkout_differences']
    expected = json.loads((PACKET / 'REDUCED.json').read_text())
    assert result['summary'] == expected


def test_missing_profile_requires_archive_proof():
    with pytest.raises(EvidenceError, match='profile field missing'):
        reduce_runs(reports())
    assert reduce_runs(reports(), source=verify_archive(PACKET))['measured_transactions'] == 480


@pytest.mark.parametrize('value', [float('inf'), float('-inf'), float('nan'), 0, -1, True, '1'])
def test_reject_bad_timings(current, value):
    current[0]['client']['raw'][0]['elapsed_ms'] = value
    with pytest.raises(EvidenceError, match='finite and positive'):
        reduce_runs(current)


@pytest.mark.parametrize('mutator', [
    lambda rs: rs.pop(),
    lambda rs: rs.__setitem__(1, copy.deepcopy(rs[0])),
    lambda rs: rs[0]['config'].__setitem__('profile', True),
    lambda rs: rs[0]['config'].__setitem__('profile', 0),
    lambda rs: rs[0]['config'].__setitem__('warmup', 2),
    lambda rs: rs[0].__setitem__('smoke', True),
    lambda rs: rs[0]['client']['exact'].__setitem__('ray', False),
    lambda rs: rs[0]['client']['exact'].__setitem__('ray', 1),
    lambda rs: rs[0]['client']['raw'].pop(),
    lambda rs: rs[0]['client']['raw'][1].__setitem__('order', list(reversed(rs[0]['client']['raw'][0]['order']))),
    lambda rs: rs[0]['client']['raw'].reverse(),
    lambda rs: next(r for r in rs[0]['client']['raw'] if r['arm'] == 'ray').__setitem__('staged_unique_storages', 2),
    lambda rs: next(r for r in rs[0]['client']['raw'] if r['arm'] == 'djinn').__setitem__('version', -1),
    lambda rs: rs[0]['client'].__setitem__('cuda_initialized', True),
    lambda rs: rs[0]['client']['djinn_final_inventory'].__setitem__('unique_tensor_bytes', 4),
])
def test_shared_negative_controls(current, mutator):
    mutator(current)
    with pytest.raises(EvidenceError):
        reduce_runs(current)


def make_archive(tmp_path, *, entries=None, manifest=None):
    entries = entries if entries is not None else [('source.py', b'x=1\n', None)]
    manifest = manifest if manifest is not None else {'source.py': hashlib.sha256(b'x=1\n').hexdigest()}
    (tmp_path / 'SOURCE_MANIFEST.json').write_text(json.dumps(manifest))
    with tarfile.open(tmp_path / 'source.tar.gz', 'w:gz') as archive:
        for name, data, kind in entries:
            member = tarfile.TarInfo(name)
            if kind is not None:
                member.type = kind
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.mark.parametrize('entries', [
    [('source.py', b'corrupt', None)],
    [('source.py', b'x=1\n', None)] * 2,
    [('other.py', b'x=1\n', None)],
    [('source.py', b'', tarfile.SYMTYPE)],
    [],
])
def test_archive_corruption(tmp_path, entries):
    make_archive(tmp_path, entries=entries)
    with pytest.raises(EvidenceError):
        verify_archive(tmp_path)


@pytest.mark.parametrize('name', ['../escape.py', '/absolute.py', './source.py', 'a/../source.py', 'a\\source.py'])
def test_archive_unsafe_names(tmp_path, name):
    make_archive(tmp_path, entries=[(name, b'x=1\n', None)],
                 manifest={name: hashlib.sha256(b'x=1\n').hexdigest()})
    with pytest.raises(EvidenceError):
        verify_archive(tmp_path)


def test_unknown_source_does_not_authorize_missing_profile(tmp_path):
    make_archive(tmp_path)
    with pytest.raises(EvidenceError, match='profile field missing'):
        reduce_runs(reports(), source=verify_archive(tmp_path))


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / 'duplicate.json'
    path.write_text('{"profile":true,"profile":false}')
    with pytest.raises(EvidenceError, match='duplicate JSON key'):
        read_json(path)


def test_gates_survive_python_optimization(tmp_path, current):
    current[0]['config']['profile'] = True
    path = tmp_path / 'runs.json'
    path.write_text(json.dumps(current))
    result = subprocess.run([sys.executable, '-O', '-c',
        'import json,sys; from OSDI_Evaluation.managed_effect_comparison.reduce import reduce_runs; '
        'reduce_runs(json.load(open(sys.argv[1])))', str(path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'EvidenceError' in result.stderr


def summary(pid):
    return dict(pid=pid, configured=True, configuration_changed=False, startup_drops=0, active_producers=0,
                complete=True, flush_timed_out=False, accepted_events=4,
                written_events=4, dropped_events=0, failed_events=0, pending_events=0, pending_bytes=0)


def test_each_diagnostic_emitter_must_flush():
    validate_profile_flushes([summary(1), summary(2)], [1, 2])
    with pytest.raises(EvidenceError, match='missing diagnostic emitter'):
        validate_profile_flushes([summary(1)], [1, 2])


@pytest.mark.parametrize('field,value', [('complete', False), ('flush_timed_out', True),
    ('written_events', 3), ('dropped_events', 1), ('failed_events', 1),
    ('pending_events', 1), ('pending_bytes', 8), ('accepted_events', True),
    ('configured', False), ('startup_drops', 1), ('active_producers', 1), ('written_events', 0)])
def test_diagnostic_losses_invalidate_dataset(field, value):
    row = summary(1)
    row[field] = value
    with pytest.raises(EvidenceError):
        validate_profile_flushes([row], [1])


def test_explicit_prospective_matrix_does_not_relax_default(current):
    from OSDI_Evaluation.managed_effect_comparison.validation import validate_runs
    for row in current:
        row['config']['seed'] += 30
    with pytest.raises(EvidenceError, match='unexpected campaign cell'):
        validate_runs(current)
    expected = frozenset((size, writes, seed + 30) for size, writes, seed in EXPECTED_CELLS)
    assert len(validate_runs(current, expected_cells=expected)) == 12


@pytest.mark.parametrize('identities', [[1, True], [1, 1], [False], [], '123'])
def test_profile_expected_identities_are_validated_before_set_coercion(identities):
    with pytest.raises(EvidenceError, match='emitter identities'):
        validate_profile_flushes([summary(1)], identities)


def test_profile_reconfiguration_cannot_claim_complete():
    changed = summary(1)
    changed['configuration_changed'] = True
    with pytest.raises(EvidenceError, match='incomplete diagnostic'):
        validate_profile_flushes([changed], [1])


def test_acquisition_gpu_free_gate_survives_python_optimization():
    # No Ray server, GPU probe or acquisition: fake imports reach the actual
    # acquisition's initial safety/evidence gate, then must stop there.
    code = '''
import sys,types
import djinn.frontend.core.remote_tensor_rpc
from OSDI_Evaluation.managed_effect_comparison.run import client
ray=types.ModuleType('ray');ray.__path__=[]
cloud=types.ModuleType('ray.cloudpickle');ray.cloudpickle=cloud
sys.modules['ray']=ray;sys.modules['ray.cloudpickle']=cloud
sys.modules['torch']=types.SimpleNamespace(set_num_threads=lambda n:None,
    cuda=types.SimpleNamespace(is_initialized=lambda:True,device_count=lambda:1))
client({})
'''
    result = subprocess.run([sys.executable, '-O', '-c', code], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert 'EvidenceError: client must remain GPU-free' in result.stderr


def test_profile_missing_configuration_identity_is_not_assumed_stable():
    incomplete = summary(1)
    del incomplete['configuration_changed']
    with pytest.raises(EvidenceError, match='malformed diagnostic'):
        validate_profile_flushes([incomplete], [1])
