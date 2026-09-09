"""CPU-only controls for immutable evidence, bounded ownership and durability."""
import gc
import hashlib
import json
from pathlib import Path
import time
import weakref

import pytest

from OSDI_Evaluation.resubmission_fleet.evidence_buffering import sink as module


def flush(sink):
    return sink.flush(service_complete_ns=time.monotonic_ns())


def test_json_is_immutable_ordered_and_no_file_io_occurs_before_flush(tmp_path, monkeypatch):
    sink = module.Sink(tmp_path)
    called = []
    real = module.os.fsync
    monkeypatch.setattr(module.os, 'fsync', lambda fd: (called.append(time.monotonic_ns()), real(fd))[1])
    value = {'tokens': [1, 2], 'state': {'parked': True}}
    first = sink.record('events.jsonl', value)
    value['tokens'].append(3)
    value['state']['parked'] = False
    sink.record('events.jsonl', value)
    sink.binary('payload.bin', b'actual owned bytes')
    assert not list(tmp_path.iterdir()) and called == []
    first['sha256'] = 'forged returned receipt cannot mutate internal state'
    endpoint = time.monotonic_ns()
    receipt = sink.flush(service_complete_ns=endpoint)
    assert receipt['success'] is True and receipt['record_count'] == 3
    rows = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert rows == [{'tokens': [1, 2], 'state': {'parked': True}}, value]
    assert (tmp_path / 'payload.bin').read_bytes() == b'actual owned bytes'
    assert called and all(stamp >= endpoint for stamp in called)
    assert receipt['directory_entries_fsynced'] is True
    for record in receipt['records']:
        data = (tmp_path / record['path']).read_bytes()[record['offset']:record['offset'] + record['bytes']]
        assert hashlib.sha256(data).hexdigest() == record['sha256']
        assert record['observed_ns'] <= record['captured_ns'] <= endpoint <= receipt['flush_started_ns']
    for file in receipt['files']:
        assert hashlib.sha256((tmp_path / file['path']).read_bytes()).hexdigest() == file['sha256']
        assert endpoint <= file['write_started_ns'] <= file['fsync_completed_ns'] <= receipt['flush_ended_ns']
    assert sink._payloads == [] and not sink.accepting


@pytest.mark.parametrize('limit', [True, 0, -1, 1.5, module.MAX_BYTES + 1])
def test_byte_cap_is_explicit_bounded_and_not_a_boolean(tmp_path, limit):
    with pytest.raises(module.SpoolError):
        module.Sink(tmp_path, limit_bytes=limit)


def test_cap_failure_never_drops_or_implicitly_flushes(tmp_path):
    sink = module.Sink(tmp_path, limit_bytes=5)
    sink.binary('first.bin', b'1234')
    with pytest.raises(module.SpoolError, match='cap exceeded'):
        sink.binary('second.bin', b'67')
    assert sink.describe()['buffered_bytes'] == 4
    assert sink.describe()['record_count'] == 1
    assert not list(tmp_path.iterdir())
    with pytest.raises(module.SpoolError, match='terminal'):
        flush(sink)


def test_record_count_is_bounded_even_for_empty_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'MAX_RECORDS', 2)
    sink = module.Sink(tmp_path)
    sink.binary('a', b'')
    sink.binary('b', b'')
    with pytest.raises(module.SpoolError, match='cap exceeded'):
        sink.binary('c', b'')


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'a/../b', 'a//b', './name', 'a\\b', ''])
def test_unsafe_paths_are_refused_without_creating_files(tmp_path, name):
    with pytest.raises(module.SpoolError):
        module.Sink(tmp_path).binary(name, b'not written')
    assert not list(tmp_path.iterdir())


def test_existing_artifact_is_preserved(tmp_path):
    old = tmp_path / 'old'
    old.write_bytes(b'user evidence')
    with pytest.raises(module.SpoolError, match='already exists'):
        module.Sink(tmp_path).binary('old', b'new')
    assert old.read_bytes() == b'user evidence'


def test_symlink_escape_is_refused(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'outside').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(module.SpoolError):
        module.Sink(root).binary('outside/escape', b'no')
    assert not (tmp_path / 'escape').exists()


@pytest.mark.parametrize('kind', ['binary_again', 'json_again', 'change_kind'])
def test_unique_payload_names_cannot_be_reused_or_reinterpreted(tmp_path, kind):
    sink = module.Sink(tmp_path)
    if kind == 'binary_again':
        sink.binary('x', b'a')
        call = lambda: sink.binary('x', b'b')
    else:
        sink.record('x', {'first': True}, jsonl=kind == 'change_kind')
        call = lambda: sink.record('x', {'second': True}, jsonl=False)
    with pytest.raises(module.SpoolError, match='unique'):
        call()


@pytest.mark.parametrize('value', [{'value': float('nan')}, {'value': float('inf')}, {3: 'key'}, {'object': object()}])
def test_only_finite_primitive_json_enters_spool(tmp_path, value):
    with pytest.raises(module.SpoolError, match='JSON observation'):
        module.Sink(tmp_path).record('x.json', value, jsonl=False)


def test_mutable_bytearray_is_not_accepted_as_owned_bytes(tmp_path):
    with pytest.raises(module.SpoolError, match='immutable bytes'):
        module.Sink(tmp_path).binary('x', bytearray(b'a'))


def test_future_service_or_observation_timestamps_cannot_be_fitted(tmp_path):
    sink = module.Sink(tmp_path)
    with pytest.raises(module.SpoolError, match='future'):
        sink.record('x', {}, observed_ns=time.monotonic_ns() + 10**12)
    sink = module.Sink(tmp_path)
    sink.record('x', {})
    with pytest.raises(module.SpoolError, match='precede flushing'):
        sink.flush(service_complete_ns=time.monotonic_ns() + 10**12)


def test_service_endpoint_must_follow_snapshot_not_just_observation(tmp_path):
    sink = module.Sink(tmp_path)
    early = time.monotonic_ns()
    sink.record('x', {'later': True}, observed_ns=early)
    with pytest.raises(module.SpoolError, match='every immutable capture'):
        sink.flush(service_complete_ns=early)


def test_failed_fsync_preserves_partial_files_and_forbids_retry(tmp_path, monkeypatch):
    sink = module.Sink(tmp_path)
    sink.binary('first.bin', b'retained after failed persistence')
    def broken(_):
        raise OSError('injected fsync failure')
    monkeypatch.setattr(module.os, 'fsync', broken)
    with pytest.raises(OSError, match='injected'):
        flush(sink)
    assert (tmp_path / 'first.bin').read_bytes() == b'retained after failed persistence'
    assert sink.state == 'failed'
    with pytest.raises(module.SpoolError, match='terminal'):
        flush(sink)


def test_successful_write_and_fsync_are_not_substitutes_for_persisted_byte_identity(tmp_path, monkeypatch):
    import stat
    sink = module.Sink(tmp_path)
    sink.binary('data.bin', b'original immutable bytes')
    original_fsync = module.os.fsync
    def corrupt(fd):
        if stat.S_ISREG(module.os.fstat(fd).st_mode):
            module.os.pwrite(fd, b'X', 0)
        original_fsync(fd)
    monkeypatch.setattr(module.os, 'fsync', corrupt)
    with pytest.raises(OSError, match='persisted evidence differs'):
        flush(sink)
    assert sink.state == 'failed'
    assert (tmp_path / 'data.bin').read_bytes().startswith(b'X')


def test_flush_is_exactly_once_and_late_records_refuse(tmp_path):
    sink = module.Sink(tmp_path)
    sink.binary('one', b'first')
    flush(sink)
    with pytest.raises(module.SpoolError, match='terminal'):
        sink.binary('late', b'late')
    assert (tmp_path / 'one').read_bytes() == b'first' and not (tmp_path / 'late').exists()


def test_cpu_tensor_snapshot_survives_mutation_without_retaining_tensor(tmp_path):
    import torch
    sink = module.Sink(tmp_path)
    value = torch.arange(6).reshape(1, 2, 3)
    observed = weakref.ref(value)
    tree = (value, {'generation': {'generated_ids': [1, 2]}}, 'success', None)
    sink.tensor_tree('decoded.pt', tree)
    value.add_(100)
    tree[1]['generation']['generated_ids'][0] = 999
    del tree, value
    gc.collect()
    assert observed() is None and not list(tmp_path.iterdir())
    flush(sink)
    captured = torch.load(tmp_path / 'decoded.pt', map_location='cpu', weights_only=True)
    assert captured[0].tolist() == [[[0, 1, 2], [3, 4, 5]]]
    assert captured[1]['generation']['generated_ids'] == [1, 2]


@pytest.mark.parametrize('key', ['past_key_values', 'past_key_value', 'pkv'])
def test_kv_bearing_payload_refuses_before_serialization(tmp_path, monkeypatch, key):
    import torch
    monkeypatch.setattr(torch, 'save', lambda *a, **kw: pytest.fail('KV reached serialization'))
    with pytest.raises(module.SpoolError, match='KV-bearing'):
        module.Sink(tmp_path).tensor_tree('kv.pt', {'metrics': {key: torch.ones(1)}})


def test_non_cpu_tensor_refuses_without_materializing_it(tmp_path, monkeypatch):
    import torch
    value = torch.empty(2, device='meta')  # CPU control: allocates no GPU memory.
    monkeypatch.setattr(torch, 'save', lambda *a, **kw: pytest.fail('non-CPU tensor reached serialization'))
    with pytest.raises(module.SpoolError, match='only ordinary CPU tensors'):
        module.Sink(tmp_path).tensor_tree('bad.pt', value)


def test_large_cpu_storage_is_rejected_before_serialization(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(torch, 'save', lambda *a, **kw: pytest.fail('oversized storage reached serialization'))
    backing = torch.ones(100)
    with pytest.raises(module.SpoolError, match='storage exceeds'):
        module.Sink(tmp_path, limit_bytes=8).tensor_tree('tiny_view.pt', backing[:1])
