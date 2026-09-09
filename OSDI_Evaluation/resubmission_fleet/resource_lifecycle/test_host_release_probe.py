"""CPU-only diagnostic-contract tests; no real Torch import or allocator call."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace
import weakref

import pytest

from OSDI_Evaluation.resubmission_fleet.resource_lifecycle import host_release_probe as probe


def allocation(index, spec, pointer=None):
    elements = spec['elements_per_allocation']
    pointer = (index + 1) * spec['rounded_bytes_per_allocation'] if pointer is None else pointer
    return dict(index=index, session=index // spec['allocations_per_session'],
        leaf=index % spec['allocations_per_session'], shape=spec['shape'], dtype=spec['dtype'],
        device='cpu', numel=elements, element_size=spec['element_size'],
        nbytes=spec['payload_bytes_per_allocation'], data_ptr=pointer, storage_data_ptr=pointer,
        storage_nbytes=spec['payload_bytes_per_allocation'], is_pinned=True, fill_value=index % 127,
        sample_offsets=[0, elements // 2, elements - 1], samples=[index % 127] * 3)


def fixture(mode='explicit_cache_release', name='flat80'):
    spec = probe.geometry(name)
    count, reserved = spec['allocation_count'], spec['expected_reserved_bytes']
    enabled = mode == 'explicit_cache_release'
    values = [(0, 0, 0, 0, 0, 0), (count, reserved, count, reserved, count, 0),
              (0, 0, count, reserved, count, 0),
              (0, 0, 0, 0, count, count) if enabled else (0, 0, count, reserved, count, 0)]
    snapshots = {phase: dict(monotonic_ns=(i + 1) * 100,
        host=dict(zip(probe.HOST_KEYS, row)), device={'allocated': probe.DEVICE_BYTES if i < 2 else 0})
        for i, (phase, row) in enumerate(zip(('baseline', 'allocated', 'after_del', 'after_release'), values))}
    return dict(mode=mode, geometry=spec, allocations=[allocation(i, spec) for i in range(count)],
        snapshots=snapshots, flush=dict(api=probe.RELEASE_API, requested=enabled, called=enabled,
            returned=enabled, start_ns=310 if enabled else None, end_ns=390 if enabled else None))


@pytest.mark.parametrize('mode', probe.MODES)
@pytest.mark.parametrize('name', probe.GEOMETRIES)
def test_exact_selected_body_states(mode, name):
    checks = probe.body_checks(fixture(mode, name))
    assert checks and all(checks.values()), checks


def test_equal_logical_payload_different_real_reservations():
    flat, leaf = [probe.geometry(name) for name in probe.GEOMETRIES]
    assert flat['total_payload_bytes'] == leaf['total_payload_bytes'] == 37_585_551_360
    assert flat['allocation_count'] == 80
    assert flat['payload_bytes_per_allocation'] == 469_819_392
    assert flat['rounded_bytes_per_allocation'] == 536_870_912
    assert flat['expected_reserved_bytes'] == 40 * 1024**3
    assert leaf['shape'] == [1, 4, 8193, 128]
    assert leaf['allocation_count'] == 80 * 56 == 4480
    assert leaf['payload_bytes_per_allocation'] == 8_389_632
    assert leaf['rounded_bytes_per_allocation'] == 16 * 1024**2
    assert leaf['expected_reserved_bytes'] == 70 * 1024**3
    with pytest.raises(ValueError):
        probe.geometry('small_or_reroll')


@pytest.mark.parametrize('mutation', ('count', 'bytes', 'shape', 'pin', 'sample', 'sample_type',
                                    'identity', 'index', 'session', 'rounded', 'geometry'))
def test_wrong_allocation_evidence_fails(mutation):
    report = fixture()
    row = report['allocations'][0]
    if mutation == 'count':
        report['allocations'].pop()
    elif mutation == 'bytes':
        row['nbytes'] -= 1
    elif mutation == 'shape':
        row['shape'] = [1, row['numel']]
    elif mutation == 'pin':
        row['is_pinned'] = False
    elif mutation == 'sample':
        row['samples'][1] = .5  # A lossy int(sample) would hide this corruption.
    elif mutation == 'sample_type':
        row['samples'][0] = False
    elif mutation == 'identity':
        row['data_ptr'] = report['allocations'][1]['data_ptr']
        row['storage_data_ptr'] = row['data_ptr']
    elif mutation == 'index':
        row['index'] = 1
    elif mutation == 'session':
        row['session'] = 1
    elif mutation == 'rounded':
        report['snapshots']['allocated']['host']['allocated_bytes.current'] = report['geometry']['total_payload_bytes']
    elif mutation == 'geometry':
        report['geometry']['expected_reserved_bytes'] = report['geometry']['total_payload_bytes']
    assert not all(probe.body_checks(report).values())


@pytest.mark.parametrize('mutation', ('live_reference', 'not_cached', 'no_free', 'still_reserved',
                                    'no_call', 'no_return', 'missing', 'boolean_count', 'bad_order'))
def test_wrong_host_release_evidence_fails(mutation):
    report = fixture()
    deleted, released = [report['snapshots'][p]['host'] for p in ('after_del', 'after_release')]
    if mutation == 'live_reference':
        deleted['allocation.current'] = 1
    elif mutation == 'not_cached':
        deleted['reserved_bytes.current'] = 0
    elif mutation == 'no_free':
        released['num_host_free'] = 0
    elif mutation == 'still_reserved':
        released['reserved_bytes.current'] = report['geometry']['expected_reserved_bytes']
    elif mutation == 'no_call':
        report['flush']['called'] = False
    elif mutation == 'no_return':
        report['flush']['returned'] = False
    elif mutation == 'missing':
        released.clear()
    elif mutation == 'boolean_count':
        released['allocation.current'] = False
    elif mutation == 'bad_order':
        report['flush']['end_ns'] = report['snapshots']['after_release']['monotonic_ns'] + 1
    assert not all(probe.body_checks(report).values())


def test_cached_baseline_cannot_silently_drain_or_claim_exit():
    report = fixture('baseline_cached_exit')
    assert all(probe.body_checks(report).values())
    report['snapshots']['after_release']['host'] = fixture()['snapshots']['after_release']['host']
    assert not probe.body_checks(report)['selected_final_host_state']
    report = fixture('baseline_cached_exit')
    report['flush']['called'] = True
    assert not probe.body_checks(report)['selected_release_path']


def test_private_api_build_gate_only_inspects_and_refuses_unknown():
    def forbidden():
        raise AssertionError('CPU build check must not call an allocator or initialize CUDA')
    torch = SimpleNamespace(__version__=probe.TORCH_VERSION,
        version=SimpleNamespace(git_version=probe.TORCH_GIT, cuda=probe.CUDA_BUILD),
        _C=SimpleNamespace(_host_emptyCache=forbidden),
        cuda=SimpleNamespace(memory=SimpleNamespace(host_memory_stats=forbidden)))
    probe.require_supported_torch(torch)
    wrong = copy.deepcopy(torch)
    wrong.version.git_version = 'unreviewed'
    with pytest.raises(RuntimeError):
        probe.require_supported_torch(wrong)
    wrong = copy.deepcopy(torch)
    del wrong._C._host_emptyCache
    with pytest.raises(RuntimeError):
        probe.require_supported_torch(wrong)


class MetadataTensor:
    """Weakly tracked allocation identity, with no backing bytes or Torch code."""
    def __init__(self, elements, device):
        self.elements, self.device, self.dtype = elements, device, 'torch.uint8'

    def numel(self):
        return self.elements

    def element_size(self):
        return 1

    def data_ptr(self):
        return id(self)

    def fill_(self, value):
        return self


@pytest.mark.parametrize('mode,fail_release', [('baseline_cached_exit', False),
    ('explicit_cache_release', False), ('explicit_cache_release', True)])
def test_acquisition_drops_all_python_references_and_journals_before_flush(tmp_path, monkeypatch, mode, fail_release):
    report = fixture(mode)
    report.update(snapshots={}, allocations=[], events=[])
    report['flush'].update(called=False, returned=False, start_ns=None, end_ns=None)
    (tmp_path / 'snapshots').mkdir()
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', str(time.monotonic_ns()))
    shared_events = []
    monkeypatch.setattr(probe, 'emit_child_event', lambda event, **values: shared_events.append(event))
    live_host, live_device = weakref.WeakSet(), weakref.WeakSet()
    state = dict(created=0, freed=0, calls=0)

    def empty(shape, **kwargs):
        tensor = MetadataTensor(shape[0], 'cpu')
        live_host.add(tensor)
        state['created'] += 1
        return tensor

    def ones(elements, **kwargs):
        tensor = MetadataTensor(elements, 'cuda:0')
        live_device.add(tensor)
        return tensor

    def host_stats():
        unit = report['geometry']['rounded_bytes_per_allocation']
        retained = state['created'] - state['freed']
        return dict(zip(probe.HOST_KEYS, (len(live_host), len(live_host) * unit,
            retained, retained * unit, state['created'], state['freed'])))

    def release():
        assert not live_host and not live_device  # Includes the last loop element.
        assert (tmp_path / 'snapshots/after_del.json').is_file()
        raw_events = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
        assert raw_events[-1]['event'] == 'host_cache_release_begin'
        state['calls'] += 1
        if fail_release:
            raise RuntimeError('injected private release failure')
        state['freed'] = state['created']

    cuda = SimpleNamespace(synchronize=lambda: None, memory=SimpleNamespace(host_memory_stats=host_stats),
        mem_get_info=lambda: (40 * 1024**3, 48 * 1024**3),
        memory_allocated=lambda: len(live_device) * probe.DEVICE_BYTES,
        memory_reserved=lambda: 2 * probe.DEVICE_BYTES,
        max_memory_allocated=lambda: probe.DEVICE_BYTES,
        max_memory_reserved=lambda: 2 * probe.DEVICE_BYTES)
    torch = SimpleNamespace(set_num_threads=lambda n: None, uint8='torch.uint8', cuda=cuda,
        empty=empty, ones=ones, _C=SimpleNamespace(_host_emptyCache=release))
    monkeypatch.setattr(probe, 'observe_allocation',
        lambda tensor, index, spec: allocation(index, spec, tensor.data_ptr()))
    journal = probe.Journal(tmp_path, report)
    try:
        if fail_release:
            with pytest.raises(RuntimeError, match='injected'):
                probe.acquire(torch, tmp_path, report, journal)
            assert report['flush']['called'] is True
            assert report['flush']['returned'] is False
            assert not (tmp_path / 'snapshots/after_release.json').exists()
            assert not all(probe.body_checks(report).values())
        else:
            probe.acquire(torch, tmp_path, report, journal)
            assert all(probe.body_checks(report).values())
            assert state['calls'] == int(mode == 'explicit_cache_release')
            assert not live_host and not live_device
            assert len((tmp_path / 'allocations.jsonl').read_text().splitlines()) == 80
        assert 'references_release_complete' in shared_events
    finally:
        journal.close()


def test_fresh_capture_write_never_overwrites(tmp_path):
    target = tmp_path / 'raw.json'
    probe.write_json(target, {'first': True})
    with pytest.raises(FileExistsError):
        probe.write_json(target, {'second': True})
    assert json.loads(target.read_text()) == {'first': True}
