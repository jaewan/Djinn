import copy
import json

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import (
    install_observer, physical_use_checks, tensor_digest, seal_acquisition, RECEIPT_FILES)


def fixture():
    expected = {name: dict(sha256=name, shape=[4], dtype='torch.float16', bytes=8)
                for name in ['a.weight', 'b.weight', 'c.weight', 'd.weight']}
    observation = dict(fingerprint='fixture', ring_capacity_bytes=32, buffer_start_offset=0,
        streaming_layout=dict(resident_footprint_bytes=16),
        ring_slots=[dict(slot_id=0, offset=16, capacity_bytes=8)],
        physical_blocks=[dict(name=n, resident=n in 'ad', param_names=[n + '.weight']) for n in 'abcd'])
    events = []
    for p in range(1, 5):
        for idx, n in enumerate('abcd'):
            offset = {'a': 0, 'd': 8}.get(n, 16)
            row = dict(expected[n + '.weight'], device='cuda:0',
                       observed_ring_offset=offset, expected_ring_offset=offset)
            events.append(dict(schema='capacity-physical-use/1', fingerprint='fixture',
                               pass_id=p, block_name=n, block_idx=idx, resident=n in 'ad',
                               control=False, slot_id=None if n in 'ad' else 0,
                               slot_offset=None if n in 'ad' else 16,
                               tensors={n + '.weight': row}))
    control = copy.deepcopy(events[:2])
    for event in control:
        event.update(pass_id=5, control=True)
    control[-1]['tensors']['b.weight']['sha256'] = '0' * 64
    events.extend(control)
    applied = dict(name='b.weight', pass_id=5, operation='clone source, increment element 0',
                   checkpoint_modified=False)
    return events, expected, observation, applied


def test_use_checks_accept_complete_observation_and_discriminating_control():
    events, expected, observation, applied = fixture()
    assert all(physical_use_checks(events, expected, observation, 2, applied=applied).values())


@pytest.mark.parametrize('mutation,check', [
    ('drop_pass', 'use_complete_passes'), ('duplicate', 'use_complete_passes'),
    ('wrong_bytes', 'use_checkpoint_bytes'), ('missing_tensor', 'use_checkpoint_bytes'),
    ('wrong_pointer', 'use_actual_binding'), ('host_tensor', 'use_actual_binding'),
    ('omit_control', 'use_wrong_source_refused'), ('false_control', 'use_wrong_source_refused'),
])
def test_physical_mutations_fail_named_checks(mutation, check):
    events, expected, observation, applied = fixture()
    row = events[1]['tensors']['b.weight']
    if mutation == 'drop_pass':
        events = [e for e in events if e['pass_id'] != 2]
    elif mutation == 'duplicate':
        events.append(copy.deepcopy(events[1]))
    elif mutation == 'wrong_bytes':
        row.update(sha256='wrong', matches_checkpoint=True)
    elif mutation == 'missing_tensor':
        events[1]['tensors'] = {}
    elif mutation == 'wrong_pointer':
        row.update(observed_ring_offset=24, expected_ring_offset=24, matches_binding=True)
    elif mutation == 'host_tensor':
        row['device'] = 'cpu'
    elif mutation == 'omit_control':
        events = events[:-1]
    elif mutation == 'false_control':
        events[-1]['tensors']['b.weight']['sha256'] = 'b.weight'
    assert physical_use_checks(events, expected, observation, 2, applied=applied)[check] is False


@pytest.mark.parametrize('mutation,check', [
    ('fingerprint', 'use_event_identity'), ('block_index', 'use_event_identity'),
    ('resident_flag', 'use_event_identity'), ('slot_offset', 'use_actual_binding'),
    ('resident_overlap', 'use_resident_disjoint'), ('resident_moves', 'use_resident_disjoint'),
    ('unrelated_negative_tensor', 'use_wrong_source_refused'),
    ('different_applied_target', 'use_wrong_source_refused'),
    ('missing_negative_hash', 'use_wrong_source_refused'),
    ('missing_control_prefix', 'use_wrong_source_refused'),
    ('missing_applied', 'use_wrong_source_refused'),
    ('reordered_passes', 'use_complete_passes'), ('control_interleaved', 'use_complete_passes'),
])
def test_redteam_mutations_are_refused(mutation, check):
    events, expected, observation, applied = fixture()
    if mutation == 'fingerprint':
        events[-1]['fingerprint'] = 'another-model'
    elif mutation == 'block_index':
        events[1]['block_idx'] = 99
    elif mutation == 'resident_flag':
        events[1]['resident'] = True
    elif mutation == 'slot_offset':
        events[1]['slot_offset'] = 24
    elif mutation in ('resident_overlap', 'resident_moves'):
        for event in events:
            if event['block_name'] == 'd' and (mutation == 'resident_overlap' or event['pass_id'] == 2):
                event['tensors']['d.weight'].update(observed_ring_offset=0, expected_ring_offset=0)
    elif mutation == 'unrelated_negative_tensor':
        events[-1]['tensors'] = {'a.weight': dict(expected['a.weight'], sha256='0' * 64)}
    elif mutation == 'different_applied_target':
        applied['name'] = 'c.weight'
    elif mutation == 'missing_negative_hash':
        del events[-1]['tensors']['b.weight']['sha256']
    elif mutation == 'missing_control_prefix':
        del events[-2]
    elif mutation == 'missing_applied':
        applied = None
    elif mutation == 'reordered_passes':
        events[0], events[4] = events[4], events[0]
    elif mutation == 'control_interleaved':
        events.insert(0, events.pop())
    assert physical_use_checks(events, expected, observation, 2, applied=applied)[check] is False


def test_stable_execution_order_can_differ_from_registration_order():
    events, expected, observation, applied = fixture()
    good = [e for e in events if not e['control']]
    events = [e for p in range(1, 5) for n in 'dabc'
              for e in good if e['pass_id'] == p and e['block_name'] == n]
    control = copy.deepcopy(events[:3])
    for event in control:
        event.update(pass_id=5, control=True)
    control[-1]['tensors']['b.weight']['sha256'] = '0' * 64
    events.extend(control)
    assert all(physical_use_checks(events, expected, observation, 2, applied=applied).values())


def test_real_binding_observer_detects_wrong_source_before_compute(tmp_path, monkeypatch):
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    from djinn.backend.runtime.weight_hooks import RingBufferHookManager
    from djinn.backend.runtime.weight_streamer import WeightStreamer
    from djinn.server.ring_buffer_model_cache import _register_and_attach_ring_model
    from djinn.server.model_cache_v23 import digest_state_dict, DIGEST_MODE_FULL
    # Restore the process-local diagnostic patch even if the control fails.
    for method in ('_begin_model_pass', '_create_block_pre_hook'):
        monkeypatch.setattr(RingBufferHookManager, method, getattr(RingBufferHookManager, method))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(4)])
        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x
    torch.manual_seed(7)
    model = Model().eval()
    native = copy.deepcopy(model)
    state = model.state_dict()
    expected = {n: dict(sha256=tensor_digest(t), shape=list(t.shape), dtype=str(t.dtype),
                        bytes=t.numel() * t.element_size()) for n, t in state.items()}
    expected_path = tmp_path/'expected.json'
    expected_path.write_text(json.dumps(expected))
    log, control = tmp_path/'events.jsonl', tmp_path/'control'
    install_observer(expected_path, log, str(control))
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing='bounded')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    _register_and_attach_ring_model(ring=ring, streamer=streamer, model=model, fingerprint='physical',
        state_dict=state, content_digest=digest_state_dict(state, DIGEST_MODE_FULL))
    x = torch.ones(1, 16)
    with torch.no_grad():
        for _ in range(2):
            assert torch.equal(model(x), native(x))
        control.touch()
        with pytest.raises(RuntimeError, match='E0_PHYSICAL_SOURCE_MISMATCH'):
            model(x)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert len([e for e in events if not e['control']]) == 8
    assert all(e['matched'] for e in events if not e['control'])
    assert events[-1]['matched'] is False and events[-1]['control'] is True
    # The native source and checkpoint equivalents were not changed.
    assert all(tensor_digest(t) == expected[n]['sha256'] for n, t in native.state_dict().items())


def test_receipt_is_complete_and_cannot_overwrite(tmp_path):
    for name in RECEIPT_FILES:
        (tmp_path/name).write_text(name)
    seal_acquisition(tmp_path)
    assert set(json.loads((tmp_path/'acquisition_receipt.json').read_text())['files']) == set(RECEIPT_FILES)
    with pytest.raises(FileExistsError):
        seal_acquisition(tmp_path)


def test_independently_permitted_exact_resident_aliases_can_qualify():
    events, expected, observation, applied = fixture()
    expected['d.weight'] = dict(expected['a.weight'])
    for event in events:
        if event['block_name'] == 'd':
            event['tensors']['d.weight'].update(expected['d.weight'], observed_ring_offset=0, expected_ring_offset=0)
    groups = [['a.weight', 'd.weight']]
    checks = physical_use_checks(events, expected, observation, 2, applied=applied,
                                 permitted_alias_groups=groups)
    assert all(checks.values())
    assert checks['use_resident_aliases_authorized'] is True
    # Equal hashes alone do not authorize aliasing; historical /4 is disjoint.
    assert physical_use_checks(events, expected, observation, 2, applied=applied)['use_resident_disjoint'] is False
    for event in events:
        if event['block_name'] == 'd':
            event['tensors']['d.weight'].update(observed_ring_offset=4, expected_ring_offset=4)
    assert physical_use_checks(events, expected, observation, 2, applied=applied,
        permitted_alias_groups=groups)['use_resident_aliases_authorized'] is False
