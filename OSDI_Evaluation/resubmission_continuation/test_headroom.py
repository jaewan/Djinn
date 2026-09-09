"""R9-I configuration, physical-slot negative control and evidence discrimination."""
import copy
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
import pytest
import torch
from comparison_reduce import campaign_checks, protocol_digest
from host_telemetry import HostTelemetry, coverage_checks
from residency_audit import check_djinn_event, resident_layers, geometry
from regions import exercise
from djinn.backend.runtime.weight_streamer import WeightStreamer

HERE = Path(__file__).resolve().parent


def protocol():
    return json.loads((HERE / 'headroom_protocol.json').read_text())


def event(spec, g, cut=15):
    keep = resident_layers(spec)
    blocks = []
    for b in g['blocks']:
        layer = b['name'].startswith('model.decoder.layers.')
        blocks.append(b | {'resident': int(b['name'].rsplit('.', 1)[1]) in keep if layer else b['resident']})
    capacity = int(spec['expected_ring_gib'] * 1024**3)
    slots = spec['expected_slots']; size = max(b['bytes'] for b in blocks)
    resident = sum(b['bytes'] for b in blocks if b['resident'])
    copies = [{'block': b['index'], 'bytes': b['bytes']} for b in blocks
              if not b['resident'] and int(b['name'].rsplit('.', 1)[1]) > cut]
    return {'ring_blocks': blocks, 'ring_slots': slots, 'ring_capacity_bytes': capacity,
        'ring_layout': {'residency_policy': 'tail_layers', 'slot_capacity_bytes': size,
            'resident_weight_bytes': resident, 'resident_footprint_bytes': resident,
            'staging_bytes': slots * size, 'unused_bytes': capacity - resident - slots * size},
        'copies': copies, 'weight_bytes': sum(c['bytes'] for c in copies),
        'copy_completions': [True] * len(copies)}


@pytest.mark.parametrize('name', ['djinn_tail29', 'djinn_tail31', 'djinn_tail32_one'])
def test_real_sealed_geometry_capacity_and_mutations(name):
    spec = protocol()['configurations']['opt'][name]; g = geometry()
    for cut in (15, 27, 39):
        e = event(spec, g, cut)
        kw = dict(spec=spec, g=g, cut=cut, suffix=True, mode='qualify')
        assert all(check_djinn_event(e, **kw).values())
        for bad in ('slots', 'capacity', 'staging', 'slot_size', 'resident', 'completion'):
            v = copy.deepcopy(e)
            if bad == 'slots': v['ring_slots'] = 2 if spec['expected_slots'] == 1 else 1
            elif bad == 'capacity': v['ring_capacity_bytes'] -= 1
            elif bad == 'staging': v['ring_layout']['staging_bytes'] -= 16; v['ring_layout']['unused_bytes'] += 16
            elif bad == 'slot_size': v['ring_layout']['slot_capacity_bytes'] -= 16
            elif bad == 'resident': v['ring_layout']['resident_weight_bytes'] -= 1
            else: v['copy_completions'].append(False)
            assert not all(check_djinn_event(v, **kw).values()), bad
        # Independent allocation math: exact layout admits the declared count,
        # but one further layer cannot fit with the same slots/non-layer bytes.
        assert 0 <= e['ring_layout']['unused_bytes'] < e['ring_layout']['slot_capacity_bytes']


def test_headroom_budget_helper_would_clamp_without_ratio_change(monkeypatch):
    import importlib
    config = importlib.import_module('djinn.config')  # package also exports a config instance
    from djinn.server.resilient_model_handler import _device_and_text_budget_gb
    device = int(44.45 * 1024**3)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=device))
    for ratio, expected in ((.9, False), (.96, True)):
        cfg = SimpleNamespace(vmu=SimpleNamespace(text_ratio=ratio, os_reserve_gb=2,
            safety_margin_gb=1, text_capacity_cap_gb=39.5))
        monkeypatch.setattr(config, 'get_config', lambda: cfg)
        _, budget = _device_and_text_budget_gb(0)
        assert (budget == 39.5) is expected


def test_one_slot_real_overwrite_is_detected(monkeypatch):
    good, _ = exercise('opt', 1)
    assert all(all(r['checks'].values()) for r in good)
    original = WeightStreamer.prefetch_block
    poisoned = []
    def overwrite(self, model_id, index):
        result = original(self, model_id, index)
        reg = self.ring_buffer.registrations[model_id]
        if index in reg.block_to_slot:
            slot = reg.streaming_slots[reg.block_to_slot[index]]
            self.ring_buffer.buffer[slot.offset:slot.offset + slot.capacity_bytes].zero_()
            poisoned.append(index)
        return result
    monkeypatch.setattr(WeightStreamer, 'prefetch_block', overwrite)
    bad, _ = exercise('opt', 1)
    assert poisoned and any(not r['checks']['output'] for r in bad)


def test_complete_matrix_and_settings():
    p = protocol()
    pairs = [({'model': 'opt', 'block': b, 'configuration': name, 'arm': spec['arm'],
        'mode': 'pilot', 'path': name + str(b), 'inputs': {}, 'protocol_sha256': protocol_digest(p),
        'qualified': True}, {}) for b in range(3) for name, spec in p['configurations']['opt'].items()]
    assert len(pairs) == 12 and all(campaign_checks(pairs, p).values())
    for bad in (pairs[:-1], pairs + [pairs[0]], [x for x in pairs if x[0]['configuration'] != 'nn_tail33']):
        assert not all(campaign_checks(bad, p).values())
    for order in p['arm_orders']['opt']:
        assert len(order) == 4 and set(order) == set(p['configurations']['opt'])
    for spec in p['configurations']['opt'].values():
        if spec['arm'] != 'djinn': continue
        env = p['worker_environment_defaults'] | spec['worker_environment']
        assert math.isclose(sum(float(env['GENIE_VMU_' + k + '_RATIO']) for k in ('TEXT', 'DATA', 'STACK')), 1)
        assert int(env['DJINN_RING_STREAMING_SLOTS']) == spec['expected_slots']
        assert float(env['GENIE_VMU_RING_BUFFER_GB']) == spec['expected_ring_gib']
        assert env['DJINN_RING_SLOT_SIZING'] == 'exact' and env['DJINN_PREFETCH_LOOKAHEAD'] is None


def test_telemetry_clock_coverage_and_mutations():
    samples = [{'monotonic_ns': t, 'cpu_stat': {'value': 'cpu 1'}, 'loadavg': {'value': '0'},
                'processes': [{'pid': 1}], 'gpu': {'error': 'unsupported'}} for t in (1, 10)]
    rows = [{'episode_started_monotonic_ns': 2, 'episode_completed_monotonic_ns': 9}]
    assert all(coverage_checks(samples, rows).values())
    for bad in ([], samples[:1], list(reversed(samples)), [samples[0] | {'monotonic_ns': 3}, samples[1]],
                [s | {'cpu_stat': {}} for s in samples], [s | {'processes': []} for s in samples]):
        assert not all(coverage_checks(bad, rows).values())


def test_actual_cpu_observer_closes_and_no_gpu_query_needed(tmp_path, monkeypatch):
    import host_telemetry
    monkeypatch.setattr(host_telemetry.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='test', stderr=''))
    observer = HostTelemetry(tmp_path, {'interval_s': .1, 'gpu_interval_s': .2}).start()
    # Wait only for a first real sample; do not assume thread startup timing.
    deadline = time.monotonic() + 3
    capture = tmp_path / 'host_telemetry.jsonl'
    while (not capture.exists() or not capture.read_text()) and time.monotonic() < deadline:
        time.sleep(.01)
    start = time.monotonic_ns(); end = time.monotonic_ns()
    observer.close()
    samples = [json.loads(s) for s in capture.read_text().splitlines()]
    assert all(coverage_checks(samples, [{'episode_started_monotonic_ns': start,
                                        'episode_completed_monotonic_ns': end}]).values())
