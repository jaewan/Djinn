"""Ready inventory must match warmup placement before the idle barrier."""
from collections import deque
from types import SimpleNamespace

import pytest

from OSDI_Evaluation.shared_tensor import run


class Pipe:
    def __init__(self):
        self.sent = []

    def send(self, value):
        self.sent.append(value)

    def close(self):
        pass


class Process:
    exitcode = 0

    def start(self):
        pass

    def is_alive(self):
        return False


@pytest.mark.parametrize('atomic,private', [(False, False), (True, False), (True, True)])
def test_ready_barrier_checks_actual_atomic_warmup_inventory(monkeypatch, tmp_path, atomic, private):
    events = deque([
        dict(event='ready', client=0, cuda_initialized=False),
        dict(event='ready', client=1, cuda_initialized=False),
        dict(event='fatal', error='STOP_AFTER_READY_INVENTORY'),
    ])
    context = SimpleNamespace(
        Queue=lambda: SimpleNamespace(get=lambda **kwargs: events.popleft()),
        Pipe=lambda: (Pipe(), Pipe()), Process=lambda **kwargs: Process(),
    )
    monkeypatch.setattr(run.mp, 'get_context', lambda method: context)
    config = dict(clients=2, turns=1, size=4, idle_clients=2, private_weights=private,
                  atomic_phase=atomic, idle_atomic_phase=False, sequential_admission=False,
                  device='cpu', timeout=1, slo=1, profile=False)
    total_bytes = (4 if private else 3) * 64
    observed = (0, total_bytes) if atomic else (total_bytes, 0)
    snapshots = []

    def snapshot(address, resident, parked):
        snapshots.append((resident, parked))
        assert (resident, parked) == observed, 'ready barrier contradicted warmup placement'
        return [dict(observed_resident_bytes=resident, observed_parked_bytes=parked)]

    monkeypatch.setattr('OSDI_Evaluation.remote_tensor.qualify_residency.resource_snapshot', snapshot)
    report = run.run_cell('djinn', config, tmp_path, address='unused:1')
    assert snapshots == [observed]
    assert 'STOP_AFTER_READY_INVENTORY' in report['error']
    assert report['summary']['recorded'] == 0


@pytest.mark.parametrize('arm,atomic,idle_atomic,expected', [
    ('djinn', True, False, (0, 192)),
    ('djinn', False, True, (192, 0)),
    ('central', True, False, (192, 0)),
    ('central_tcp', True, False, (192, 0)),
    ('independent', True, False, (256, 0)),
])
def test_ready_placement_uses_arm_warmup_policy_not_later_idle_target(arm, atomic, idle_atomic, expected):
    config = dict(size=4, clients=2, idle_clients=2, private_weights=False,
                  atomic_phase=atomic, idle_atomic_phase=idle_atomic)
    before = dict(config)
    assert run.warmup_placement_bytes(config, arm) == expected
    assert config == before


@pytest.mark.parametrize('atomic,idle_atomic', [(True, False), (False, True)])
def test_native_client_warmup_remains_resident_with_later_parking_policy(atomic, idle_atomic):
    import torch

    events = []

    class StopAfterReady:
        def recv(self):
            raise RuntimeError('STOP_AFTER_NATIVE_WARMUP')

    config = dict(size=4, clients=1, idle_clients=1, private_weights=False,
                  atomic_phase=atomic, idle_atomic_phase=idle_atomic,
                  sequential_admission=False, host_bytes=4096, device='cpu', kind='mm')
    threads = torch.get_num_threads()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        run.client(0, 'independent', config, StopAfterReady(),
                   SimpleNamespace(put=events.append), address=None)
    finally:
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = tf32
    ready = next(event for event in events if event['event'] == 'ready')
    observed = ready['native_inventory']
    assert (observed['resident_bytes'], observed['parked_bytes']) == (128, 0)
    assert run.warmup_placement_bytes(config, 'independent') == (128, 0)
    assert not [event for event in events if event['event'] == 'cleanup_error']
