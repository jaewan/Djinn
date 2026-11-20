"""Mutation-group telemetry integration without weakening per-node admission."""
from contextlib import contextmanager
import pytest
import torch
from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.gpu_reservation import GpuReservationController


@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('fail_late', [False, True])
def test_mutable_group_batches_observations_but_keeps_reservations(worker, monkeypatch, batched, fail_late):
    import djinn.server.remote_tensor_groups as groups
    controller = GpuReservationController(safety_margin_bytes=0)
    worker.runtime.region_telemetry_batch = batched
    peaks, samples, admissions = [], [], []
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        alias = x.view(2, 4)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, 'is_available', lambda: True)
            def free(device):
                samples.append(device)
                return 10**9, 2*10**9
            def peak(device):
                peaks.append(device)
                return 1024
            patch.setattr(torch.cuda, 'mem_get_info', free)
            patch.setattr(torch.cuda, 'max_memory_allocated', peak)
            patch.setattr(torch.cuda, 'max_memory_reserved', lambda device: 2048)
            patch.setattr(groups, 'get_gpu_reservation_controller', lambda: controller)
            @contextmanager
            def preflight(device, nbytes, *, phase):
                with controller.reservation(phase=phase, required_bytes=nbytes):
                    admissions.append(nbytes)
                    assert controller.stats()['active'] == 1
                    if fail_late and len(admissions) == 3:
                        raise ValueError('late admission-body failure')
                    yield
            # Exercise the actual controller on CPU storage with deterministic
            # CUDA observations; A40 acquisition separately checks real calls.
            patch.setattr(groups, 'device_allocation_preflight', preflight)
            def execute():
                with session.group():
                    for _ in range(12):
                        alias.add_(1)
            if fail_late:
                with pytest.raises(RemoteTensorV2Error, match='late admission-body failure'):
                    execute()
            else:
                execute()
        count = 3 if fail_late else 12
        assert admissions == [32] + [0]*(count-1)
        assert controller.stats()['admitted'] == count
        assert controller.stats()['active'] == 0
        assert len(peaks) == (1 if batched else count)
        assert len(samples) == count + (1 if batched else count)
        assert not hasattr(controller._telemetry_local, 'pending')
        assert torch.equal(x.materialize(), torch.ones(8)*(1 if fail_late else 13))
        assert x.remote_view.version == alias.remote_view.version == (0 if fail_late else 12)
