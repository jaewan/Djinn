"""Production P5 alias/staging/retirement gate with independent CPU clients."""
import os
import traceback


def client(address, number, ready, first_closed, results):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    try:
        import torch
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
        from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
        from .qualify_residency import resource_snapshot

        torch.set_num_threads(1)
        with RemoteTensorSession(address) as session:
            weight = session.tensor(torch.ones(16, 16), immutable=True)
            initial = session.stats()
            result = dict(client=number, pid=os.getpid(), worker_pid=initial['pid'],
                          storage_id=weight.storage_id)
            ready.wait(30)
            if number == 0:
                x = session.tensor(torch.zeros(16, 16))
                alias = x.t()
                before = session.stats()['handles']
                for _ in range(260):
                    assert x.add_(1) is x
                assert session.stats()['handles'] == before
                with session.group():
                    for _ in range(12):
                        assert alias.add_(1) is alias
                    independent = x.clone()
                    x.add_(1)
                assert session.stats()['handles'] == before + 1
                assert torch.equal(x.materialize(), torch.full((16, 16), 273.0))
                assert torch.equal(alias.materialize(), torch.full((16, 16), 273.0))
                assert torch.equal(independent.materialize(), torch.full((16, 16), 272.0))
                result['inplace_calls_without_handle_growth'] = 273
                assert session.release(alias, independent) == 2
                assert torch.equal(x.materialize(), torch.full((16, 16), 273.0))
                # Repeated create/release cycles exceed the old lifetime quota.
                for _ in range(260):
                    temporary = x.clone()
                    assert session.release(temporary) == 1
                assert session.stats()['handles'] == before - 1
                assert session.release(x, weight) == 2
                session.close()
                first_closed.set()
            else:
                assert first_closed.wait(60)
                assert torch.equal(weight.materialize(), torch.ones(16, 16))
                parked = session.park()
                assert parked['stats']['parked_tensor_bytes'] == 1024
                result['parked_inventory'] = resource_snapshot(address, 0, 1024)
                assert session.release(weight) == 1
                after = session.stats()
                assert after['handles'] == after['unique_tensor_bytes'] == 0
                assert after['parked_tensor_bytes'] == after['shared_bytes'] == 0
                result['released_inventory'] = resource_snapshot(address, 0, 0)
                try:
                    weight.materialize()
                except RemoteTensorV2Error:
                    pass
                else:
                    raise AssertionError('retired wrapper remained usable')
            result.update(exact=True, cuda_initialized=torch.cuda.is_initialized())
            assert not result['cuda_initialized']
        results.put(result)
    except BaseException:
        results.put(dict(client=number, error=traceback.format_exc()))
        raise
