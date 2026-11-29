"""Upload digest compatibility and validation, including formerly parked shared state."""
import hashlib
import pytest
from djinn.core.remote_tensor_contract import validate_remote_upload, SUPPORTED_DTYPES, dtype_from_name


@pytest.mark.parametrize('dtype_name', sorted(SUPPORTED_DTYPES))
@pytest.mark.parametrize('shape', [[1], [2, 3], [3, 2]])
def test_identity_matches_historical_byte_stream(dtype_name, shape):
    size = dtype_from_name(dtype_name).itemsize
    count = 1
    for dimension in shape:
        count *= dimension
    raw = bytes(range(count * size))
    request = dict(data=raw, shape=shape, dtype=dtype_name, immutable=True)
    data, geometry, dtype, key = validate_remote_upload(request, 1024)
    assert data is raw and geometry == shape and dtype == dtype_from_name(dtype_name)
    assert key == 'shared:' + hashlib.sha256(dtype_name.encode() + str(shape).encode() + raw).hexdigest()
    assert validate_remote_upload(dict(request, immutable=False), 1024)[3] is None


@pytest.mark.parametrize('replacement', [dict(data=bytearray(24)), dict(data=b''), dict(shape=[7]), dict(immutable=1), dict(shape=[True,6])])
def test_invalid_upload_is_rejected_before_hashing(monkeypatch, replacement):
    import djinn.core.remote_tensor_contract as contract
    monkeypatch.setattr(contract.hashlib, 'sha256', lambda *_: pytest.fail('invalid input reached hashing'))
    request = dict(data=bytes(24), shape=[2,3], dtype='torch.float32', immutable=True)
    request.update(replacement)
    with pytest.raises(ValueError):
        validate_remote_upload(request, 1024)


from tests.test_remote_tensor_rpc import worker


def test_reupload_restores_existing_shared_identity_and_preserves_survivor(worker):
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    value = torch.arange(12.0).reshape(3, 4)
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(value, immutable=True)
        view = x.t()
        a.park()
        assert x.storage_id in worker.runtime.residency.parked
        joined = b.tensor(value, immutable=True)
        assert joined.storage_id == x.storage_id == view.storage_id
        assert x.storage_id not in worker.runtime.residency.parked
        assert b.stats()['shared_bytes'] == value.numel() * value.element_size()
        left = worker.runtime.sessions[a.session_id].handles[x.handle_id][1]
        right = worker.runtime.sessions[b.session_id].handles[joined.handle_id][1]
        assert left.untyped_storage()._cdata == right.untyped_storage()._cdata
        assert torch.equal(view.materialize(), value.t())
        a.close()
        assert torch.equal(joined.materialize(), value)
    assert worker.runtime.stats()['unique_tensor_bytes'] == 0
