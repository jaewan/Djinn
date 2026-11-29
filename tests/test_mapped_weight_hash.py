"""Content-preserving page advice and dtype-aware prospective load controls."""
import ctypes
import gc
import hashlib
import mmap

import pytest
import torch

from djinn.backend.runtime import mapped_weight_hash as mapped
from djinn.server.model_cache_v23 import digest_state_dict


@pytest.fixture
def mapped_tensor(tmp_path):
    path = tmp_path / 'weights.bin'
    original = bytes(range(256)) * (mmap.PAGESIZE // 256) * 8
    path.write_bytes(original)
    with path.open('rb') as stream:
        owner = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
    tensor = torch.frombuffer(owner, dtype=torch.uint8)
    yield tensor, owner, path, original
    del tensor
    gc.collect()
    owner.close()


def test_mapped_advice_preserves_full_digest_and_private_dirty_bytes(mapped_tensor, monkeypatch):
    tensor, owner, path, original = mapped_tensor
    tensor[mmap.PAGESIZE + 19] = 71
    expected = digest_state_dict({'w': tensor}, 'full')
    monkeypatch.setenv(mapped.ENV, '1')
    assert digest_state_dict({'w': tensor}, 'full') == expected
    assert tensor[mmap.PAGESIZE + 19].item() == 71
    assert path.read_bytes() == original
    assert digest_state_dict({'w': tensor}, 'full') == expected


def test_dirty_control_discriminates_destructive_dontneed(mapped_tensor, monkeypatch):
    tensor, owner, _, _ = mapped_tensor
    tensor[mmap.PAGESIZE + 19] = 71
    expected = digest_state_dict({'w': tensor}, 'full')
    def destructive(start, length):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        assert libc.madvise(start, length, mmap.MADV_DONTNEED) == 0
    monkeypatch.setenv(mapped.ENV, '1')
    monkeypatch.setattr(mapped, '_pageout', destructive)
    # The first hash observes the mutation before the injected destructive
    # advice. A subsequent read exposes why that advice is forbidden.
    assert digest_state_dict({'w': tensor}, 'full') == expected
    assert tensor[mmap.PAGESIZE + 19].item() != 71
    assert digest_state_dict({'w': tensor}, 'full') != expected


def test_only_whole_pages_within_live_mapped_view_are_advised(mapped_tensor, monkeypatch):
    tensor, _, _, _ = mapped_tensor
    view = tensor[17:-23]
    calls = []
    monkeypatch.setenv(mapped.ENV, '1')
    monkeypatch.setattr(mapped, 'CHUNK_BYTES', mmap.PAGESIZE * 2)
    monkeypatch.setattr(mapped, '_pageout', lambda lo, size: calls.append((lo, size)))
    expected = hashlib.sha256(view.numpy().data).hexdigest()
    h = hashlib.sha256(); helper = mapped.MappedWeightHasher(); helper.update(h, view)
    assert h.hexdigest() == expected
    assert calls
    for lo, size in calls:
        assert lo % mmap.PAGESIZE == size % mmap.PAGESIZE == 0
        assert view.data_ptr() <= lo < lo + size <= view.data_ptr() + view.numel()
    assert helper.advised_bytes == sum(size for _, size in calls)


def test_anonymous_and_disabled_paths_never_advise(mapped_tensor, monkeypatch):
    tensor, _, _, _ = mapped_tensor
    calls = []
    monkeypatch.setattr(mapped, '_pageout', lambda *args: calls.append(args))
    expected = digest_state_dict({'w': tensor}, 'full')
    monkeypatch.delenv(mapped.ENV, raising=False)
    assert digest_state_dict({'w': tensor}, 'full') == expected
    monkeypatch.setenv(mapped.ENV, '1')
    assert digest_state_dict({'w': tensor.clone()}, 'full') == expected
    assert calls == []


def test_advice_failure_refuses_instead_of_silently_unbounded_hash(mapped_tensor, monkeypatch):
    tensor, _, _, _ = mapped_tensor
    monkeypatch.setenv(mapped.ENV, '1')
    def failed(*args):
        raise OSError('injected pageout failure')
    monkeypatch.setattr(mapped, '_pageout', failed)
    with pytest.raises(OSError, match='injected pageout'):
        digest_state_dict({'w': tensor}, 'full')


def test_declared_precision_keeps_stored_wide_payload_and_buffer_allowance(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from djinn.server.host_load_admission import checkpoint_load_reservation
    save_file({'half': torch.ones(16, dtype=torch.float16),
               'wide': torch.ones(8, dtype=torch.float64)}, str(tmp_path / 'model.safetensors'))
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '17')
    assert checkpoint_load_reservation(tmp_path) == 64 + 64 + 17
    assert checkpoint_load_reservation(tmp_path, floating_dtype_bytes=2) == 32 + 64 + 17
    with pytest.raises(ValueError, match='precision'):
        checkpoint_load_reservation(tmp_path, floating_dtype_bytes=1)


def test_wrong_actual_loader_dtype_refuses_before_publication(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from djinn.backend.runtime import host_memory
    from djinn.server.host_load_admission import load_with_host_admission
    save_file({'weight': torch.ones(16, dtype=torch.float16)}, str(tmp_path / 'model.safetensors'))
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '0')
    budget = host_memory.HostMemoryBudget(32)
    monkeypatch.setattr(host_memory, '_budget', budget)
    with pytest.raises(host_memory.HostMemoryRejected):
        load_with_host_admission(lambda *args: torch.nn.Linear(16, 1, bias=False),
                                 tmp_path, floating_dtype_bytes=2)
    assert budget.snapshot()['reserved_bytes'] == 0
    model = load_with_host_admission(lambda *args: torch.nn.Linear(16, 1, bias=False).half(),
                                    tmp_path, floating_dtype_bytes=2)
    assert model._djinn_host_load_admission['reserved_bytes'] == 32
    assert budget.snapshot()['unique_storage_bytes'] == 32
