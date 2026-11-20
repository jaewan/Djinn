"""Identity and backing semantics for GPU-free target capture lowering."""
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from OSDI_Evaluation.architecture_hypotheses.probe_cuda_regions import basic_index_mode


@pytest.mark.parametrize("shape,key", [((3,), ()), ((), ()), ((), Ellipsis)])
def test_empty_index_preserves_distinct_alias_identity(shape, key):
    native = torch.zeros(shape)
    expected = native[key]
    initialized = torch.cuda.is_initialized()
    mode = FakeTensorMode(allow_fallback_kernels=False)
    fake = FakeTensor(mode, torch.empty(shape, device="meta"), torch.device("cuda:0"))
    with mode, basic_index_mode():
        actual = fake[key]
    assert (actual is fake) == (expected is native) == False
    assert actual.untyped_storage()._cdata == fake.untyped_storage()._cdata
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.storage_offset() == expected.storage_offset()
    assert torch.cuda.is_initialized() == initialized
