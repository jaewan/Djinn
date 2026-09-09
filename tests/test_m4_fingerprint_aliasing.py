"""M4: fingerprint must not alias models that differ (arch/param-set/dtype),
while preserving register==execute consistency and base-sharing."""
import torch
import torch.nn as nn
from djinn.core.fingerprint_policy import FingerprintPolicy


class _A(nn.Module):
    def __init__(self, d=8): super().__init__(); self.lin = nn.Linear(d, d)
    def forward(self, x): return self.lin(x)


def _fp(model, model_id=None):
    return FingerprintPolicy().compute_fingerprint(model=model, model_id=model_id)[0]


def test_param_signature_discriminates_dtype_quantization():
    m_fp32 = _A().to(torch.float32)
    m_fp16 = _A().to(torch.float16)
    from djinn.core.fingerprint_policy import FingerprintPolicy as FP
    p = FP()
    # param signature must differ by dtype (quantization aliasing guard)
    assert p._compute_param_signature(m_fp32) != p._compute_param_signature(m_fp16)


def test_param_signature_discriminates_param_set():
    from djinn.core.fingerprint_policy import FingerprintPolicy as FP
    p = FP()
    assert p._compute_param_signature(_A(8)) != p._compute_param_signature(_A(16))


def test_param_signature_stable_same_model():
    from djinn.core.fingerprint_policy import FingerprintPolicy as FP
    p = FP()
    m = _A()
    assert p._compute_param_signature(m) == p._compute_param_signature(m)


def test_param_signature_works_on_meta_ghost():
    # meta tensors have shape+dtype but no storage — must still hash
    from djinn.core.fingerprint_policy import FingerprintPolicy as FP
    with torch.device('meta'):
        ghost = _A()
    sig = FP()._compute_param_signature(ghost)
    assert isinstance(sig, str) and len(sig) == 16
