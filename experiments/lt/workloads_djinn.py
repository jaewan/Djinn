"""Djinn arm: contract-facing adapters for the F2 comparison.

Counting boundary (diffusion screen v1.1 section 2.2): the tensor-program body is
excluded from BOTH arms as identical by construction. It lives in
`tensor_program_*` below and is not counted. What is counted is the wrapping --
everything the application author writes because the workload crosses a remote
boundary.
"""
import torch
import djinn


def tensor_program_chain(x, b, n):
    """NOT COUNTED: the arithmetic, identical in both arms."""
    for _ in range(n):
        x = x + b
    return x


def tensor_program_refine(x, scale):
    """NOT COUNTED: the arithmetic, identical in both arms."""
    return (x * scale).relu()


def djinn_w1_adapter(n):
    a = torch.randn(64, 64, device="remote_accelerator:0")
    b = torch.randn(64, 64, device="remote_accelerator:0")
    out = tensor_program_chain(a, b, n)
    return out.cpu()


def djinn_w2_adapter(n, scale):
    a = torch.randn(64, 64, device="remote_accelerator:0")
    b = torch.randn(64, 64, device="remote_accelerator:0")
    mid = tensor_program_chain(a, b, n)
    handle = djinn.persist(mid.cpu())
    observed = float(handle.read().sum())
    refined = tensor_program_refine(handle.as_lazy(), scale)
    result = refined.cpu()
    handle.close()
    return observed, result
