"""Fail-closed boundary for the legacy inference-only LazyTensor frontend.

RemoteTensorV2 has a separate bounded storage/alias contract. Legacy LazyTensor
is a value DAG and cannot faithfully implement mutation or autograd.
"""
from __future__ import annotations

import torch


class UnsupportedLegacyTensorError(RuntimeError):
    pass


def _leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def check_operation(operation, inputs=(), kwargs=None):
    """Refuse effects the value DAG cannot represent before anything executes."""
    kwargs = kwargs or {}
    name = getattr(operation, '__name__', str(operation)).split('::')[-1].split('.')[0]
    schema = getattr(operation, '_schema', None)
    writes = bool(schema and any(a.alias_info is not None and a.alias_info.is_write
                                for a in schema.arguments))
    if writes or (name.endswith('_') and not name.endswith('__')) or name == '__setitem__' or kwargs.get('out') is not None:
        raise UnsupportedLegacyTensorError(
            f"Legacy LazyTensor cannot preserve mutation/alias semantics for {name}; "
            "in-place and out= operations require a storage-aware execution path."
        )
    if name in {'backward', 'register_hook', 'retain_grad', 'requires_grad_'} or kwargs.get('requires_grad', False):
        raise UnsupportedLegacyTensorError(
            "Legacy LazyTensor is inference-only; autograd is unsupported."
        )
    if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad
                                       for x in _leaves((inputs, kwargs))):
        raise UnsupportedLegacyTensorError(
            "Legacy LazyTensor cannot capture a grad-enabled tensor; use torch.no_grad() "
            "for inference or native PyTorch for training."
        )


def exact_meta(tensor):
    """Represent an ordinary strided tensor's full layout without its bytes."""
    if type(tensor).__name__ == 'LazyTensor':
        return tensor._layout_tensor()
    if tensor.layout is not torch.strided or tensor.is_conj() or tensor.is_neg():
        raise UnsupportedLegacyTensorError("Legacy layout inference admits ordinary strided tensors only")
    # Keep the backing extent and offset, including slices and zero-stride views.
    backing = torch.empty(tensor.untyped_storage().nbytes() // tensor.element_size(),
                          dtype=tensor.dtype, device='meta')
    return backing.as_strided(tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset())
