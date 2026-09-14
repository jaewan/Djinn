"""Argument-aware classification of ``Tensor.to`` at the Djinn boundary.

``to`` was a blanket materialization trigger, matched by name with no look at
its arguments, so **every** ``.to(...)`` pulled a LazyTensor off the remote path
-- including a dtype-only conversion and a no-op. The consequence was not merely
a lost optimization: an end-to-end probe found
``torch.randn(2, 2, device="remote_accelerator:0").to(torch.float64)`` returning
a concrete CPU ``Tensor``, so a subsequent ``torch.mm`` silently succeeded where
native PyTorch raises a dtype error.

``to`` is really several operations sharing one name:

* ``to(dtype, non_blocking=False, copy=False, memory_format=...)``
* ``to(device=None, dtype=None, non_blocking=False, copy=False, memory_format=...)``
* ``to(other, non_blocking=False, copy=False)``

Only a transfer whose *target device is the host* crosses Djinn's boundary. A
dtype change, a memory-format change, a ``copy=True``, or a no-op stays remote,
because none of them requires the value on the client.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["ToDisposition", "ToRequest", "classify_to", "HOST_DEVICE_TYPES"]

HOST_DEVICE_TYPES = frozenset({"cpu", "meta"})
REMOTE_DEVICE_TYPES = frozenset({"remote_accelerator"})


class ToDisposition:
    """What the boundary should do with this ``to`` call."""

    REMOTE_LAZY = "REMOTE_LAZY"
    MATERIALIZE_TO_HOST = "MATERIALIZE_TO_HOST"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class ToRequest:
    disposition: str
    reason: str
    target_device: torch.device | None = None
    target_dtype: torch.dtype | None = None
    copy: bool = False
    non_blocking: bool = False
    memory_format: Any = None


#: Returned when a device argument was supplied but could not be parsed. It must
#: never collapse into "no device supplied": that would turn an unrecognized
#: target into a silent remote-lazy conversion.
UNPARSEABLE = "<unparseable-device>"

#: `torch.device("remote_accelerator:0")` raises in this build, so the remote
#: target is recognized by name before torch is asked to parse it.
REMOTE_DEVICE_MARKER = "<remote-accelerator>"


def _as_device(value: Any) -> Any:
    """Return a ``torch.device``, ``REMOTE_DEVICE_MARKER``, ``UNPARSEABLE``, or ``None``."""
    if value is None:
        return None
    if isinstance(value, torch.device):
        return value
    if isinstance(value, str):
        head = value.split(":", 1)[0]
        if head in REMOTE_DEVICE_TYPES:
            return REMOTE_DEVICE_MARKER
        try:
            return torch.device(value)
        except (RuntimeError, ValueError):
            return UNPARSEABLE
    if isinstance(value, int):
        return torch.device("cuda", value)
    return UNPARSEABLE


def _parse(args: tuple, kwargs: dict) -> tuple[Any, torch.dtype | None, dict]:
    """Bind ``Tensor.to``'s overloads to (device, dtype, flags).

    ``args`` excludes ``self``.
    """
    device = _as_device(kwargs.get("device"))
    dtype = kwargs.get("dtype")
    flags = {
        "copy": bool(kwargs.get("copy", False)),
        "non_blocking": bool(kwargs.get("non_blocking", False)),
        "memory_format": kwargs.get("memory_format"),
    }

    for arg in args:
        if isinstance(arg, torch.dtype):
            dtype = arg
        elif isinstance(arg, torch.Tensor):
            # to(other): adopt the other tensor's device and dtype.
            device = device if device is not None else arg.device
            dtype = dtype if dtype is not None else arg.dtype
        elif isinstance(arg, (str, torch.device)):
            parsed = _as_device(arg)
            if parsed is not None:
                device = parsed
        elif isinstance(arg, bool):
            # positional non_blocking
            flags["non_blocking"] = arg
        elif arg is not None and hasattr(arg, "__module__") and "memory_format" in str(type(arg)):
            flags["memory_format"] = arg

    return device, dtype, flags


def classify_to(source: Any, args: tuple, kwargs: dict) -> ToRequest:
    """Decide whether this ``to`` call leaves the remote path.

    ``source`` is the tensor ``to`` was called on; ``args`` excludes it.
    """
    device, dtype, flags = _parse(tuple(args), dict(kwargs or {}))

    if device is None:
        # dtype-only, memory-format-only, copy-only, or a plain no-op. None of
        # these needs the value on the client.
        return ToRequest(
            disposition=ToDisposition.REMOTE_LAZY,
            reason="no target device: conversion stays on the remote path",
            target_dtype=dtype,
            **flags,
        )

    if device is REMOTE_DEVICE_MARKER:
        return ToRequest(
            disposition=ToDisposition.REMOTE_LAZY,
            reason="target is the remote accelerator",
            target_dtype=dtype,
            **flags,
        )

    if device is UNPARSEABLE:
        return ToRequest(
            disposition=ToDisposition.UNSUPPORTED,
            reason=(
                "a device argument was supplied but could not be parsed; refusing "
                "rather than treating it as a dtype-only conversion"
            ),
            target_dtype=dtype,
            **flags,
        )

    if device.type in HOST_DEVICE_TYPES:
        return ToRequest(
            disposition=ToDisposition.MATERIALIZE_TO_HOST,
            reason=f"explicit transfer to host device {device}",
            target_device=device,
            target_dtype=dtype,
            **flags,
        )

    # A concrete third device -- 'cuda' from a GPU-free client, say. Executing it
    # locally would be exactly the silent local CUDA execution the compatibility
    # contract forbids, so refuse rather than guess.
    return ToRequest(
        disposition=ToDisposition.UNSUPPORTED,
        reason=(
            f"target device {device} is neither the host boundary nor the remote "
            "accelerator; Djinn will not execute it locally"
        ),
        target_device=device,
        target_dtype=dtype,
        **flags,
    )
