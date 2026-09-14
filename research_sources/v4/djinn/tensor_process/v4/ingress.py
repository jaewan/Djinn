"""Receiver-owned ingress and one-artifact output custody for V4."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping
import torch

from ..resources import DeviceResourceLedger, ResourceLease
from .contract import TerminalCompletion

class IngressError(RuntimeError): pass

def canonical_cpu_request_digest(inputs: Mapping[str, Any]) -> str:
    """Hash CPU request bytes only; a CUDA-to-CPU hash path is refused."""
    hasher = hashlib.sha256()
    for name in sorted(inputs):
        value = inputs[name]
        if not isinstance(name, str): raise IngressError("request names must be strings")
        hasher.update(name.encode() + b"\0")
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu": raise IngressError("D2H request hashing is forbidden")
            hasher.update(str(value.dtype).encode() + repr(tuple(value.shape)).encode())
            hasher.update(value.detach().contiguous().numpy().tobytes())
        elif isinstance(value, bytes): hasher.update(value)
        else: raise IngressError("V4 ingress accepts tensors or canonical bytes")
    return hasher.hexdigest()

@dataclass
class IngressLease:
    request_digest: str
    buffers: dict[str, torch.Tensor]
    quota: ResourceLease
    readiness: TerminalCompletion
    released: bool = False

class ReceiverOwnedIngress:
    def __init__(self, *, ledger: DeviceResourceLedger, owner: str) -> None:
        self._ledger, self._owner = ledger, owner

    def receive(self, inputs: Mapping[str, Any], *, device: torch.device | str = "cpu") -> IngressLease:
        digest = canonical_cpu_request_digest(inputs)
        tensors = {name: value for name, value in inputs.items() if isinstance(value, torch.Tensor)}
        nbytes = sum(int(value.nbytes) for value in tensors.values())
        quota = self._ledger.reserve(category="INGRESS", owner=self._owner, nbytes=nbytes)
        try:
            buffers = {name: torch.empty_like(value, device=device) for name, value in tensors.items()}
            for name, value in tensors.items(): buffers[name].copy_(value, non_blocking=True)
            normalized = torch.device(device)
            ready = (
                TerminalCompletion.record_cuda(stream=torch.cuda.current_stream(normalized))
                if normalized.type == "cuda" else TerminalCompletion.completed()
            )
            return IngressLease(digest, buffers, quota, ready)
        except BaseException:
            self._ledger.release(quota)
            raise

    def transfer_to_slot(self, lease: IngressLease, *, slot_owner: str) -> ResourceLease:
        if lease.released: raise IngressError("ingress lease is released")
        lease.quota = self._ledger.transfer(lease.quota, owner=slot_owner)
        return lease.quota

    def release(self, lease: IngressLease, *, terminal: TerminalCompletion | None = None) -> None:
        if lease.released: return
        if terminal is not None and not terminal.done: raise IngressError("cannot reuse ingress before terminal completion")
        self._ledger.release(lease.quota)
        lease.released = True
