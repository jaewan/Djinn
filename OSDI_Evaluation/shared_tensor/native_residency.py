"""Trusted fixed-program native offload reference, not a production runtime.

One executor owns this object. Copies join before placement changes. It does not
implement Djinn's generic aliases, rollback, leases, or failure isolation.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Backing:
    resident: object
    owners: set = field(default_factory=set)
    host: object = None


class NativeResidency:
    def __init__(self, device, host_bytes, *, trim_on_park=False):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.host_bytes = host_bytes
        self.trim_on_park = trim_on_park
        self.backings = {}
        self.bindings = {}
        self.idle = set()
        self.h2d_bytes = self.d2h_bytes = 0
        self.transient_host_bytes = 0
        self.peak_transient_host_bytes = 0

    @contextmanager
    def response_reservation(self, nbytes):
        """Charge the same conservative output copies used by Djinn.

        The native control materializes a CPU tensor and a bytes payload before
        its blocking socket send.  Include the bounded queued-write allowance
        so both arms make the capacity decision with the same formula.
        """
        from djinn.wire.response_framing import RESPONSE_MAX_QUEUED_BYTES
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError("response bytes must be a positive integer")
        metadata_bytes = 4096
        charge = (2 * nbytes + 2 * metadata_bytes
                  + min(RESPONSE_MAX_QUEUED_BYTES, nbytes + metadata_bytes))
        parked = self.snapshot()["parked_bytes"]
        if parked + self.transient_host_bytes + charge > self.host_bytes:
            raise MemoryError("native response host quota")
        self.transient_host_bytes += charge
        self.peak_transient_host_bytes = max(
            self.peak_transient_host_bytes, self.transient_host_bytes
        )
        try:
            yield charge
        finally:
            self.transient_host_bytes -= charge

    def add(self, owner, x, weight, *, shared=True):
        if owner in self.bindings:
            raise ValueError("duplicate owner")
        key = "shared" if shared else (owner, "weight")
        if key not in self.backings:
            self.backings[key] = Backing(weight.to(self.device, copy=True))
        self.backings[key].owners.add(owner)
        private = (owner, "state")
        self.backings[private] = Backing(x.to(self.device, copy=True), {owner})
        self.bindings[owner] = (private, key)

    def attach_shared(self, owner, x):
        """Attach private state to the already verified benchmark backing."""
        if owner in self.bindings:
            raise ValueError("duplicate owner")
        if "shared" not in self.backings:
            raise ValueError("shared backing is not published")
        self.backings["shared"].owners.add(owner)
        private = (owner, "state")
        self.backings[private] = Backing(x.to(self.device, copy=True), {owner})
        self.bindings[owner] = (private, "shared")

    def values(self, owner):
        self.idle.discard(owner)
        for key in self.bindings[owner]:
            backing = self.backings[key]
            if backing.resident is None:
                restored = backing.host.to(self.device, copy=True, non_blocking=True)
                if self.device.type == "cuda":
                    self.torch.cuda.synchronize(self.device)
                    self.h2d_bytes += backing.host.numel() * backing.host.element_size()
                backing.resident, backing.host = restored, None
        return tuple(self.backings[key].resident for key in self.bindings[owner])

    def park(self, owner):
        self.idle.add(owner)
        moved, blocked = 0, []
        for key in self.bindings[owner]:
            backing = self.backings[key]
            if backing.resident is None:
                continue
            if not backing.owners <= self.idle:
                blocked.append(str(key))
                continue
            size = backing.resident.numel() * backing.resident.element_size()
            if self.snapshot()["parked_bytes"] + size > self.host_bytes:
                raise MemoryError("native pinned host quota")
            host = self.torch.empty_like(backing.resident, device="cpu",
                                         pin_memory=self.device.type == "cuda")
            host.copy_(backing.resident, non_blocking=True)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
                self.d2h_bytes += size
            backing.host, backing.resident = host, None
            moved += size
        if self.trim_on_park and self.device.type == "cuda":
            # Separate native processes cannot reuse one another's cached blocks.
            self.torch.cuda.empty_cache()
        return dict(moved_bytes=moved, blocked_shared=blocked, failed_storages=[],
                    inventory=self.snapshot())

    def close(self, owner):
        for key in self.bindings.pop(owner):
            backing = self.backings[key]
            backing.owners.remove(owner)
            if not backing.owners:
                del self.backings[key]
        self.idle.discard(owner)

    def snapshot(self):
        resident = sum(b.resident.numel() * b.resident.element_size()
                       for b in self.backings.values() if b.resident is not None)
        parked = sum(b.host.numel() * b.host.element_size()
                     for b in self.backings.values() if b.host is not None)
        return dict(resident_bytes=resident, parked_bytes=parked,
                    physical_bytes=resident + parked, owners=len(self.bindings),
                    pinned_host_bytes=parked if self.device.type == "cuda" else 0,
                    transient_host_bytes=self.transient_host_bytes,
                    peak_transient_host_bytes=self.peak_transient_host_bytes,
                    host_accounted_bytes=parked + self.transient_host_bytes,
                    h2d_bytes=self.h2d_bytes, d2h_bytes=self.d2h_bytes,
                    gpu_allocated_bytes=self.torch.cuda.memory_allocated(self.device)
                    if self.device.type == "cuda" else None,
                    gpu_reserved_bytes=self.torch.cuda.memory_reserved(self.device)
                    if self.device.type == "cuda" else None,
                    gpu_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device)
                    if self.device.type == "cuda" else None,
                    gpu_peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device)
                    if self.device.type == "cuda" else None)
