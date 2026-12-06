"""Provider-supplied placement actions, settled against observed device memory."""

from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from time import monotonic_ns


class StaleBacking(RuntimeError):
    """A prepared action has lost its backing or authority."""


@dataclass(frozen=True)
class Backing:
    key: str
    version: tuple
    placement: str
    size: int
    holders: int
    borrowers: int = 0

    def __post_init__(self):
        if any(type(value) is not int or value < 0 for value in (self.size, self.holders, self.borrowers)):
            raise ValueError("backing sizes and references must be nonnegative integers")


@dataclass(frozen=True)
class Move:
    source: Backing
    destination: str
    cost_ns: int
    recover_ns: int
    gpu_bytes: int
    host_bytes: int
    perform: Callable[[], Awaitable[None]]

    def __post_init__(self):
        if self.destination == self.source.placement or any(
            type(value) is not int or value < 0 for value in
            (self.cost_ns, self.recover_ns, self.gpu_bytes, self.host_bytes)
        ):
            raise ValueError("move must change placement with nonnegative costs")

    @property
    def estimated_return(self):
        return self.source.size if self.source.placement == "gpu" and self.destination != "gpu" else 0


class Placement:
    """Registry for trusted providers whose move bodies use the guarded device owner."""

    def __init__(self, sample, available_host):
        self.sample = sample
        self.available_host = available_host
        self.providers = {}
        self.receipts = []

    def enroll(self, provider):
        key = provider.backing().key
        if key in self.providers:
            raise ValueError(f"backing {key!r} is already enrolled")
        self.providers[key] = provider

    def backing(self, key):
        return self.providers[key].backing()

    def moves(self):
        for provider in self.providers.values():
            yield from provider.moves()

    async def apply(self, move):
        before = self.backing(move.source.key)
        if before != move.source or before.borrowers:
            raise StaleBacking(f"placement authority changed for {before.key}")
        if move.host_bytes > self.available_host():
            raise StaleBacking(f"host headroom changed for {before.key}")
        memory_before = self.sample()
        started = monotonic_ns()
        await move.perform()
        after = self.backing(before.key)
        if after.version != before.version or after.placement != move.destination:
            raise StaleBacking(f"placement settlement differs for {before.key}")
        return self._settled(before, after, memory_before, started)

    def _settled(self, before, after, memory_before, started):
        memory_after = self.sample()
        receipt = {
            "source": asdict(before),
            "destination": asdict(after),
            "estimated_return": before.size if before.placement == "gpu" else 0,
            "allocated_delta": memory_before["allocated"] - memory_after["allocated"],
            "driver_delta": memory_after["driver_free"] - memory_before["driver_free"],
            "memory_before": memory_before,
            "memory_after": memory_after,
            "started_ns": started,
            "settled_ns": monotonic_ns(),
            "duration_ns": monotonic_ns() - started,
        }
        self.receipts.append(receipt)
        return receipt
