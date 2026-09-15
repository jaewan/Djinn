"""Arm adapters for the dormancy experiment.

Every arm answers the same four questions -- can you serve this turn, did it
reuse prior state, how many device bytes do you hold while idle, and how did you
fail -- and `state_survival` is reduced to one definition here rather than being
whatever each system happens to report. See ADAPTERS.md for why that reduction
is the load-bearing part.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import subprocess
from typing import List, Optional, Protocol

from .workload import TurnResult, Workload


class ArmFailure(RuntimeError):
    """An arm could not serve the cell. Recorded verbatim, never summarised."""


@dataclass
class TurnOutcome:
    generated_ids: List[int]
    reused_state: Optional[bool]      # None means UNKNOWN, never assume False
    detail: dict = field(default_factory=dict)


class Arm(Protocol):
    name: str

    def setup(self, work: Workload) -> None: ...
    def open_session(self, session: int): ...
    def turn(self, handle, turn: int, prompt_ids: List[int]) -> TurnOutcome: ...
    def go_idle(self, handle, expected_seconds: float) -> None: ...
    def idle_gpu_bytes(self) -> int: ...
    def teardown(self) -> dict: ...


def with_descendants(pids) -> list:
    """`pids` plus every process descended from them, right now.

    The process that holds the device is usually not the one the arm knows
    about: vLLM V1 runs its EngineCore in a child, and asking about the parent
    alone reported 0 device bytes for an arm holding roughly 40 GB. Walking
    children covers that; it does NOT cover a process that has been reparented
    away, which is why the Djinn arm identifies its server by an inherited token
    instead.
    """
    import os

    children = {}
    try:
        entries = [e for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return list(pids)
    for entry in entries:
        try:
            with open(f"/proc/{entry}/stat") as handle:
                raw = handle.read()
            after = raw[raw.rindex(")") + 2:].split(" ")
            children.setdefault(int(after[1]), []).append(int(entry))   # ppid
        except (OSError, ValueError, IndexError):
            continue
    seen, stack = set(), list(int(p) for p in pids)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, ()))
    return sorted(seen)


def device_bytes_for(pids) -> Optional[int]:
    """Device bytes attributed to these pids by the driver, or None if unknown.

    `pids` must be the arm's WHOLE process tree, not the pid it launched. The
    Djinn server re-execs its real worker with start_new_session=True, so the
    process holding the device shares neither the session nor the process group
    of the launched pid; asking about the launched pid alone reported 0 bytes
    for an arm holding 39 GB. Each arm is responsible for naming its own
    processes -- see DjinnArm.owned_pids -- because only the arm knows how its
    server spawns.

    Deliberately not each arm's own accounting: vLLM reports its KV pool, Djinn
    its segments, a bare process nothing at all. Those measure different things
    and cannot be compared, so the comparison uses the one source that treats
    every arm identically.

    Returns None -- never a sentinel number -- when the device cannot be
    inspected. An earlier version returned -1, which reads as a byte count to
    any caller that sums or compares it, and this value feeds `idle_gpu_bytes`,
    a headline metric. Zero means "inspected, this arm holds nothing", which is
    a real and different answer.
    """
    wanted = {str(p) for p in pids}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    total = 0
    for line in result.stdout.splitlines():
        bits = [b.strip() for b in line.split(",")]
        if len(bits) == 2 and bits[0] in wanted and bits[1].isdigit():
            total += int(bits[1]) * 1024 * 1024
    return total


def assert_device_clean(exclude=()) -> None:
    """A cell that shared the GPU is not a capacity measurement."""
    keep = {str(p) for p in exclude}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise ArmFailure(f"cannot inspect the device: {exc!r}")
    foreign = [p.strip() for p in out.split() if p.strip() and p.strip() not in keep]
    if foreign:
        raise ArmFailure(f"device is not exclusive; foreign compute pids {foreign}")


def reduce_vllm_cached_tokens(cached_tokens: Optional[int], prior_prefix_len: int,
                              block_size: int = 1):
    """vLLM's reuse, reduced to the shared definition.

    A PARTIAL prefix hit is not a reuse. If any token of the prior prefix had to
    be recomputed, the turn paid prefill for it, which is exactly the cost this
    experiment is about. Counting partial hits as reuse would let an arm claim
    the benefit while paying the price.

    But the comparison is against what the engine COULD have cached, not against
    an exact token count it has no way to reach. vLLM's prefix cache is
    block-granular: a prefix of 4136 tokens at block_size 16 caches 4128, and
    the 8-token remainder is not cacheable by anyone. Requiring >= 4136 scored a
    99.8% hit as a miss, and did it only on turns whose prior prefix happened
    not to be block-aligned -- which is every turn after the first, because the
    prompt grows by the tokens generated. That put vLLM's state_survival at 0.5
    for a reason that was an artefact of this function and of nothing else, on
    the one axis where the arms were being compared most directly.

    So the bar is every block the engine could have reused. A genuine partial
    hit still fails: half a prefix is far below the block-aligned bar.
    """
    if cached_tokens is None:
        return None
    if prior_prefix_len <= 0:
        return None                      # turn 0 has nothing to resume
    block = max(1, int(block_size))
    reusable = (prior_prefix_len // block) * block
    return cached_tokens >= reusable


def reconcile(engine_says: Optional[bool], connector_says: Optional[bool]) -> Optional[bool]:
    """Two sources for one fact. Disagreement fails the cell, it does not pick a winner."""
    if engine_says is None:
        return connector_says
    if connector_says is None:
        return engine_says
    if engine_says != connector_says:
        raise ArmFailure(
            f"reuse sources disagree: engine={engine_says} connector={connector_says}; "
            "the cell cannot be scored")
    return engine_says
