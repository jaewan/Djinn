"""Apply one authority check, admission and completion boundary per action."""

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

import torch

from djinn.server.completion_safe_launch import (
    assert_gpu_completion_known, await_uninterruptibly, completion_cleanup_allowed,
    quarantine_if_completion_unknown, run_completion_safe,
)
from djinn.server.gpu_serialization import gpu_execution_guard, gpu_serialization_enabled


@dataclass(frozen=True)
class Authority:
    incarnation: str
    session: str
    epoch: int
    version: int
    attempt: str


@dataclass(frozen=True)
class ActionResult:
    reply: object = None
    published_version: int | None = None
    released_bytes: int = 0
    host_commit_ready: bool = False


@dataclass(frozen=True)
class Action:
    phase: str
    authority: Authority
    validate: Callable[[], Awaitable[None]]
    execute: Callable[[], Awaitable[ActionResult]]
    placement: Callable[[], str]
    workspace: int = 0
    growth: int | Callable[[], int] = 0
    host: int = 0
    step_shape: tuple[int, int] | None = None
    protects_all_grants: bool = False
    is_replay: Callable[[], bool] | None = None


@dataclass(frozen=True)
class Phase:
    """One schedulable device segment with its peak incremental demand."""

    name: str
    validate: Callable[[], Awaitable[None]]
    placement: Callable[[], str]
    workspace: int
    growth: int = 0
    host: int = 0
    step_shape: tuple[int, int] | None = None

    def __post_init__(self):
        if not all(type(amount) is int and amount >= 0 for amount in (self.workspace, self.growth, self.host)):
            raise ValueError("phase resource claims must be non-negative byte counts")


@dataclass(frozen=True)
class PhaseProgress:
    complete: bool
    value: object = None
    # Physical custody stays with this operation until the next fenced phase.
    retained: tuple[object, ...] = ()


class PhaseOperation:
    """Own the attempt across yields and issue one final publication receipt."""

    def __init__(self, owner, authority, device):
        self._owner = owner
        self._authority = authority
        self._device = device
        self._in_flight = False
        self._terminal = None
        self._closed = False
        self._retained = ()

    async def run(self, phase: Phase, launch: Callable[[], PhaseProgress]):
        if self._in_flight or self._closed or self._terminal is not None:
            raise RuntimeError("phase operation is already active or finished")
        self._in_flight = True

        async def execute():
            progress = await self._owner.fence(launch, self._device)
            if not isinstance(progress, PhaseProgress) or (progress.complete and progress.retained):
                raise RuntimeError("phase outcomes must declare whether their backing is retained")
            if progress.complete:
                self._terminal = phase.name
                self._retained = ()
            else:
                # The launch owns the suspended computation. The backing stays
                # allocated and contributes to the next driver's admission sample.
                self._retained = (launch, *progress.retained)
            return ActionResult(progress, host_commit_ready=progress.complete)

        try:
            result = await self._owner.run(Action(
                phase.name, self._authority, phase.validate, execute, phase.placement,
                workspace=phase.workspace, growth=phase.growth, host=phase.host, step_shape=phase.step_shape))
            return result.reply
        finally:
            self._in_flight = False

    def require_completion(self):
        assert_gpu_completion_known()
        if self._terminal is None or self._closed:
            raise RuntimeError("publication requires a final fenced phase")

    def record_publication(self, version):
        # Reporting may follow a producer-level atomic commit. The proof is
        # specific to this attempt, and a later fault cannot undo that commit.
        if self._terminal is None or self._closed:
            raise RuntimeError("publication requires a final fenced phase")
        if version != self._authority.version + 1:
            raise RuntimeError("publication does not advance the admitted version")
        self._closed = True
        self._owner.record("host_publication", phase=self._terminal, authority=asdict(self._authority),
                           version=version)

    def close(self):
        if self._in_flight:
            raise RuntimeError("cannot close an active phase operation")
        if not quarantine_if_completion_unknown(self):
            self._retained = ()
        self._closed = True


class DeviceOwner:
    def __init__(self, controller, host_budget, record, *, memory=lambda phase: {}):
        if not gpu_serialization_enabled():
            raise ValueError("mixed placement requires GPU serialization")
        self.loop = asyncio.get_running_loop()
        self.controller = controller
        self.host_budget = host_budget
        self.record = record
        self.memory = memory

    def operation(self, authority, device):
        return PhaseOperation(self, authority, torch.device(device))

    async def fence(self, launch, device):
        """Join the actual device completion inside the admitting guard."""
        cuda_device = device if device.type == "cuda" else None

        def synchronize():
            if cuda_device is not None:
                torch.cuda.synchronize(cuda_device)

        return await run_completion_safe(launch, synchronize, cuda_device=cuda_device)

    async def trim_cache(self, target_free):
        """Return unused allocator segments at a serialized device cut."""
        async with gpu_execution_guard(phase="allocator_trim"):
            assert_gpu_completion_known()
            device = torch.device("cuda:0")
            before, _ = torch.cuda.mem_get_info(device)
            unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if before >= target_free or before + unused < target_free:
                return None
            await self.fence(torch.cuda.empty_cache, device)
            after, _ = torch.cuda.mem_get_info(device)
            return dict(before=before, after=after, unused=unused, target=target_free)

    async def run(self, action):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("mixed placement dispatch belongs to one event loop")
        assert_gpu_completion_known()
        admitted = asyncio.Event()
        self.record("ready", phase=action.phase, authority=asdict(action.authority))
        task = asyncio.create_task(self._run_guarded(action, admitted))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not admitted.is_set():
                task.cancel()
            await await_uninterruptibly(asyncio.gather(task, return_exceptions=True),
                                        reraise_deferred=False)
            raise

    async def _run_guarded(self, action, admitted):
        async with gpu_execution_guard(phase=action.phase):
            identity = asdict(action.authority)
            admission = {}
            result = host = None
            error = None
            launched = False
            try:
                await action.validate()
                # An identical request can commit while this caller waits for
                # the guard. Resolve replay under that same guard.
                replay = action.is_replay is not None and action.is_replay()
                if action.host and not replay:
                    host = self.host_budget.reserve(action.authority.session, action.phase, action.host)
                if replay:
                    admission["replay"] = True
                growth = action.growth
                if not replay and callable(growth):
                    growth = growth()  # select and price this placement under the launch guard
                reservation = nullcontext() if replay else self.controller.reservation(
                    phase=action.phase, required_bytes=action.workspace,
                    session_id=action.authority.session, step_shape=action.step_shape,
                    persistent_bytes=0 if action.protects_all_grants else growth,
                    durable_bytes=growth if action.protects_all_grants else 0,
                    restore_trace=admission,
                )
                with reservation:
                    admitted.set()
                    launched = True
                    self.record("dispatch", phase=action.phase, authority=identity, admission=admission)
                    result = await action.execute()
                    assert_gpu_completion_known()
                    if result.published_version is not None:
                        self.record("publication", phase=action.phase, authority=identity,
                                    version=result.published_version)
                    return result
            except BaseException as caught:
                error = caught
                if not completion_cleanup_allowed(caught):
                    quarantine_if_completion_unknown((self, action, host, result))
                raise
            finally:
                if completion_cleanup_allowed(error):
                    if host is not None:
                        host.release()
                    proof = {"host_commit_ready": True} if result is not None and result.host_commit_ready else {}
                    self.record("settled", phase=action.phase, authority=identity,
                                launched=launched, placement=action.placement(),
                                released_bytes=result.released_bytes if result is not None else 0,
                                error=type(error).__name__ if error is not None else None,
                                admission=admission, memory=self.memory(action.phase), **proof)
                else:
                    self.record("quarantined", phase=action.phase, authority=identity, launched=launched)
