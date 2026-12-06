"""Apply one authority check, admission and completion boundary per action."""

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

from djinn.server.completion_safe_launch import (
    assert_gpu_completion_known, await_uninterruptibly, completion_cleanup_allowed,
    quarantine_if_completion_unknown,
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
    growth: int = 0
    host: int = 0
    step_shape: tuple[int, int] | None = None
    protects_all_grants: bool = False
    is_replay: Callable[[], bool] | None = None


class DeviceOwner:
    def __init__(self, controller, host_budget, record, *, memory=lambda phase: {}):
        if not gpu_serialization_enabled():
            raise ValueError("mixed placement requires GPU serialization")
        self.loop = asyncio.get_running_loop()
        self.controller = controller
        self.host_budget = host_budget
        self.record = record
        self.memory = memory

    async def run(self, action):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("mixed placement dispatch belongs to one event loop")
        admitted = asyncio.Event()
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
                reservation = nullcontext() if replay else self.controller.reservation(
                    phase=action.phase, required_bytes=action.workspace,
                    session_id=action.authority.session, step_shape=action.step_shape,
                    persistent_bytes=0 if action.protects_all_grants else action.growth,
                    durable_bytes=action.growth if action.protects_all_grants else 0,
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
