"""Opt-in bounded decode batching of already-started public V1 requests.

No second scheduler admission or request hold. Collection has a finite window;
only equal model/placement, tenant, QoS, KV geometry and generation length join.
One cancelled running member aborts the fixed cohort after completion joins.
The public request owners still choose and publish their own terminal outcomes.
Semantic KV stays session-owned. Opt-in CUDA uses additional memory-only quota;
all GPU operations remain serialized and completion joined.
"""
from dataclasses import dataclass, field
import asyncio
import math
import time

from djinn.server.decode_cohort import DecodeMember, _validate
from djinn.server.owned_decode_cohort import CohortRequest, execute_owned_cohort


class CohortAborted(RuntimeError):
    code = 'DECODE_COHORT_ABORTED'


@dataclass(eq=False)
class _Member:
    hold: object
    snapshot: DecodeMember


@dataclass(eq=False)
class _Group:
    key: tuple
    model: object
    cache: object
    fingerprint: str
    steps: int
    done: asyncio.Future
    members: list = field(default_factory=list)
    timer: object = None
    task: object = None
    owner: object = None
    remaining: int = 0
    collect_until: float = 0.0
    device_budget: object = None
    abort: object = field(default_factory=asyncio.Event)
    slot: object = None

    def release_slot(self):
        slot, self.slot = self.slot, None
        if slot is not None:
            slot.release()


class MemberOutput:
    def __init__(self, group, result):
        self._group = group
        self.result = result

    async def close(self):
        from djinn.server.completion_safe_launch import quarantine_if_completion_unknown
        if quarantine_if_completion_unknown(self):
            # Release scheduling permission, not storage/charges. The poisoned
            # GPU guard refuses every subsequent issuing operation.
            if self._group is not None:
                self._group.release_slot()
            return
        group, self._group = self._group, None
        self.result = None
        if group is not None:
            group.remaining -= 1
            if group.remaining == 0:
                try:
                    group.owner.close()
                    group.owner = None
                    if group.device_budget is not None:
                        await group.device_budget.settle()
                finally:
                    group.release_slot()


class DecodeCoordinator:
    def __init__(self, *, budget, max_members=8, wait_seconds=0.0,
                 max_packed_kv_bytes=64 * 1024**2, workspace_bytes=16 * 1024**2,
                 synchronize=lambda: None, device_policy=None, allow_cuda=False, max_pending_tokens=1, bypass_singletons=False, cache_layout='dynamic'):
        if type(max_members) is not int or max_members < 1:
            raise ValueError('max_members must be positive')
        if not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= .01:
            raise ValueError('collection wait must be between zero and 10 ms')
        self.budget, self.max_members = budget, max_members
        self.wait_seconds = wait_seconds
        self.max_packed_kv_bytes = max_packed_kv_bytes
        self.workspace_bytes = workspace_bytes
        self.synchronize = synchronize
        self.device_policy, self.allow_cuda = device_policy, allow_cuda
        self.max_pending_tokens = max_pending_tokens
        if cache_layout not in ('dynamic', 'reserved'):
            raise ValueError('public cohorts support dynamic or reserved KV')
        self.cache_layout = cache_layout
        self.bypass_singletons = bypass_singletons
        self._working_slot = asyncio.Lock()
        self._pending = {}
        self.batch_sizes = []

    async def submit(self, *, hold, model, cache, fingerprint, inputs, steps,
                     tenant_id, qos_class):
        hold.check()
        if hold.state != 'started':
            raise ValueError('cohort requires the existing STARTED QoS grant')
        snapshot = DecodeMember(hold.lease.session_id, hold.epoch,
                                inputs['input_ids'], inputs['past_key_values'])
        _, final_bytes = _validate(model, (snapshot,), steps, self.max_packed_kv_bytes, allow_cuda=self.allow_cuda, max_pending_tokens=self.max_pending_tokens)
        projection = (inputs.get('_generation_params') or {}).get('generation_projection', 'full')
        # Model identity and placement token prevent crossing replacement models.
        key = (id(hold.manager), id(cache), id(model),
               id(getattr(model, '_djinn_placement_identity', None)),
               fingerprint, tenant_id, qos_class, steps,
               snapshot.past_key_values[0][0].shape,
               snapshot.past_key_values[0][0].dtype, snapshot.pending_token.shape[1], projection)
        # Charge existing inputs for the duration of collection/execution. Host
        # budget commit deduplicates backing already charged by another owner.
        tensors = [snapshot.pending_token] + [t for pair in snapshot.past_key_values for t in pair]
        input_lease = self.budget.retain('decode_cohort', 'borrowed_input',
                                         [t for t in tensors if t.device.type == 'cpu'])
        group = self._pending.get(key)
        if group is not None and (len(group.members) + 1) * final_bytes > self.max_packed_kv_bytes:
            self._dispatch(group)
            group = None
        loop = asyncio.get_running_loop()
        if group is None:
            group = _Group(key, model, cache, fingerprint, steps, loop.create_future(),
                           collect_until=time.monotonic() + self.wait_seconds)
            self._pending[key] = group
        member = _Member(hold, snapshot)
        group.members.append(member)
        if group.timer is not None:
            group.timer.cancel()
        # Do not reset the oldest member's window when a new member arrives.
        due = min(group.collect_until, *(m.hold.deadline_monotonic for m in group.members))
        group.timer = loop.call_later(max(0, due - time.monotonic()), self._dispatch, group)
        if len(group.members) >= self.max_members:
            self._dispatch(group)
        cancelled = None
        output = None
        transferred = False
        try:
            while not group.done.done():
                try:
                    await asyncio.shield(group.done)
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    if group.task is None:
                        group.members.remove(member)
                        if not group.members:
                            group.timer.cancel()
                            self._pending.pop(key, None)
                        raise
                    # Never abandon issued work or cancel the shared task before
                    # its finally starts. The next operation sees revocation.
                    hold.manager.revoke_request_hold(hold, reason='cohort_member_cancelled')
                    group.abort.set()
            error = group.done.result()
            if group.owner is not None:
                index = group.members.index(member)
                output = MemberOutput(group, group.owner.result.members[index])
            if cancelled is not None:
                raise cancelled
            hold.check()
            if error is not None:
                raise CohortAborted(f'fixed decode cohort aborted: {error}') from error
            transferred = True
            return output
        finally:
            from djinn.server.completion_safe_launch import quarantine_if_completion_unknown
            if not quarantine_if_completion_unknown(input_lease):
                input_lease.release()
            if output is not None and not transferred:
                from djinn.server.completion_safe_launch import await_uninterruptibly
                await await_uninterruptibly(output.close())

    def _dispatch(self, group):
        if group.task is not None or not group.members:
            return
        if self._pending.get(group.key) is group:
            del self._pending[group.key]
        group.timer.cancel()
        # A fresh context prevents one member's request ContextVars from making
        # this shared operation appear owned solely by that member.
        import contextvars
        group.task = asyncio.create_task(self._execute(group), context=contextvars.Context())

    async def _acquire_working_slot(self, group):
        # Bound packed/growing caches independently of request concurrency.
        # This is allocation backpressure, not a second QoS/request admission.
        from djinn.server.completion_safe_launch import await_uninterruptibly
        acquisition = asyncio.create_task(self._working_slot.acquire())
        aborted = asyncio.create_task(group.abort.wait())
        transferred = False
        try:
            await asyncio.wait({acquisition, aborted}, return_when=asyncio.FIRST_COMPLETED)
            if group.abort.is_set():
                raise CohortAborted('member revoked while waiting for cohort workspace')
            acquisition.result()
            for member in group.members:
                member.hold.check()
            transferred = True
        finally:
            acquisition.cancel()
            aborted.cancel()
            try:
                results = await await_uninterruptibly(asyncio.gather(acquisition, aborted, return_exceptions=True))
            except BaseException:
                # Cancellation during cleanup happens before the outer caller
                # can own the slot. Do not strand a successfully acquired lock.
                if (acquisition.done() and not acquisition.cancelled()
                        and acquisition.exception() is None and acquisition.result() is True):
                    self._working_slot.release()
                raise
            if not transferred and results[0] is True:
                self._working_slot.release()

    async def _execute(self, group):
        error = None
        try:
            if self.bypass_singletons and len(group.members) == 1:
                # The parent still owns its STARTED grant and takes the normal
                # executor route without packing/detaching an unbatched cache.
                return
            await self._acquire_working_slot(group)
            group.slot = self._working_slot
            requests = [CohortRequest(m.hold.lease.session_id, m.hold.epoch,
                         m.hold.request_id, m.hold.deadline_monotonic,
                         lambda m=m: m.snapshot) for m in group.members]
            self.batch_sizes.append(len(requests))
            # Bounded observability; no per-request history retained forever.
            del self.batch_sizes[:-128]
            budget = self.budget
            device = next(group.model.parameters()).device
            if device.type == 'cuda':
                if not self.allow_cuda or self.device_policy is None:
                    raise ValueError('CUDA cohort requires tenant device admission')
                from djinn.server.cohort_device_budget import CohortDeviceBudget
                members = tuple(m.snapshot for m in group.members)
                _, final_kv = _validate(group.model, members, group.steps,
                    self.max_packed_kv_bytes, allow_cuda=True, max_pending_tokens=self.max_pending_tokens)
                tokens = len(members) * group.steps * 8
                logits = len(members) * group.model.config.vocab_size * 4
                workspace = self.workspace_bytes + logits * (members[0].pending_token.shape[1] - 1)
                capacity = 3 * (final_kv + tokens + logits) + workspace
                group.device_budget = CohortDeviceBudget(self.device_policy,
                    group.key[5], device, capacity)
                group.device_budget.requirements = {
                    # Packing allocates one packed cache. Lifetime quota above
                    # still covers working plus detached results; charging all
                    # three caches again to physical free memory at every pack
                    # falsely refuses concurrently collected bounded groups.
                    'pack': final_kv + tokens + workspace + (
                        final_kv // (2 * group.model.config.num_hidden_layers)
                        if self.cache_layout == 'reserved' else 0),
                    'decode': (0 if self.cache_layout == 'reserved' else final_kv) + 2 * logits + workspace,
                    'detach': final_kv + tokens + logits}
                budget = await group.device_budget.admit()
            group.owner = await execute_owned_cohort(group.members[0].hold.manager,
                group.cache, group.model, group.fingerprint, requests,
                budget=budget, steps=group.steps,
                max_packed_kv_bytes=self.max_packed_kv_bytes,
                workspace_bytes=self.workspace_bytes, synchronize=self.synchronize,
                admitted_holds=[m.hold for m in group.members], allow_cuda=self.allow_cuda, max_pending_tokens=self.max_pending_tokens,
                projection=group.key[-1], cache_layout=self.cache_layout)
            group.remaining = len(group.members)
        except BaseException as exc:
            error = exc
        finally:
            # Result carries an error as data, so unobserved Future exceptions
            # cannot hide an orphaned group. Each public parent owns its outcome.
            try:
                if group.device_budget is not None:
                    from djinn.server.completion_safe_launch import await_uninterruptibly
                    await await_uninterruptibly(group.device_budget.settle())
            except BaseException as exc:
                error = exc
            if group.owner is None:
                group.release_slot()
            group.done.set_result(error)
