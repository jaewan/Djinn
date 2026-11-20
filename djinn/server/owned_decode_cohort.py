"""Cohort ownership for direct callers and the opt-in public QoS adapter.

Uses the real session manager, model placement lease, host budget and
completion-safe launcher. Opt-in CUDA requires a separate prepaid device budget
and device-completion joins. A supplied synchronizer is a CPU fault-injection seam.
Existing QoS callers may lend already-started holds; the caller then retains
release and terminal-publication responsibility. GPU admission remains separate.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable

from djinn.server.completion_safe_launch import (
    assert_gpu_completion_known, quarantine_if_completion_unknown, run_completion_safe,
)
from djinn.server.gpu_serialization import gpu_execution_guard
from .decode_cohort import DecodeMember, _validate, decode_cohort


@dataclass(frozen=True)
class CohortRequest:
    session_id: str
    epoch: int
    request_id: str
    deadline_monotonic: float
    # Read existing owned CPU storage only; no model execution or new allocation.
    snapshot: Callable[[], DecodeMember]


class OwnedCohortResult:
    """Explicit output owner. Drop all borrowed payload references before close.

    The host lease survives return from execute_owned_cohort. This object is an
    internal adapter, not an independently serializable public response.
    """
    def __init__(self, result, lease):
        self.result = result
        self._lease = lease

    def close(self):
        self.result = None
        if self._lease is not None:
            self._lease.release()
            self._lease = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


async def execute_owned_cohort(manager, model_cache, model, fingerprint, requests,
                               *, budget, steps, max_packed_kv_bytes,
                               workspace_bytes, synchronize=lambda: None,
                               cache_layout='dynamic', admitted_holds=None, allow_cuda=False, max_pending_tokens=1, projection='full'):
    """Own a homogeneous cohort from admission through detached publication.

    All input storages must already be charged to their session owner. Reserve
    additional packed/growing KV, generated-token/logit buffers, detached output
    and caller-declared workspace BEFORE packing. Workspace is a declared
    estimate, not proof of a process RSS bound. An underestimated output lease
    fails at commit; no output is then published.
    """
    assert_gpu_completion_known()
    requests = tuple(requests)
    if not requests or len({r.session_id for r in requests}) != len(requests):
        raise ValueError('cohort requires distinct nonempty members')
    if type(workspace_bytes) is not int or workspace_bytes <= 0:
        raise ValueError('positive declared workspace_bytes required')
    if cache_layout not in ('dynamic', 'static', 'reserved'):
        raise ValueError('cache_layout must be dynamic, static or reserved')
    external_holds = admitted_holds is not None
    holds, members = [], ()
    placement = ExitStack()
    temporary = retained = None
    transferred = False
    try:
        # No awaits between admissions: rollback partial admission on failure.
        if external_holds:
            holds = list(admitted_holds)
            if len(holds) != len(requests):
                raise ValueError('one admitted hold per cohort member required')
            for request, hold in zip(requests, holds):
                if (hold.manager is not manager or hold.state != 'started'
                        or (hold.lease.session_id, hold.epoch, hold.request_id,
                            hold.deadline_monotonic) !=
                           (request.session_id, request.epoch, request.request_id,
                            request.deadline_monotonic)):
                    raise ValueError('cohort must reuse the exact started request hold')
                hold.check()
        else:
            for request in requests:
                holds.append(manager.admit_request(request.session_id, request.epoch,
                             request.request_id, request.deadline_monotonic))
        async with gpu_execution_guard(phase='cohort_prepare'):
            placement.enter_context(model_cache.placement_lease(
                fingerprint, expected_model=model))
            for hold in holds:
                hold.grant_started()
            members = tuple(request.snapshot() for request in requests)
            for request, member in zip(requests, members):
                if (request.session_id, request.epoch) != (member.session_id, member.epoch):
                    raise ValueError('snapshot incarnation does not match request')
            _, final_kv = _validate(model, members, steps, max_packed_kv_bytes, allow_cuda=allow_cuda, max_pending_tokens=max_pending_tokens)
            n = len(members)
            token_bytes = n * steps * 8
            # The pinned Qwen2 forward casts logits to float32 even when its
            # weights/KV are fp16 or bf16. Charge the actual output contract.
            logits_bytes = n * model.config.vocab_size * 4
            prefix_workspace = logits_bytes * (members[0].pending_token.shape[1] - 1)
            workspace_bytes += prefix_workspace
            temporary = budget.reserve('decode_cohort', 'working',
                2 * final_kv + 2 * token_bytes + 2 * logits_bytes + workspace_bytes
                + ((steps + members[0].pending_token.shape[1] - 1) * 8
                   if cache_layout == 'static' else 0))
            retained = budget.reserve('decode_cohort', 'retained_output',
                                      final_kv + token_bytes + logits_bytes)

        holds_by_member = {(hold.lease.session_id, hold.epoch): hold for hold in holds}
        def check(member):
            # decode_cohort visits every member already. Rechecking the whole
            # group per member made each step perform N squared lock/checks.
            selected = holds if member is None else (
                holds_by_member[(member.session_id, member.epoch)],)
            for hold in selected:
                hold.check()
            return False

        async def run_operation(phase, launch):
            # The actual cohort task owns the guard here. Keep placement,
            # requests and both memory reservations through the terminal join.
            device = next(model.parameters()).device
            if device.type == 'cuda':
                from .gpu_reservation import get_gpu_reservation_controller
                if not allow_cuda or getattr(budget, 'device', None) != device:
                    raise ValueError('CUDA cohort requires a matching device budget')
                with get_gpu_reservation_controller().reservation(
                        phase='cohort_' + phase, required_bytes=budget.requirements[phase],
                        device=device.index):
                    import torch
                    return await run_completion_safe(launch,
                        lambda: torch.cuda.synchronize(device), cuda_device=device)
            return await run_completion_safe(launch, synchronize)

        result = await decode_cohort(model, members, steps=steps,
            max_packed_kv_bytes=max_packed_kv_bytes, revoked=check,
            cache_layout=cache_layout, _operation_runner=run_operation, allow_cuda=allow_cuda,
            max_pending_tokens=max_pending_tokens, projection=projection)
        tensors = [tensor for member in result.members
                   for pair in member.past_key_values for tensor in pair]
        tensors += [tensor for member in result.members
                    for tensor in (member.generated_ids, member.final_logits)]
        retained.commit(tensors)
        # One linearization point for the cohort: a monitor/close cannot slip
        # between member checks and successful ownership transfer.
        with manager.lock:
            check(None)
            owner = OwnedCohortResult(result, retained)
            transferred = True
        return owner
    finally:
        owners = (holds, members, placement, temporary, retained)
        if not quarantine_if_completion_unknown(owners):
            # Attempt every independent release even if one accounting owner
            # raises; ExitStack preserves the exception chain.
            try:
                with ExitStack() as cleanup:
                    if not external_holds:
                        for hold in holds:
                            cleanup.callback(hold.release)
                    if retained is not None and not transferred:
                        cleanup.callback(retained.release)
                    if temporary is not None:
                        cleanup.callback(temporary.release)
                    cleanup.callback(placement.close)
            except BaseException:
                # Cleanup failure overrides the pending return. Nobody will
                # receive the candidate owner, so undo that output transfer.
                if transferred:
                    owner.close()
                raise
