"""Per-step retry and incremental evidence helper for a future pilot.

This module creates no worker and makes no CUDA calls. It accepts an already
connected ModelStepClient; the caller owns lifecycle, admission and safety.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import time

import torch


class StepFailure(RuntimeError):
    def __init__(self, reason, *, code=None, effect=None, pending=False):
        super().__init__(reason)
        self.reason, self.code, self.effect, self.pending = reason, code, effect, pending


def _input_snapshot(input_ids):
    if (not torch.is_tensor(input_ids) or input_ids.device.type != 'cpu'
            or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] <= 0
            or input_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError('pilot requires nonempty batch-one CPU integer token IDs')
    frozen = input_ids.detach().clone().contiguous()
    hasher = hashlib.sha256()
    hasher.update(f'{frozen.dtype}:{tuple(frozen.shape)}:'.encode())
    hasher.update(frozen.numpy().tobytes())
    return frozen, hasher.hexdigest()


def _effect(metrics):
    if not isinstance(metrics, dict):
        return None
    outcome = metrics.get('model_step')
    return outcome.get('effect') if isinstance(outcome, dict) else None


async def run_model_step(client, session, fingerprint, input_ids, phase, turn, record, *,
                         call_index, sleep=asyncio.sleep, max_attempts=64, retry_budget_s=60.0):
    """Execute one exact step and stream each attempt, including failures.

    A typed uncommitted capacity refusal permits resending the private token
    snapshot. A transport exception with a pending client request permits only
    ``client.retry()``. A committed error or an inconsistent outcome stops.
    """
    if (not isinstance(session, str) or not session or not isinstance(fingerprint, str)
            or not fingerprint or phase not in ('prefill', 'decode')
            or type(turn) is not int or turn < 0 or type(call_index) is not int or call_index < 0
            or type(max_attempts) is not int or max_attempts <= 0
            or type(retry_budget_s) not in (int, float) or not math.isfinite(retry_budget_s)
            or retry_budget_s <= 0):
        raise ValueError('invalid step, retry budget, or identity')
    if client.has_pending_step:
        raise StepFailure('preexisting_pending_step', pending=True)
    frozen, digest = _input_snapshot(input_ids)
    started = time.monotonic_ns()
    deadline = started + int(retry_budget_s * 1_000_000_000)
    retry_pending, typed_refusals, delay = False, 0, 0.5
    for index in range(max_attempts):
        attempt_start = time.monotonic_ns()
        send_mode = 'retry' if retry_pending else 'execute'
        remaining = (deadline - attempt_start) / 1_000_000_000
        if remaining <= 0:
            raise StepFailure('retry_deadline', pending=bool(client.has_pending_step))
        try:
            if retry_pending:
                operation = client.retry()
            else:
                operation = client.execute(
                    fingerprint, {'input_ids': frozen}, phase=phase,
                    options={'logits_reduction': 'last_token'})
            # Cancel and join the local transport at the deadline. The client
            # keeps an unresolved pending payload; no new step may be sent.
            output, metrics = await asyncio.wait_for(operation, timeout=remaining)
        except BaseException as error:
            finished = time.monotonic_ns()
            code, effect = getattr(error, 'code', None), _effect(getattr(error, 'metrics', None))
            pending = bool(client.has_pending_step)
            record({'kind': 'step_attempt', 'session': session, 'turn': turn, 'phase': phase,
                    'call_index': call_index, 'send_mode': send_mode,
                    'input_digest': digest,
                    'attempt': index + 1, 'start_ns': attempt_start, 'end_ns': finished,
                    'status': 'error', 'code': code, 'effect': effect,
                    'pending': pending, 'error': f'{type(error).__name__}: {error}'})
            if not isinstance(error, Exception):
                raise
            if isinstance(error, asyncio.TimeoutError) and finished >= deadline:
                raise StepFailure('retry_deadline', code=code, effect=effect, pending=pending) from error
            if effect == 'committed':
                raise StepFailure('committed_error', code=code, effect=effect, pending=pending) from error
            if code == 'RESOURCE_EXHAUSTED' and effect == 'not_committed' and not pending:
                retry_pending = False
                typed_refusals += 1
            # The owned TCP receiver raises EOFError for a truncated header or
            # body. Its outcome is unknown, so only replay the exact pending
            # request; never send a fresh semantic step on this path.
            elif (effect is None and pending
                  and isinstance(error, (OSError, EOFError, asyncio.TimeoutError))):
                retry_pending = True
            else:
                raise StepFailure('unretryable_or_inconsistent', code=code,
                                  effect=effect, pending=pending) from error
            if index + 1 == max_attempts:
                raise StepFailure('retry_limit', code=code, effect=effect, pending=pending) from error
            remaining = (deadline - time.monotonic_ns()) / 1_000_000_000
            if remaining <= 0:
                raise StepFailure('retry_deadline', code=code, effect=effect, pending=pending) from error
            await sleep(min(delay, remaining))
            if time.monotonic_ns() >= deadline:
                raise StepFailure('retry_deadline', code=code, effect=effect, pending=pending) from error
            delay = min(4.0, delay * 2)
            continue
        effect, pending = _effect(metrics), bool(client.has_pending_step)
        finished = time.monotonic_ns()
        status = 'ok' if effect == 'committed' and not pending else 'error'
        record({'kind': 'step_attempt', 'session': session, 'turn': turn, 'phase': phase,
                'call_index': call_index, 'send_mode': send_mode,
                'input_digest': digest,
                'attempt': index + 1, 'start_ns': attempt_start, 'end_ns': finished,
                'status': status, 'code': None, 'effect': effect, 'pending': pending})
        if status != 'ok':
            raise StepFailure('inconsistent_success', effect=effect, pending=pending)
        return {'output': output, 'metrics': metrics, 'input_digest': digest,
                'typed_refusals': typed_refusals, 'start_ns': started, 'end_ns': finished}
    raise AssertionError('retry loop terminated unexpectedly')
