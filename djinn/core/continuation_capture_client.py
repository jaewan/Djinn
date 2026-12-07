"""Same-worker stop-and-wait client for replayable continuation captures."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

from .model_execution_serializer import ModelExecutionSerializer
from .secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType


class ContinuationCaptureError(RuntimeError):
    def __init__(self, message, *, code=None, metrics=None):
        self.code = code
        self.metrics = metrics or {}
        super().__init__(message)


@dataclass
class _PendingCapture:
    sequence: int
    base_version: int
    payload: bytes
    cut: int
    role: str
    handle_only: bool
    unavailable_outcome: Optional[dict] = None


class ContinuationCaptureClient:
    """A single in-flight capture; retry always sends the original bytes.

    This client does not replay arbitrary model calls or recover a worker
    restart. Its session must remain live while its checkpoint handles are used.
    """

    def __init__(self, coordinator, session_id, epoch, worker_epoch, *, worker_id=None):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError('session_id is required')
        try:
            if len(session_id.encode('utf-8')) > 256:
                raise ValueError('session_id exceeds the capture protocol bound')
        except UnicodeEncodeError as exc:
            raise ValueError('session_id must be valid UTF-8') from exc
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a non-negative integer')
        if not isinstance(worker_epoch, str) or not worker_epoch:
            raise ValueError('worker_epoch is required')
        self.coordinator, self.session_id, self.epoch = coordinator, session_id, epoch
        self.worker_epoch, self.worker_id = worker_epoch, worker_id
        self.sequence, self.version = 1, 0
        self._pending: Optional[_PendingCapture] = None
        self._lock = asyncio.Lock()

    @classmethod
    async def connect(cls, coordinator, session_id, epoch, *, worker_id=None):
        capabilities = await coordinator._query_remote_capabilities(worker_id)
        profile = capabilities.get('deployment_profile') or {}
        continuation = profile.get('continuation') or {}
        if (continuation.get('capture_attempt') or {}).get('schema') != 'djinn.capture-attempt/1':
            raise ContinuationCaptureError('worker does not advertise replayable capture')
        return cls(coordinator, session_id, epoch, capabilities.get('worker_process_epoch'),
                   worker_id=worker_id)

    @property
    def has_pending_capture(self):
        return self._pending is not None

    async def capture(self, fingerprint, inputs, *, cut, role, handle_only=False,
                      options=None, profile_id=None, qos_class=None, deadline_ms=None):
        from ..frontend.core.response_contract import refuse_bitwise_for
        refuse_bitwise_for("continuation captures")
        async with self._lock:
            if self._pending is not None:
                raise ContinuationCaptureError('an earlier capture is unresolved; retry or acknowledge its outcome')
            if type(cut) is not int or cut < 0 or role not in {'donor', 'recipient'}:
                raise ValueError('capture requires a non-negative cut and explicit role')
            if type(handle_only) is not bool or (handle_only and role != 'donor'):
                raise ValueError('handle-only output is supported only for donors')
            metadata = dict(options or {})
            reserved = {'session_id', 'epoch', 'execution_phase', 'session_prompt', 'continuation',
                        'model_step', 'capture_attempt', 'async_mode', 'execution_id', '_worker_id'}
            if reserved.intersection(metadata):
                raise ValueError('options may not override capture authority fields')
            continuation = {'schema':'recipient-continuation/1', 'op':'capture', 'cut':cut, 'role':role}
            if handle_only:
                continuation['output'] = 'handle_only'
            metadata.update(session_id=self.session_id, epoch=self.epoch, execution_phase='generic',
                continuation=continuation, capture_attempt={
                    'schema':'djinn.capture-attempt/1', 'worker_epoch':self.worker_epoch,
                    'sequence':self.sequence, 'base_version':self.version,
                    'acknowledged':self.sequence-1})
            endpoint = self.coordinator.workers.resolve(self.worker_id)
            if len(self.coordinator.workers.endpoints()) > 1 or endpoint.worker_id != 'default':
                metadata['_worker_id'] = endpoint.worker_id
            payload = ModelExecutionSerializer.serialize_execute_request(
                fingerprint, inputs, profile_id=profile_id, qos_class=qos_class,
                deadline_ms=deadline_ms, extra_metadata=metadata)
            self._pending = _PendingCapture(self.sequence, self.version, payload, cut, role, handle_only)
            return await self._send_pending()

    async def retry(self):
        async with self._lock:
            if self._pending is None:
                raise ContinuationCaptureError('there is no unresolved capture to retry')
            return await self._send_pending()

    async def acknowledge_unavailable(self):
        """Accept a committed but unavailable handle; it remains session-owned."""
        async with self._lock:
            pending = self._pending
            if pending is None or pending.unavailable_outcome is None:
                raise ContinuationCaptureError('there is no confirmed unavailable capture to acknowledge')
            self.version = pending.unavailable_outcome['version']
            self.sequence = pending.sequence + 1
            self._pending = None

    async def _send_pending(self):
        pending = self._pending
        address = self.coordinator._address_for(self.worker_id)
        from .coordinator import _configured_execution_budget
        kind, body = await self.coordinator._send_tcp_request(
            address, MessageType.EXECUTE_MODEL, pending.payload,
            execution_timeout=_configured_execution_budget())
        if kind == MessageType.ERROR:
            error = SecureSerializer.deserialize_response(body)
            raise ContinuationCaptureError(error.get('message', 'transport error'), code=error.get('code'))
        if kind != MessageType.EXECUTE_MODEL:
            raise ContinuationCaptureError('unexpected worker response type')
        from djinn.wire.owned_response import OwnedModelResponse
        if isinstance(body, OwnedModelResponse):
            result, metrics, status, message = body.result, body.metrics, body.status, body.message
        else:
            result, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(body)
        if metrics is not None and not isinstance(metrics, dict):
            raise ContinuationCaptureError('worker returned malformed capture metrics')
        metrics = metrics or {}
        outcome = metrics.get('capture_attempt')
        code = metrics.get('error_code')
        if not isinstance(outcome, dict):
            raise ContinuationCaptureError(message or 'capture outcome is unknown', code=code, metrics=metrics)
        expected = (self.worker_epoch, pending.sequence, pending.base_version)
        observed = (outcome.get('worker_epoch'), outcome.get('sequence'), outcome.get('base_version'))
        effect, version = outcome.get('effect'), outcome.get('version')
        if (observed != expected or effect not in {'committed', 'not_committed'}
                or type(version) is not int or version != pending.base_version + (effect == 'committed')):
            raise ContinuationCaptureError('worker returned an inconsistent capture outcome', metrics=metrics)
        if status == 'success':
            continuation = metrics.get('continuation')
            handle = continuation.get('handle') if isinstance(continuation, dict) else None
            if (not isinstance(continuation, dict) or not isinstance(handle, dict)
                    or effect != 'committed' or continuation.get('op') != 'capture'
                    or continuation.get('cut') != pending.cut or continuation.get('role') != pending.role
                    or handle.get('schema') != 'recipient-continuation/1'
                    or not isinstance(handle.get('id'), str) or not handle['id']
                    or (pending.handle_only and result is not None)):
                raise ContinuationCaptureError('worker returned an inconsistent capture result', metrics=metrics)
            self.version, self.sequence = version, pending.sequence + 1
            self._pending = None
            return result, metrics
        if effect == 'not_committed':
            self.sequence = pending.sequence + 1
            self._pending = None
        else:
            pending.unavailable_outcome = dict(outcome)
        raise ContinuationCaptureError(message or 'capture failed', code=code, metrics=metrics)
