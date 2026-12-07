"""Explicit stop-and-wait client for the bounded semantic model-step route.

The serialized request stays client-owned until a complete reply is observed.
On a transport exception, ``retry`` resends the exact bytes and no other step
can start. This is a same-worker protocol; it does not recover a lost worker.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

from .model_execution_serializer import ModelExecutionSerializer
from .secure_serializer import SecureSerializer
from .choice_read import READ_SCHEMA, patch_handles, token_ids
from djinn.wire.transport.protocol import MessageType


class ModelStepClientError(RuntimeError):
    def __init__(self, message: str, *, code: Optional[str] = None, metrics=None):
        self.code = code
        self.metrics = metrics or {}
        super().__init__(message)


@dataclass
class _PendingStep:
    sequence: int
    base_version: int
    payload: bytes
    requested_reduction: Optional[str] = None
    version_only: bool = False
    requested_exactness: Optional[str] = None
    unavailable_outcome: Optional[dict] = None


@dataclass
class _PendingRead:
    version: int
    payload: bytes
    choices: Optional[list[int]]
    patches: tuple = ()


class ModelStepClient:
    def __init__(self, coordinator, session_id: str, epoch: int,
                 worker_epoch: str, *, worker_id: Optional[str] = None):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError('session_id is required')
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a non-negative integer')
        if not isinstance(worker_epoch, str) or not worker_epoch:
            raise ValueError('worker_epoch is required')
        self.coordinator = coordinator
        self.session_id = session_id
        self.epoch = epoch
        self.worker_epoch = worker_epoch
        self.worker_id = worker_id
        self.sequence = 1
        self.version = 0
        self._pending: Optional[_PendingStep | _PendingRead] = None
        self._lock = asyncio.Lock()
        self._read_supported = None
        self._version_only_supported = None
        self._capture_preparation_supported = False

    @classmethod
    async def connect(cls, coordinator, session_id: str, epoch: int,
                      *, worker_id: Optional[str] = None):
        capabilities = await coordinator._query_remote_capabilities(worker_id)
        profile = capabilities.get('deployment_profile') or {}
        if (profile.get('model_step') or {}).get('schema') != 'djinn.model-step/1':
            raise ModelStepClientError('worker does not advertise the model-step contract')
        client = cls(coordinator, session_id, epoch, capabilities.get('worker_process_epoch'),
                     worker_id=worker_id)
        client._read_supported = (profile.get('exact_version_read') or {}).get('schema') == READ_SCHEMA
        client._capture_preparation_supported = profile.get('capture_preparation') == 'djinn.capture-preparation/1'
        client._version_only_supported = ((profile.get('model_step') or {}).get('committed_open_receipt')
                                          == 'djinn.model-step-version-only/1')
        return client

    @property
    def has_pending_step(self):
        return self._pending is not None

    @property
    def pending_reduction(self):
        return self._pending.requested_reduction if isinstance(self._pending, _PendingStep) else None

    async def execute(self, fingerprint: str, inputs: dict, *,
                      phase: str, prompt_mode: str = 'delta', options=None,
                      profile_id=None, qos_class=None, deadline_ms=None, version_only=False,
                      prepare_capture=False):
        async with self._lock:
            if self._pending is not None:
                raise ModelStepClientError('an earlier step is unresolved; retry or explicitly acknowledge its outcome')
            if phase not in {'prefill', 'decode', 'llm_prefill', 'llm_decode'}:
                raise ValueError('a supported semantic KV phase is required')
            if prompt_mode not in {'delta', 'full'}:
                raise ValueError('prompt_mode must be delta or full')
            metadata = dict(options or {})
            if 'prepare_capture' in metadata:
                raise ValueError('use the prepare_capture argument on a prefix opening')
            if type(prepare_capture) is not bool:
                raise ValueError('prepare_capture must be boolean')
            if prepare_capture:
                if (not self._capture_preparation_supported or self.version != 0
                        or phase not in {'prefill', 'llm_prefill'}):
                    raise ValueError('capture preparation requires a negotiated prefix opening')
                metadata['prepare_capture'] = True
            reserved = {'session_id', 'epoch', 'session_prompt', 'execution_phase',
                        'model_step', 'capture_attempt', 'async_mode', 'execution_id', '_worker_id',
                        'kv_probe', 'kv_read', 'model_step_receipt'}
            if reserved.intersection(metadata):
                raise ValueError('options may not override model-step authority fields')
            if type(version_only) is not bool:
                raise ValueError('version_only must be boolean')
            if version_only:
                if self._version_only_supported is False:
                    raise ModelStepClientError('worker does not advertise version-only open receipts')
                if (self.version != 0 or phase not in {'prefill', 'llm_prefill'}
                        or prompt_mode != 'delta' or set(inputs) != {'input_ids'}
                        or metadata.get('logits_reduction') != 'last_token'
                        or any(metadata.get(key) for key in ('choice_ids', 'session_finalize', 'stage',
                            'stage_options', 'continuation', 'activation_directives',
                            'patch_grid', 'use_generate'))):
                    raise ValueError('version-only receipt requires a clean committed opening')
                metadata['model_step_receipt'] = 'version_only'
            if 'choice_ids' in metadata:
                metadata['choice_ids'] = token_ids(metadata['choice_ids'])
                if (phase not in {'prefill', 'llm_prefill'} or prompt_mode != 'delta'
                        or metadata.get('logits_reduction') != 'last_token'
                        or set(inputs) != {'input_ids'}
                        or any(metadata.get(key) for key in ('session_finalize', 'stage',
                            'stage_options', 'continuation', 'activation_directives',
                            'patch_grid', 'use_generate'))):
                    raise ValueError('choice selection requires a delta prefill with last-token logits')
            metadata.update(session_id=self.session_id, epoch=self.epoch,
                            session_prompt=prompt_mode, execution_phase=phase,
                            model_step={'worker_epoch': self.worker_epoch,
                                        'sequence': self.sequence,
                                        'base_version': self.version,
                                        'acknowledged': self.sequence - 1})
            self._route_metadata(metadata)
            payload = ModelExecutionSerializer.serialize_execute_request(
                fingerprint, inputs, profile_id=profile_id, qos_class=qos_class,
                deadline_ms=deadline_ms, extra_metadata=metadata)
            self._pending = _PendingStep(self.sequence, self.version, payload,
                                         metadata.get('logits_reduction'), version_only,
                                         requested_exactness=metadata.get('exactness'))
            return await self._send_pending()

    def _route_metadata(self, metadata):
        endpoint = self.coordinator.workers.resolve(self.worker_id)
        if len(self.coordinator.workers.endpoints()) > 1 or endpoint.worker_id != 'default':
            metadata['_worker_id'] = endpoint.worker_id

    async def read_choice(self, fingerprint: str, expected_version: int, suffix_ids, choice_ids,
                          *, deadline_ms=None):
        """Return ``(token_id, metrics)`` with the exact version in ``metrics['kv_read']``."""
        return await self._read(fingerprint, expected_version, suffix_ids,
                                token_ids(choice_ids), deadline_ms)

    async def read_logits(self, fingerprint: str, expected_version: int, suffix_ids, *, deadline_ms=None,
                          patches=None):
        """Read the last vocabulary row at this KV version, optionally applying exact stored activations."""
        return await self._read(fingerprint, expected_version, suffix_ids, None, deadline_ms, patches)

    async def _read(self, fingerprint, version, suffix_ids, choices, deadline_ms, patches=None):
        import torch

        if type(version) is not int or version < 1:
            raise ValueError('expected_version must be a positive integer')
        ids = token_ids(suffix_ids)
        async with self._lock:
            if self._read_supported is False:
                raise ModelStepClientError('worker does not advertise exact-version reads')
            if self._pending is not None:
                raise ModelStepClientError('an earlier request is unresolved; retry it first')
            metadata = dict(session_id=self.session_id, epoch=self.epoch, session_prompt='delta',
                            execution_phase='prefill', logits_reduction='last_token', kv_probe=True,
                            kv_read=dict(worker_epoch=self.worker_epoch, version=version))
            if choices is not None:
                metadata['choice_ids'] = choices
            expected = ()
            if patches is not None:
                directives = {'patch': patches}
                if patch_handles(directives, self.session_id) is None:
                    raise ValueError('patches must name exact stored versions in this session')
                metadata['activation_directives'] = directives
                expected = tuple(sorted((p['state_id'], p['expected_version']) for p in patches))
            self._route_metadata(metadata)
            payload = ModelExecutionSerializer.serialize_execute_request(
                fingerprint, {'input_ids': torch.tensor([ids], dtype=torch.int64)},
                deadline_ms=deadline_ms, extra_metadata=metadata)
            self._pending = _PendingRead(version, payload, choices, expected)
            return await self._send_pending()

    async def retry(self):
        async with self._lock:
            if self._pending is None:
                raise ModelStepClientError('there is no unresolved step to retry')
            return await self._send_pending()

    async def acknowledge_unavailable(self):
        """Continue after explicitly accepting a committed missing output."""
        async with self._lock:
            pending = self._pending
            if not isinstance(pending, _PendingStep) or pending.unavailable_outcome is None:
                raise ModelStepClientError('there is no confirmed unavailable output to acknowledge')
            self.version = pending.unavailable_outcome['version']
            self.sequence = pending.sequence + 1
            self._pending = None

    def _state_of_this_session(self, state):
        """The ``model_step_state`` of a refusal, if it is about this session
        incarnation on this worker; otherwise None."""
        if not isinstance(state, dict):
            return None
        sequence, version = state.get('sequence'), state.get('version')
        if (state.get('worker_epoch') != self.worker_epoch or state.get('session_id') != self.session_id
                or state.get('session_epoch') != self.epoch
                or type(sequence) is not int or type(version) is not int or sequence < 0 or version < 0):
            return None
        return state

    def adopt_session_state(self, state: dict) -> None:
        """Continue from the session's current version (``model_step_state`` in
        a refusal's metrics), e.g. after another writer advanced it.

        Adopting accepts history this client did not write, so it is never
        automatic. It is refused while this client's own step is unresolved,
        for another session, incarnation or worker, and if it would move the
        attempt sequence backwards.
        """
        if self._pending is not None:
            raise ModelStepClientError('an earlier step is unresolved; retry or explicitly acknowledge its outcome')
        state = self._state_of_this_session(state)
        if state is None:
            raise ValueError('model_step_state is not about this session incarnation')
        if state['sequence'] + 1 < self.sequence:
            raise ValueError('model_step_state is older than this client')
        self.sequence, self.version = state['sequence'] + 1, state['version']

    async def _send_pending(self):
        pending = self._pending
        address = self.coordinator._address_for(self.worker_id)
        from .coordinator import _configured_execution_budget
        kind, body = await self.coordinator._send_tcp_request(
            address, MessageType.EXECUTE_MODEL, pending.payload,
            execution_timeout=_configured_execution_budget())
        if kind == MessageType.ERROR:
            error = SecureSerializer.deserialize_response(body)
            if isinstance(pending, _PendingRead):
                self._pending = None
            raise ModelStepClientError(error.get('message', 'transport error'), code=error.get('code'))
        if kind != MessageType.EXECUTE_MODEL:
            raise ModelStepClientError('unexpected worker response type')
        from djinn.wire.owned_response import OwnedModelResponse
        if isinstance(body, OwnedModelResponse):
            result, metrics, status, message = body.result, body.metrics, body.status, body.message
        else:
            result, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(body)
        metrics = metrics or {}
        if isinstance(pending, _PendingRead):
            # A transport loss can retry the same read. A complete refusal ends
            # it, including when an intervening writer advanced the version.
            self._pending = None
            if status != 'success':
                raise ModelStepClientError(message or 'versioned read failed',
                                           code=metrics.get('error_code'), metrics=metrics)
            if metrics.get('kv_read') != dict(worker_epoch=self.worker_epoch, version=pending.version):
                raise ModelStepClientError('worker returned an inconsistent read version', metrics=metrics)
            if pending.patches:
                receipts = metrics.get('activation_reads') or []
                if (not isinstance(receipts, list)
                        or any(not isinstance(r, dict) or not isinstance(r.get('state_id'), str)
                        or type(r.get('version')) is not int
                        or r.get('session_id', self.session_id) != self.session_id for r in receipts)
                        or tuple(sorted((r['state_id'], r['version']) for r in receipts)) != pending.patches):
                    raise ModelStepClientError('worker returned inconsistent patch versions', metrics=metrics)
            if pending.choices is not None:
                import torch

                if (not torch.is_tensor(result) or result.dtype != torch.int64 or tuple(result.shape) != (1,)
                        or result.item() not in pending.choices):
                    raise ModelStepClientError('worker returned an invalid choice', metrics=metrics)
                result = result.item()
            else:
                import torch

                descriptor = metrics.get('output_descriptor') or {}
                if (not torch.is_tensor(result) or result.ndim != 3
                        or tuple(result.shape[:2]) != (1, 1) or result.shape[2] < 1
                        or not result.is_floating_point()
                        or descriptor.get('payload_field') != 'logits'
                        or descriptor.get('payload_reduction') != 'last_token'):
                    raise ModelStepClientError('worker returned invalid vocabulary logits', metrics=metrics)
            return result, metrics
        outcome = metrics.get('model_step')
        code = metrics.get('error_code')
        if not isinstance(outcome, dict):
            refused = metrics.get('model_step_pre_admission')
            if (status != 'success' and refused == dict(worker_epoch=self.worker_epoch,
                    sequence=pending.sequence, base_version=pending.base_version)):
                # This exact invalid request cannot enter the ledger, even if a
                # duplicate arrives later. Its sequence remains available.
                self._pending = None
            raise ModelStepClientError(message or 'step outcome is unknown', code=code, metrics=metrics)
        expected = (self.worker_epoch, pending.sequence, pending.base_version)
        observed = (outcome.get('worker_epoch'), outcome.get('sequence'), outcome.get('base_version'))
        effect = outcome.get('effect')
        version = outcome.get('version')
        if (observed != expected or effect not in {'committed', 'not_committed'}
                or type(version) is not int
                or version != pending.base_version + (effect == 'committed')):
            raise ModelStepClientError('worker returned an inconsistent step outcome', metrics=metrics)
        if status == 'success':
            if effect != 'committed':
                raise ModelStepClientError('success did not commit a semantic step', metrics=metrics)
            if pending.version_only and (result is not None
                                         or metrics.get('model_step_receipt') != 'version_only'):
                pending.unavailable_outcome = dict(outcome)
                raise ModelStepClientError('worker returned an invalid version-only receipt', metrics=metrics)
            self.version, self.sequence = version, pending.sequence + 1
            self._pending = None
            if (pending.requested_exactness == 'bitwise'
                    and (metrics.get('output_descriptor') or {}).get('exactness_tier') != 'bitwise'):
                # The step committed (state above is updated); its result is not certified bitwise.
                raise ModelStepClientError('worker did not report the bitwise tier for a committed step',
                                           code='EXACTNESS_NOT_HONOURED', metrics=metrics)
            return result, metrics
        if effect == 'not_committed':
            self.sequence = pending.sequence + 1
            state = self._state_of_this_session(metrics.get('model_step_state'))
            if state is not None:
                # Attempt numbers above the session's sequence were never
                # installed, so the next free one is safe to use; this keeps a
                # refused next-sequence attempt from drifting ahead. The
                # version (history) is not adopted here.
                self.sequence = state['sequence'] + 1
            self._pending = None
        else:
            # A committed error may have consumed input without producing its
            # promised answer. Require the caller to explicitly accept it.
            pending.unavailable_outcome = dict(outcome)
        raise ModelStepClientError(message or 'model step failed', code=code, metrics=metrics)
