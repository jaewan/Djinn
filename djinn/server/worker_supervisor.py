"""Process boundary for CUDA worker generations.

The public listener never owns a CUDA context.  It
forwards one length-prefixed request at a time to a private Djinn worker and
buffers the complete reply before publishing it.  Consequently, a worker that
dies halfway through a request cannot publish a truncated success: the public
endpoint returns a typed generation failure and starts a clean child.

Worker memory is deliberately process-local.  Restarting a generation does not
claim to recover model registrations, KV, or persistent session state.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Optional, Sequence

from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType


logger = logging.getLogger(__name__)


class SupervisorAdmissionError(RuntimeError):
    """Local admission failure; no worker request has been dispatched."""


class SupervisorResponseBoundError(RuntimeError):
    """Worker output exceeded its reservation; execution outcome is unknown."""


@dataclass(frozen=True)
class WorkerGeneration:
    number: int
    epoch: str
    process: subprocess.Popen
    started_monotonic: float


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _replace_port(arguments: Sequence[str], port: int) -> list[str]:
    """Return child CLI arguments with exactly one private ``--port``."""
    result: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
            continue
        if argument == "--port":
            skip = True
            continue
        if argument.startswith("--port="):
            continue
        if argument == "--worker-child":
            continue
        result.append(argument)
    result.extend(["--port", str(port), "--worker-child"])
    return result


class WorkerSupervisor:
    """Own a private restartable worker and a stable public TCP endpoint."""

    def __init__(
        self,
        *,
        public_host: str,
        public_port: int,
        child_arguments: Sequence[str],
        child_command: Optional[Sequence[str]] = None,
        child_environment: Optional[dict[str, str]] = None,
        startup_timeout: float = 120.0,
        request_timeout: float = 600.0,
    ) -> None:
        from djinn.core.deployment_profile import configured_profile
        self.deployment_profile = configured_profile({**os.environ, **(child_environment or {})})
        self.public_host = public_host
        self.public_port = int(public_port)
        self.internal_port = _unused_loopback_port()
        self.child_arguments = _replace_port(child_arguments, self.internal_port)
        self.child_command = list(child_command) if child_command is not None else None
        self.child_environment = dict(child_environment or {})
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self._generation: Optional[WorkerGeneration] = None
        self._generation_counter = 0
        self._generation_lock = asyncio.Lock()
        self._server: Optional[asyncio.AbstractServer] = None
        self._closed = False
        self._profile_producers = 0
        from .request_admission import RequestBudget
        self.request_budget = RequestBudget()
        self.response_max_bytes = int(os.environ.get("DJINN_SUPERVISOR_RESPONSE_MAX_BYTES", 1024**3))
        self.response_budget = RequestBudget(
            capacity=int(os.environ.get("DJINN_SUPERVISOR_RESPONSE_BUFFER_BYTES", 8 * 1024**3)),
            max_body=self.response_max_bytes,
        )
        # Small remote control requests can be classified without borrowing
        # saturated data-plane memory. Authentication remains worker-owned.
        self.control_max_bytes = 64 * 1024
        self.control_budget = RequestBudget(
            capacity=int(os.environ.get("DJINN_SUPERVISOR_CONTROL_BUFFER_BYTES", 64 * 1024**2)),
            max_body=self.control_max_bytes,
        )

    @property
    def generation(self) -> Optional[WorkerGeneration]:
        return self._generation

    async def _wait_until_ready(self, generation: WorkerGeneration) -> None:
        deadline = asyncio.get_running_loop().time() + self.startup_timeout
        while asyncio.get_running_loop().time() < deadline:
            if generation.process.poll() is not None:
                raise RuntimeError(
                    f"worker generation {generation.number} exited during startup "
                    f"with status {generation.process.returncode}"
                )
            try:
                _reader, writer = await asyncio.open_connection(
                    "127.0.0.1", self.internal_port
                )
            except (ConnectionRefusedError, OSError):
                await asyncio.sleep(0.05)
                continue
            writer.close()
            await writer.wait_closed()
            return
        raise TimeoutError(
            f"worker generation {generation.number} did not listen within "
            f"{self.startup_timeout}s"
        )

    async def _start_generation_locked(self) -> WorkerGeneration:
        if self._closed:
            raise RuntimeError("worker supervisor is closed")
        self._generation_counter += 1
        command = self.child_command or [
            sys.executable, "-m", "djinn.server", *self.child_arguments
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env={
                **os.environ,
                "GENIE_DATA_PORT": str(self.internal_port),
                "GENIE_CONTROL_PORT": str(self.internal_port + 1),
                # Diagnostics are auxiliary and must not collide across a
                # restarted private generation.
                "GENIE_METRICS_PORT": str(self.internal_port + 2),
                "GENIE_DATA_BIND_HOST": "127.0.0.1",
                **self.child_environment,
                # The supervisor closes every client connection after one
                # reply, so its private worker must neither keep EXECUTE_MODEL
                # connections open nor advertise connection reuse to clients.
                "DJINN_MODEL_KEEP_ALIVE": "0",
            },
        )
        generation = WorkerGeneration(
            number=self._generation_counter,
            epoch=uuid.uuid4().hex,
            process=process,
            started_monotonic=time.monotonic(),
        )
        self._generation = generation
        try:
            await self._wait_until_ready(generation)
        except BaseException:
            await self._terminate_process(process)
            if self._generation is generation:
                self._generation = None
            raise
        logger.warning(
            "WORKER_GENERATION_READY generation=%d epoch=%s pid=%d internal_port=%d",
            generation.number,
            generation.epoch,
            process.pid,
            self.internal_port,
        )
        return generation

    async def ensure_generation(self) -> WorkerGeneration:
        async with self._generation_lock:
            current = self._generation
            if current is not None and current.process.poll() is None:
                return current
            return await self._start_generation_locked()

    async def fence_generation(
        self, generation: WorkerGeneration, *, reason: str
    ) -> None:
        async with self._generation_lock:
            if self._generation is not generation:
                return
            self._generation = None
            logger.error(
                "WORKER_GENERATION_FENCED generation=%d epoch=%s pid=%d reason=%s",
                generation.number,
                generation.epoch,
                generation.process.pid,
                reason,
            )
            await self._terminate_process(generation.process)

    @staticmethod
    async def _terminate_process(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=10.0)
        except asyncio.TimeoutError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await asyncio.to_thread(process.wait)

    @staticmethod
    def _typed_failure(generation: WorkerGeneration, reason: str) -> bytes:
        response = SecureSerializer.serialize_response(
            {
                "status": "error",
                "code": "WORKER_GENERATION_FAILED",
                "reason": reason,
                "message": (
                    f"CUDA worker generation {generation.number} failed; "
                    "its process-local sessions and model registrations are lost"
                ),
                "worker_generation": generation.number,
                "worker_process_epoch": generation.epoch,
                "session_survived": False,
                "retryable_after_reregistration": True,
            }
        )
        return bytes([MessageType.ERROR]) + struct.pack(">Q", len(response)) + response

    async def _read_standard_reply(
        self, reader: asyncio.StreamReader, *, max_body: int = 1024**3, on_header=None
    ) -> bytes | bytearray:
        header = await reader.readexactly(9)
        length = struct.unpack(">Q", header[1:])[0]
        bound = max_body
        if length > bound:
            raise SupervisorResponseBoundError(f"worker returned invalid response length {length} (limit {bound})")
        if on_header is not None:
            on_header(length)
        from djinn.wire.response_framing import RESPONSE_CHUNK_BYTES
        if length <= RESPONSE_CHUNK_BYTES:
            return header + await reader.readexactly(length)
        # Assemble privately before publishing any success prefix. Bounded
        # reads avoid a whole-body bytes temporary followed by a second full
        # frame allocation/copy. The completed frame owns all outgoing views.
        frame = bytearray(9 + length)
        frame[:9] = header
        view = memoryview(frame)
        for offset in range(9, len(frame), RESPONSE_CHUNK_BYTES):
            count = min(RESPONSE_CHUNK_BYTES, len(frame) - offset)
            view[offset:offset + count] = await reader.readexactly(count)
        return frame

    @staticmethod
    def _is_bounded_renewal(payload):
        """Recognize only flat JSON renewal metadata, never tensor payloads."""
        from djinn.core.remote_tensor_contract import is_bounded_renewal
        return is_bounded_renewal(payload)

    async def _read_legacy_reply(self, reader, max_body):
        """Bound EOF-framed replies without an unbounded read or second copy."""
        from djinn.wire.response_framing import RESPONSE_CHUNK_BYTES
        response = bytearray()
        while True:
            chunk = await reader.read(min(RESPONSE_CHUNK_BYTES, max_body - len(response) + 1))
            if not chunk:
                if not response:
                    raise ConnectionError("worker closed without a subgraph reply")
                return response
            if len(response) + len(chunk) > max_body:
                raise SupervisorResponseBoundError("legacy worker response exceeds reserved bound")
            response.extend(chunk)

    @staticmethod
    def _local_failure(code, message, *, dispatched=False):
        body = SecureSerializer.serialize_response(dict(
            status="error", code=code, message=message,
            commit_state="unknown" if dispatched else "uncommitted",
            completion_state="unknown" if dispatched else "not_launched",
            retryable=False,
        ))
        return bytes([MessageType.ERROR]) + struct.pack(">Q", len(body)) + body

    @staticmethod
    def _fatal_cuda_response(response: bytes | bytearray) -> bool:
        """Identify errors after which the CUDA context cannot be reused.

        Ordinary allocation OOM is intentionally absent: admission should make
        it rare, but PyTorch can recover from an allocation refusal. Device-side
        asserts and launch/context failures are different; continuing that
        process risks contaminating unrelated tenants.
        """
        try:
            if (len(response) < 9
                    or struct.unpack_from(">Q", response, 1)[0] != len(response) - 9):
                return False
            if response[0] == int(MessageType.EXECUTE_MODEL):
                # EXECUTE_MODEL response v2: outer frame (9 bytes), then
                # version/u32 metadata length/result type (6 bytes), then JSON.
                # Inspect only the control metadata. Deserializing a tensor
                # here copied its entire payload several times, although the
                # supervisor only forwards the original complete frame.
                if (len(response) < 15
                        or struct.unpack_from(">Q", response, 1)[0] != len(response) - 9
                        or response[9] != 0x02
                        or response[14] not in (1, 2, 3, 4)):
                    return False
                metadata_end = 15 + struct.unpack_from(">I", response, 10)[0]
                if metadata_end > len(response):
                    return False
                metadata = json.loads(response[15:metadata_end].decode("utf-8"))
                if not isinstance(metadata, dict):
                    return False
                metrics = metadata.get("metrics", {})
                if not isinstance(metrics, dict):
                    return False
                decoded = {
                    "status": metadata.get("status"),
                    "message": metadata.get("message"),
                    "code": metrics.get("error_code"),
                    "reason": metrics.get("error_reason"),
                    "error_type": metadata.get("error_type", metrics.get("error_type")),
                    "worker_health": metadata.get("worker_health", metrics.get("worker_health")),
                }
            else:
                # The complete frame has already been admitted and assembled.
                # Health classification needs only bounded JSON control fields;
                # deserializing here copied every large tensor payload before
                # forwarding the original frame unchanged.
                decoded = SecureSerializer.peek_metadata(response, offset=9)
        except Exception:
            return False
        if not isinstance(decoded, dict):
            return False
        # Health is independent of publication status. In particular, an
        # uncommitted mutation can still leave GPU completion unknowable.
        if (decoded.get("worker_health") == "restart_required"
                or decoded.get("error_type") == "GpuCompletionUnknown"):
            return True
        # Older tensor RPC errors omit status. Do not inspect arbitrary success
        # prose, but retain these legacy error envelopes during migration.
        if (decoded.get("status") != "error"
                and not (decoded.get("status") is None and decoded.get("error"))):
            return False
        text = " ".join(
            str(decoded.get(key, ""))
            for key in ("code", "reason", "message", "error")
        ).lower().replace("_", " ")
        return any(
            marker in text
            for marker in (
                "device-side assert",
                "illegal memory access",
                "cuda context is destroyed",
                "cuda context destroyed",
                "context has been destroyed",
                "unspecified launch failure",
                "misaligned address",
                "gpu completion unknown",
            )
        )

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        profile_started_ns = time.perf_counter_ns()
        profile_identity = None
        profile_producer = False
        profile_flush_timeout = None
        profile_spans = {}
        generation: Optional[WorkerGeneration] = None
        backend_writer: Optional[asyncio.StreamWriter] = None
        delivery_started = False
        ingress_charge = response_charge = 0
        ingress_budget = self.request_budget
        response_budget = self.response_budget

        def reconcile_response(length):
            nonlocal response_charge
            # No await between release/reserve: the validated actual frame
            # cannot exceed the admitted bound and other tasks cannot interleave.
            response_budget.release(response_charge)
            response_charge = 0
            response_charge = response_budget.reserve(max(1, length))

        async def deliver(response, *, standard=True):
            nonlocal delivery_started
            # The backend reply is already complete and classified. Failures
            # from this point concern this client, not the worker generation.
            delivery_started = True
            await self._write_completed_reply(writer, response, standard=standard)

        try:
            # One absolute ingress deadline covers header and body. Ingress is
            # reserved before assembly; response capacity is reserved after
            # bounded metadata inspection and before any worker dispatch.
            async with asyncio.timeout(self.request_timeout):
                header = await reader.readexactly(9)
                message_type = header[0]
                from djinn.core.deployment_profile import ProfileConfigurationChanged, refusal_frame
                try:
                    self.deployment_profile.check_configuration({**os.environ, **self.child_environment})
                except ProfileConfigurationChanged as error:
                    await deliver(refusal_frame(self.deployment_profile, message_type,
                                                code=error.code, message=str(error)),
                                  standard=message_type != int(MessageType.EXECUTE_SUBGRAPH))
                    return
                if not self.deployment_profile.allows(message_type):
                    from djinn.core.deployment_profile import refusal_frame
                    await deliver(refusal_frame(self.deployment_profile, message_type),
                                  standard=message_type != int(MessageType.EXECUTE_SUBGRAPH))
                    return
                length = struct.unpack(">Q", header[1:])[0]
                from djinn.core.remote_tensor_contract import (
                    configured_max_bytes, peek_remote_tensor_operation,
                    response_max_bytes,
                )
                response_bound = self.response_max_bytes
                try:
                    model_renewal = (message_type == MessageType.RELEASE_STATE
                                     and self.deployment_profile.activation_handle_control(message_type))
                    if model_renewal or message_type == MessageType.REMOTE_TENSOR_RENEW:
                        ingress_budget = self.control_budget
                        ingress_charge = ingress_budget.reserve(length)
                        response_budget = self.control_budget
                        response_bound = self.control_max_bytes
                        response_charge = response_budget.reserve(response_bound)
                        async with asyncio.timeout(min(5.0, self.request_timeout)):
                            payload = await reader.readexactly(length)
                        if model_renewal:
                            from djinn.wire.control_frame import model_activation_control
                            if model_activation_control(payload, message_type) is None:
                                raise ValueError("invalid bounded activation control frame")
                        elif not self._is_bounded_renewal(payload):
                            raise ValueError("control frame requires bounded renewal")
                    else:
                        if message_type == MessageType.RELEASE_ACTIVATION and length > self.control_max_bytes:
                            raise ValueError("activation release exceeds the control frame limit")
                        ingress_charge = ingress_budget.reserve(length)
                        payload = await reader.readexactly(length)
                        if message_type == MessageType.RELEASE_ACTIVATION:
                            from djinn.wire.control_frame import model_activation_control
                            if model_activation_control(payload, message_type,
                                                        require_epoch=self.deployment_profile.lifetime_v1) is None:
                                raise ValueError("invalid activation release frame")
                            response_bound = min(response_bound, self.control_max_bytes)
                        elif message_type == MessageType.REMOTE_TENSOR:
                            # Inspect only bounded JSON metadata after ingress
                            # admission. Binary tensor data is neither decoded
                            # nor copied in the supervisor.
                            from djinn.core.remote_tensor_contract import peek_remote_tensor_metadata
                            metadata = peek_remote_tensor_metadata(payload)
                            operation = metadata.get("op") if metadata is not None else None
                            if (metadata is not None
                                    and type(metadata.get("_profile_tag")) is str):
                                profile_identity = dict(
                                    tag=metadata["_profile_tag"], op=operation,
                                    session_id=metadata.get("session_id"),
                                    sequence=metadata.get("sequence"),
                                )
                            if profile_identity is not None:
                                self._profile_producers += 1
                                profile_producer = True
                            if (metadata is not None and operation == "stats"
                                    and "_profile_tag" not in metadata):
                                value = metadata.get("profile_flush_timeout")
                                if (type(value) in (int, float) and 0 <= value <= 1
                                        and math.isfinite(value)):
                                    profile_flush_timeout = value
                            output_bytes = (metadata.get("materialize_bytes")
                                            if operation in ("phase", "observe", "observe_many") else None)
                            # Treat this as an admission hint only.  A missing
                            # or malformed value gets the conservative bound;
                            # the worker validates any supplied value against
                            # its authoritative live tensor and returns a
                            # classified, non-committed refusal.
                            configured_bound = configured_max_bytes()
                            if (type(output_bytes) is not int
                                    or not 0 < output_bytes <= configured_bound):
                                output_bytes = None
                            response_bound = min(
                                response_max_bytes(
                                    configured_bound, operation, output_bytes
                                ),
                                self.response_max_bytes,
                            )
                        response_charge = response_budget.reserve(response_bound)
                except (ValueError, RuntimeError) as error:
                    raise SupervisorAdmissionError(str(error)) from error
            generation = await self.ensure_generation()
            backend_started_ns = time.perf_counter_ns()
            if profile_identity is not None:
                profile_spans["supervisor_ingress_ms"] = (
                    time.perf_counter_ns() - profile_started_ns
                ) / 1e6
            backend_reader, backend_writer = await asyncio.open_connection(
                "127.0.0.1", self.internal_port
            )
            async with asyncio.timeout(self.request_timeout):
                from djinn.wire.response_framing import RESPONSE_CHUNK_BYTES
                # A pending TCP handshake can finish on the replacement's
                # reused port. Revalidate before the first byte, without an
                # intervening await; never dispatch old authority to that child.
                if self._generation is not generation or generation.process.poll() is not None:
                    await deliver(self._typed_failure(
                        generation, "worker_generation_stale_before_dispatch"
                    ))
                    return
                backend_writer.write(header)
                await backend_writer.drain()
                view = memoryview(payload)
                for offset in range(0, len(view), RESPONSE_CHUNK_BYTES):
                    backend_writer.write(view[offset:offset + RESPONSE_CHUNK_BYTES])
                    await backend_writer.drain()
            backend_forwarded_ns = time.perf_counter_ns()
            if profile_identity is not None:
                profile_spans["supervisor_backend_connect_forward_ms"] = (
                    backend_forwarded_ns - backend_started_ns
                ) / 1e6

            if message_type == int(MessageType.EXECUTE_SUBGRAPH):
                # The legacy subgraph reply is self-framed rather than using the
                # common 8-byte length. The worker closes every request socket.
                response = await asyncio.wait_for(
                    self._read_legacy_reply(backend_reader, response_bound), self.request_timeout
                )
                reconcile_response(len(response))
                if not response:
                    raise ConnectionError("worker closed without a subgraph reply")
            else:
                response = await asyncio.wait_for(
                    self._read_standard_reply(backend_reader, max_body=response_bound,
                                              on_header=(None if profile_flush_timeout is not None
                                                         else reconcile_response)), self.request_timeout
                )
                if self._fatal_cuda_response(response):
                    await self.fence_generation(
                        generation, reason="poisoned_cuda_context"
                    )
                    response = self._typed_failure(
                        generation, "poisoned_cuda_context"
                    )
            backend_received_ns = time.perf_counter_ns()
            if profile_flush_timeout is not None:
                response = await self._append_profile_flush(response, profile_flush_timeout)
                if len(response) - 9 > response_bound:
                    raise SupervisorResponseBoundError("profile summary exceeds response bound")
                reconcile_response(len(response) - 9)
            await deliver(response, standard=message_type != int(MessageType.EXECUTE_SUBGRAPH))
            if profile_identity is not None:
                delivered_ns = time.perf_counter_ns()
                profile_spans.update(
                    supervisor_backend_response_ms=(
                        backend_received_ns - backend_forwarded_ns
                    ) / 1e6,
                    supervisor_public_delivery_ms=(
                        delivered_ns - backend_received_ns
                    ) / 1e6,
                    supervisor_total_ms=(delivered_ns - profile_started_ns) / 1e6,
                )
                from djinn.core.remote_tensor_profile import emit
                emit("supervisor", dict(profile_identity, **profile_spans))
        except (SupervisorAdmissionError, SupervisorResponseBoundError) as exc:
            if not writer.is_closing():
                await deliver(self._local_failure(
                    "SUPERVISOR_RESPONSE_BOUND" if isinstance(exc, SupervisorResponseBoundError) else "SUPERVISOR_ADMISSION_REFUSED",
                    str(exc), dispatched=isinstance(exc, SupervisorResponseBoundError),
                ))
        except asyncio.TimeoutError:
            if delivery_started:
                return
            if generation is not None:
                await self.fence_generation(generation, reason="worker_deadline_exceeded")
                if not writer.is_closing():
                    await deliver(self._typed_failure(generation, "worker_deadline_exceeded"))
        except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
            if delivery_started:
                logger.debug("client delivery ended: %s", exc)
                return
            if generation is not None:
                await self.fence_generation(generation, reason="worker_connection_lost")
                if not writer.is_closing():
                    await deliver(self._typed_failure(generation, "worker_connection_lost"))
            else:
                logger.warning("client connection ended before dispatch: %s", exc)
        except Exception as exc:
            if delivery_started:
                logger.warning("client response delivery failed: %s", exc)
                return
            logger.exception("supervisor request failed")
            if generation is not None and not writer.is_closing():
                await deliver(self._typed_failure(generation, "supervisor_dispatch_failed"))
        finally:
            if profile_producer:
                self._profile_producers -= 1
            from djinn.wire.response_framing import close_bounded_writer
            try:
                if backend_writer is not None:
                    try:
                        await close_bounded_writer(backend_writer)
                    except OSError:
                        pass
            finally:
                try:
                    await close_bounded_writer(writer)
                except OSError:
                    pass
                finally:
                    # Native close errors can retain this frame through their
                    # traceback. Retire its bulk aliases before returning credit;
                    # independently retained transport views still own their data.
                    payload = view = response = None
                    if ingress_charge:
                        ingress_budget.release(ingress_charge)
                    if response_charge:
                        response_budget.release(response_charge)

    async def _append_profile_flush(self, response, timeout):
        """Augment only authenticated successful stats; never ordinary replies."""
        from djinn.core import remote_tensor_profile
        if not remote_tensor_profile.enabled():
            return response
        decoded = SecureSerializer.deserialize_response(bytes(response[9:]))
        if (type(decoded) is not dict or decoded.get("status") != "success"
                or type(decoded.get("worker_profile_flush")) is not dict):
            return response
        deadline = time.monotonic() + timeout
        while self._profile_producers and time.monotonic() < deadline:
            await asyncio.sleep(min(0.005, max(0, deadline - time.monotonic())))
        summary = await remote_tensor_profile.flush_async(max(0, deadline - time.monotonic()))
        summary["active_producers"] = self._profile_producers
        if self._profile_producers:
            summary["complete"] = False
            summary["flush_timed_out"] = True
        decoded["supervisor_profile_flush"] = summary
        body = SecureSerializer.serialize_response(decoded)
        return bytes([response[0]]) + struct.pack(">Q", len(body)) + body

    @staticmethod
    async def _write_completed_reply(writer, response: bytes | bytearray, *, standard=True):
        """Bound client buffering without publishing an incomplete worker reply."""
        from djinn.wire import response_framing as framing
        try:
            if not standard or len(response) <= framing.RESPONSE_CHUNK_BYTES:
                # Preserve small-frame coalescing and legacy subgraph framing.
                async with asyncio.timeout(framing.RESPONSE_WRITE_TIMEOUT_SECONDS):
                    writer.write(response)
                    await writer.drain()
                return
            from djinn.wire.result_segments import ResultSegments
            body = ResultSegments((memoryview(response)[9:].toreadonly(),), (response,))
            await framing.write_bounded_response(writer, response[0], body)
        except BaseException:
            # Never append a typed failure after any public success prefix.
            framing.abort_response(writer)
            raise

    async def start(self) -> None:
        await self.ensure_generation()
        self._server = await asyncio.start_server(
            self._handle_connection, self.public_host, self.public_port
        )
        logger.warning(
            "WORKER_SUPERVISOR_READY public=%s:%d internal=127.0.0.1:%d",
            self.public_host,
            self.public_port,
            self.internal_port,
        )

    async def close(self) -> None:
        self._closed = True
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        async with self._generation_lock:
            generation, self._generation = self._generation, None
            if generation is not None:
                await self._terminate_process(generation.process)

    async def serve_until_stopped(self) -> None:
        await self.start()
        await self.wait_until_stopped()

    async def wait_until_stopped(self) -> None:
        """Wait for SIGINT/SIGTERM and close an already-started supervisor."""
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stopped.set)
            except NotImplementedError:
                pass
        await stopped.wait()
        await self.close()


async def run_supervisor(
    *, host: str, port: int, child_arguments: Sequence[str]
) -> None:
    supervisor = WorkerSupervisor(
        public_host=host,
        public_port=port,
        child_arguments=child_arguments,
    )
    await supervisor.serve_until_stopped()
