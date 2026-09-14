"""Process boundary for CUDA worker generations.

The public listener never imports torch and never owns a CUDA context.  It
forwards one length-prefixed request at a time to a private Djinn worker and
buffers the complete reply before publishing it.  Consequently, a worker that
dies halfway through a request cannot publish a truncated success: the public
endpoint returns a typed generation failure and starts a clean child.

Worker memory is deliberately process-local.  Restarting a generation does not
claim to recover model registrations, KV, or persistent session state.
"""

from __future__ import annotations

import asyncio
import logging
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
        self, reader: asyncio.StreamReader
    ) -> bytes:
        header = await reader.readexactly(9)
        length = struct.unpack(">Q", header[1:])[0]
        if length > 1024**3:
            raise RuntimeError(f"worker returned invalid response length {length}")
        return header + await reader.readexactly(length)

    @staticmethod
    def _fatal_cuda_response(response: bytes) -> bool:
        """Identify errors after which the CUDA context cannot be reused.

        Ordinary allocation OOM is intentionally absent: admission should make
        it rare, but PyTorch can recover from an allocation refusal. Device-side
        asserts and launch/context failures are different; continuing that
        process risks contaminating unrelated tenants.
        """
        try:
            if response[0] == int(MessageType.EXECUTE_MODEL):
                from djinn.core.model_execution_serializer import (
                    ModelExecutionSerializer,
                )

                _result, metrics, status, message = (
                    ModelExecutionSerializer.deserialize_execute_response(
                        response[9:]
                    )
                )
                decoded = {
                    "status": status,
                    "message": message,
                    "code": metrics.get("error_code"),
                    "reason": metrics.get("error_reason"),
                }
            else:
                decoded = SecureSerializer.deserialize_response(response[9:])
        except Exception:
            return False
        if decoded.get("status") != "error":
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
            )
        )

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        generation: Optional[WorkerGeneration] = None
        backend_writer: Optional[asyncio.StreamWriter] = None
        try:
            header = await asyncio.wait_for(reader.readexactly(9), self.request_timeout)
            message_type = header[0]
            length = struct.unpack(">Q", header[1:])[0]
            if length > 16 * 1024**3:
                raise ValueError(f"request length {length} exceeds supervisor limit")
            payload = await asyncio.wait_for(
                reader.readexactly(length), self.request_timeout
            )
            generation = await self.ensure_generation()
            backend_reader, backend_writer = await asyncio.open_connection(
                "127.0.0.1", self.internal_port
            )
            backend_writer.write(header + payload)
            await backend_writer.drain()

            if message_type == int(MessageType.EXECUTE_SUBGRAPH):
                # The legacy subgraph reply is self-framed rather than using the
                # common 8-byte length. The worker closes every request socket.
                response = await asyncio.wait_for(
                    backend_reader.read(-1), self.request_timeout
                )
                if not response:
                    raise ConnectionError("worker closed without a subgraph reply")
            else:
                response = await asyncio.wait_for(
                    self._read_standard_reply(backend_reader), self.request_timeout
                )
                if self._fatal_cuda_response(response):
                    await self.fence_generation(
                        generation, reason="poisoned_cuda_context"
                    )
                    response = self._typed_failure(
                        generation, "poisoned_cuda_context"
                    )
            writer.write(response)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
            if generation is not None:
                await self.fence_generation(generation, reason="worker_connection_lost")
                if not writer.is_closing():
                    writer.write(self._typed_failure(generation, "worker_connection_lost"))
                    await writer.drain()
            else:
                logger.warning("client connection ended before dispatch: %s", exc)
        except asyncio.TimeoutError:
            if generation is not None:
                await self.fence_generation(generation, reason="worker_deadline_exceeded")
                if not writer.is_closing():
                    writer.write(self._typed_failure(generation, "worker_deadline_exceeded"))
                    await writer.drain()
        except Exception as exc:
            logger.exception("supervisor request failed")
            if generation is not None and not writer.is_closing():
                writer.write(self._typed_failure(generation, "supervisor_dispatch_failed"))
                await writer.drain()
        finally:
            if backend_writer is not None:
                backend_writer.close()
                try:
                    await backend_writer.wait_closed()
                except OSError:
                    pass
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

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
