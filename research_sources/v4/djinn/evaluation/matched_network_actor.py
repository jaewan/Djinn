"""Independent fixed-function network actor for the matched baseline study.

This evaluation-only actor deliberately does not import Djinn's persistent
state store or state-program executor. It shares only the public safe tensor
codec, transition-chain oracle, and application-frame accounting boundary.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from djinn.core.dtype_registry import tensor_to_bytes
from djinn.core.secure_serializer import SecureSerializer
from djinn.core.state_transition_chain import transition_chain_link
from djinn.wire.traffic_accounting import (
    frame_payload_sha256,
    record_application_frame,
    tensor_payload_bytes,
)


ACTOR_INIT = 112
ACTOR_BATCH = 113
ACTOR_CLOSE = 114
ACTOR_ERROR = 255
MAX_FRAME_BYTES = 1024 * 1024 * 1024
EVOLVING_NAMES = {
    "gru": ("hidden",),
    "kalman": ("state", "covariance"),
    "conjugate_gradient": ("x", "residual", "direction", "residual_norm"),
}


class ActorProtocolError(RuntimeError):
    """Raised for an invalid matched-actor request or response."""


class ActorTransitionCollisionError(ActorProtocolError):
    """Raised when an invocation ID is reused with different bound inputs."""


def _configure_numeric_contract() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _actor_digest(
    *,
    session_id: str,
    workload: str,
    transition_id: str,
    expected_versions: Mapping[str, int],
    chain_step: int,
    inputs: Mapping[str, torch.Tensor],
) -> str:
    metadata = json.dumps(
        {
            "session_id": session_id,
            "workload": workload,
            "transition_id": transition_id,
            "expected_versions": {
                name: int(expected_versions[name]) for name in sorted(expected_versions)
            },
            "chain_step": int(chain_step),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(b"djinn-matched-network-actor-v1\0")
    digest.update(len(metadata).to_bytes(8, "big"))
    digest.update(metadata)
    for name in sorted(inputs):
        value = inputs[name].detach().cpu().contiguous()
        tensor_metadata = json.dumps(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "stride": list(value.stride()),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        payload = tensor_to_bytes(value)
        digest.update(len(tensor_metadata).to_bytes(8, "big"))
        digest.update(tensor_metadata)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _transition(
    workload: str,
    tensors: Mapping[str, torch.Tensor],
    inputs: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if workload == "gru":
        return {
            "hidden": torch._VF.gru_cell(
                inputs["input"],
                tensors["hidden"],
                tensors["weight_ih"],
                tensors["weight_hh"],
                tensors["bias_ih"],
                tensors["bias_hh"],
            )
        }
    if workload == "kalman":
        matrix = tensors["transition_matrix"]
        observation = tensors["observation"]
        predicted_state = tensors["state"] @ matrix.T
        predicted_covariance = (
            matrix @ tensors["covariance"] @ matrix.T
            + tensors["process_noise"]
        )
        innovation = inputs["measurement"] - predicted_state @ observation.T
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T
            + tensors["measurement_noise"]
        )
        gain = predicted_covariance @ observation.T @ torch.linalg.inv(
            innovation_covariance
        )
        new_state = predicted_state + (gain @ innovation.unsqueeze(-1)).squeeze(-1)
        new_covariance = (
            tensors["identity"] - gain @ observation
        ) @ predicted_covariance
        return {"state": new_state, "covariance": new_covariance}
    if workload == "conjugate_gradient":
        direction = tensors["direction"]
        matrix_direction = (
            tensors["diagonal"] * direction
            + tensors["low_rank"] @ (tensors["low_rank"].T @ direction)
        )
        alpha = tensors["residual_norm"] / torch.dot(direction, matrix_direction)
        new_x = tensors["x"] + alpha * direction
        new_residual = tensors["residual"] - alpha * matrix_direction
        new_norm = torch.dot(new_residual, new_residual)
        beta = new_norm / tensors["residual_norm"]
        new_direction = new_residual + beta * direction
        return {
            "x": new_x,
            "residual": new_residual,
            "direction": new_direction,
            "residual_norm": new_norm,
        }
    raise ActorProtocolError(f"unknown actor workload: {workload}")


class MatchedActorState:
    """One isolated worker-generation actor with replay-safe publications."""

    def __init__(self, device: torch.device):
        self.device = device
        self.session_id: str | None = None
        self.workload: str | None = None
        self.tensors: dict[str, torch.Tensor] = {}
        self.versions: dict[str, int] = {}
        self.constant_names: set[str] = set()
        self.chain_digest: str | None = None
        self.next_chain_step = 0
        self.receipts: dict[str, dict[str, Any]] = {}
        self.closed = False

    def initialize(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if self.session_id is not None:
            raise ActorProtocolError("actor is already initialized")
        workload = request.get("workload")
        session_id = request.get("session_id")
        tensors = request.get("tensors")
        initial_chain_digest = request.get("initial_chain_digest")
        if workload not in EVOLVING_NAMES or not isinstance(session_id, str):
            raise ActorProtocolError("invalid actor initialization identity")
        if not isinstance(tensors, Mapping) or not tensors:
            raise ActorProtocolError("actor initialization requires tensors")
        if not isinstance(initial_chain_digest, str) or len(initial_chain_digest) != 64:
            raise ActorProtocolError("actor initialization requires a chain digest")
        evolving = set(EVOLVING_NAMES[workload])
        if not evolving.issubset(tensors):
            raise ActorProtocolError("actor initialization omits evolving state")
        self.session_id = session_id
        self.workload = workload
        self.tensors = {
            name: value.detach().to(self.device).clone()
            for name, value in tensors.items()
            if isinstance(name, str) and torch.is_tensor(value)
        }
        if set(self.tensors) != set(tensors):
            raise ActorProtocolError("actor initialization contains invalid tensors")
        self.versions = {name: 0 for name in evolving}
        self.constant_names = set(self.tensors) - evolving
        self.chain_digest = initial_chain_digest
        return {
            "status": "success",
            "versions": dict(self.versions),
            "constant_versions": {name: 0 for name in sorted(self.constant_names)},
        }

    def execute_batch(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if self.session_id is None or self.workload is None or self.closed:
            raise ActorProtocolError("actor is not live")
        if request.get("session_id") != self.session_id:
            raise ActorProtocolError("actor session mismatch")
        steps = request.get("steps")
        flat_inputs = request.get("input_tensors")
        prior_chain = request.get("prior_chain_digest")
        if not isinstance(steps, Sequence) or not steps or len(steps) > 128:
            raise ActorProtocolError("invalid actor batch steps")
        if not isinstance(flat_inputs, Mapping):
            raise ActorProtocolError("actor batch inputs must be a tensor map")

        validated: list[tuple[dict[str, Any], dict[str, torch.Tensor], str, bool]] = []
        predicted_versions = dict(self.versions)
        replay_prefix = True
        predicted_chain = prior_chain
        if not isinstance(predicted_chain, str):
            raise ActorProtocolError("actor batch omits prior chain")
        for index, raw_step in enumerate(steps):
            if not isinstance(raw_step, Mapping):
                raise ActorProtocolError("actor step metadata must be a mapping")
            transition_id = raw_step.get("transition_id")
            expected_versions = raw_step.get("expected_versions")
            chain_step = raw_step.get("chain_step")
            input_names = raw_step.get("input_names")
            if (
                not isinstance(transition_id, str)
                or not isinstance(expected_versions, Mapping)
                or set(expected_versions) != set(self.versions)
                or not isinstance(chain_step, int)
                or not isinstance(input_names, list)
            ):
                raise ActorProtocolError("invalid actor step identity")
            inputs = {}
            for name in input_names:
                wire_name = f"{index}:{name}"
                value = flat_inputs.get(wire_name)
                if not isinstance(name, str) or not torch.is_tensor(value):
                    raise ActorProtocolError("actor step omits an ordinary input")
                inputs[name] = value
            digest = _actor_digest(
                session_id=self.session_id,
                workload=self.workload,
                transition_id=transition_id,
                expected_versions=expected_versions,
                chain_step=chain_step,
                inputs=inputs,
            )
            old = self.receipts.get(transition_id)
            if old is not None:
                if old["digest"] != digest:
                    raise ActorTransitionCollisionError(
                        f"actor transition collision: {transition_id}"
                    )
                if not replay_prefix:
                    raise ActorProtocolError("actor replay is not a batch prefix")
                if old["prior_chain_digest"] != predicted_chain:
                    raise ActorProtocolError("actor replay chain mismatch")
                predicted_chain = old["transition_chain_digest"]
                validated.append((dict(raw_step), inputs, digest, True))
                continue
            replay_prefix = False
            normalized_expected = {
                name: int(expected_versions[name]) for name in expected_versions
            }
            if normalized_expected != predicted_versions:
                raise ActorProtocolError("actor state version conflict")
            if chain_step != self.next_chain_step + sum(
                not item[3] for item in validated
            ):
                raise ActorProtocolError("actor chain step is not contiguous")
            for name in predicted_versions:
                predicted_versions[name] += 1
            validated.append((dict(raw_step), inputs, digest, False))

        new_items = [item for item in validated if not item[3]]
        if new_items and prior_chain != self.chain_digest:
            raise ActorProtocolError("actor batch does not continue the live chain")

        response_receipts: list[dict[str, Any]] = []
        replayed_steps = 0
        for raw_step, cpu_inputs, digest, replayed in validated:
            transition_id = str(raw_step["transition_id"])
            if replayed:
                replayed_steps += 1
                response_receipts.append(dict(self.receipts[transition_id]["response"]))
                continue
            inputs = {name: value.to(self.device) for name, value in cpu_inputs.items()}
            execute_start = time.perf_counter_ns()
            with torch.inference_mode():
                replacements = _transition(self.workload, self.tensors, inputs)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            execute_ns = time.perf_counter_ns() - execute_start
            if set(replacements) != set(self.versions):
                raise ActorProtocolError("actor transition returned invalid state")
            # Publication occurs only after the complete replacement map exists
            # and all device work has synchronized.
            self.tensors.update(replacements)
            for name in self.versions:
                self.versions[name] += 1
            prior = str(self.chain_digest)
            self.chain_digest = transition_chain_link(
                step=int(raw_step["chain_step"]),
                prior_digest=prior,
                inputs=cpu_inputs,
                state=replacements,
            )
            self.next_chain_step += 1
            response = {
                "transition_id": transition_id,
                "versions": dict(self.versions),
                "transition_chain_digest": self.chain_digest,
                "server_execute_ns": execute_ns,
                "server_resource_receipt": {
                    "device": str(self.device),
                    "memory_allocated": (
                        int(torch.cuda.memory_allocated(self.device))
                        if self.device.type == "cuda" else 0
                    ),
                    "memory_reserved": (
                        int(torch.cuda.memory_reserved(self.device))
                        if self.device.type == "cuda" else 0
                    ),
                },
                "replayed": False,
            }
            self.receipts[transition_id] = {
                "digest": digest,
                "prior_chain_digest": prior,
                "transition_chain_digest": self.chain_digest,
                "response": dict(response),
            }
            response_receipts.append(response)
        return {
            "status": "success",
            "receipts": response_receipts,
            "versions": dict(self.versions),
            "replayed_steps": replayed_steps,
        }

    def close(self) -> dict[str, Any]:
        if self.closed or self.session_id is None:
            raise ActorProtocolError("actor is not live")
        evolving = {
            name: self.tensors[name].detach().cpu()
            for name in sorted(self.versions)
        }
        versions = dict(self.versions)
        constant_versions = {name: 0 for name in sorted(self.constant_names)}
        released = len(self.tensors)
        self.tensors.clear()
        self.closed = True
        return {
            "status": "success",
            "tensors": evolving,
            "versions": versions,
            "constant_versions": constant_versions,
            "released_tensors": released,
            "entries": 0,
        }

    def stats(self) -> dict[str, Any]:
        return {"entries": len(self.tensors), "closed": self.closed}


async def _read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    message_type = struct.unpack("B", await reader.readexactly(1))[0]
    length = struct.unpack(">Q", await reader.readexactly(8))[0]
    if length > MAX_FRAME_BYTES:
        raise ActorProtocolError("actor frame exceeds maximum size")
    return message_type, await reader.readexactly(length)


async def _write_frame(
    writer: asyncio.StreamWriter, message_type: int, payload: bytes
) -> None:
    writer.write(struct.pack("B", message_type) + struct.pack(">Q", len(payload)) + payload)
    await writer.drain()


async def serve_actor(
    *, host: str, port: int, ready_file: Any, final_file: Any
) -> None:
    """Serve one evaluation actor until SIGTERM cancels the task."""
    _configure_numeric_contract()
    state = MatchedActorState(torch.device("cuda:0"))

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                message_type, payload = await _read_frame(reader)
                request = SecureSerializer.deserialize_request(payload)
                request_id = str(request.get("_request_id", "unknown"))
                record_application_frame(
                    endpoint="server",
                    direction="client_to_server",
                    message_type=message_type,
                    serialized_frame_bytes=9 + len(payload),
                    logical_tensor_payload_bytes=tensor_payload_bytes(request),
                    request_id=request_id,
                    category="state_management",
                    frame_sha256=frame_payload_sha256(payload),
                )
                response_type = message_type
                try:
                    if message_type == ACTOR_INIT:
                        response = state.initialize(request)
                    elif message_type == ACTOR_BATCH:
                        response = state.execute_batch(request)
                    elif message_type == ACTOR_CLOSE:
                        response = state.close()
                    else:
                        raise ActorProtocolError("unknown actor message type")
                except ActorTransitionCollisionError as exc:
                    response_type = ACTOR_ERROR
                    response = {
                        "status": "error",
                        "code": "ACTOR_TRANSITION_COLLISION",
                        "message": str(exc),
                    }
                except Exception as exc:
                    response_type = ACTOR_ERROR
                    response = {
                        "status": "error",
                        "code": "ACTOR_PROTOCOL_ERROR",
                        "message": str(exc),
                    }
                response["_request_id"] = request_id
                response_payload = SecureSerializer.serialize_response(response)
                record_application_frame(
                    endpoint="server",
                    direction="server_to_client",
                    message_type=response_type,
                    serialized_frame_bytes=9 + len(response_payload),
                    logical_tensor_payload_bytes=tensor_payload_bytes(response),
                    request_id=request_id,
                    category="state_management",
                    status=str(response.get("status", "unknown")),
                    frame_sha256=frame_payload_sha256(response_payload),
                )
                await _write_frame(writer, response_type, response_payload)
                if message_type == ACTOR_CLOSE and response_type != ACTOR_ERROR:
                    break
        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, host, port)
    ready_file.write_text("ready\n")
    try:
        async with server:
            await server.serve_forever()
    finally:
        final_file.write_text(json.dumps(state.stats(), indent=2, sort_keys=True))


class MatchedActorClient:
    """Blocking persistent client with exact endpoint traffic receipts."""

    def __init__(self, host: str, port: int):
        import socket

        self.socket = socket.create_connection((host, port), timeout=30)
        self.socket.settimeout(120)

    def _read_exact(self, length: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < length:
            chunk = self.socket.recv(length - len(chunks))
            if not chunk:
                raise ActorProtocolError("actor connection closed mid-frame")
            chunks.extend(chunk)
        return bytes(chunks)

    def request(self, message_type: int, request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(request["_request_id"])
        payload = SecureSerializer.serialize_request(request)
        record_application_frame(
            endpoint="client",
            direction="client_to_server",
            message_type=message_type,
            serialized_frame_bytes=9 + len(payload),
            logical_tensor_payload_bytes=tensor_payload_bytes(request),
            request_id=request_id,
            category="state_management",
            frame_sha256=frame_payload_sha256(payload),
        )
        self.socket.sendall(
            struct.pack("B", message_type) + struct.pack(">Q", len(payload)) + payload
        )
        response_type = struct.unpack("B", self._read_exact(1))[0]
        response_length = struct.unpack(">Q", self._read_exact(8))[0]
        if response_length > MAX_FRAME_BYTES:
            raise ActorProtocolError("actor response exceeds maximum size")
        response_payload = self._read_exact(response_length)
        response = SecureSerializer.deserialize_response(response_payload)
        record_application_frame(
            endpoint="client",
            direction="server_to_client",
            message_type=response_type,
            serialized_frame_bytes=9 + len(response_payload),
            logical_tensor_payload_bytes=tensor_payload_bytes(response),
            request_id=request_id,
            category="state_management",
            status=str(response.get("status", "unknown")),
            frame_sha256=frame_payload_sha256(response_payload),
        )
        if response_type == ACTOR_ERROR or response.get("status") != "success":
            if response.get("code") == "ACTOR_TRANSITION_COLLISION":
                raise ActorTransitionCollisionError(str(response.get("message")))
            raise ActorProtocolError(str(response.get("message", "actor error")))
        return response

    def close_transport(self) -> None:
        self.socket.close()
