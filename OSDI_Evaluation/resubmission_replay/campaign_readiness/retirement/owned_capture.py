"""Opt-in qualification observer; never installed by the legacy experiment.

Retain actual receive destinations, not a reserialization of decoded values.
Receive hashing is deliberately enabled and charged to the instrumented endpoint.
Persist only after service close. A new experiment scope must declare this cost.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

SCHEMA = "r9ak-owned-wire-capture/2"


class ReceiveCapture:
    def __init__(self):
        self.pending = {}
        self.failed_requests = 0
        self.active_request = False

    @contextmanager
    def install(self):
        from djinn.wire import owned_response as wire
        current = ContextVar("retirement_receive_capture", default=None)
        original_into, original_request = wire._BodyReader.into, wire.request_owned_model

        async def into(reader, buffer):
            state = current.get()
            if state is None:
                raise RuntimeError("unattributed model body in qualification observer")
            if state[0] is None:
                state[0] = reader
            if state[0] is not reader:
                raise RuntimeError("multiple model bodies for one request")
            await original_into(reader, buffer)
            state[1].append(memoryview(buffer).cast("B").toreadonly())

        async def request(*args, **kwargs):
            if current.get() is not None or self.pending or self.active_request:
                self.failed_requests += 1
                raise RuntimeError("qualification requires capture before next request")
            state = [None, []]
            token = current.set(state)
            self.active_request = True
            try:
                kwargs["hash_frame"] = True
                kind, response = await original_request(*args, **kwargs)
                if kind != 6 or not isinstance(response, wire.OwnedModelResponse):
                    raise RuntimeError("qualification requires a complete model response")
                if sum(v.nbytes for v in state[1]) != response.wire_body_bytes:
                    raise RuntimeError("received body coverage differs")
                self.pending[id(response)] = (response, tuple(state[1]))
                return kind, response
            except BaseException:
                self.failed_requests += 1
                raise
            finally:
                current.reset(token)
                self.active_request = False

        with patch.object(wire._BodyReader, "into", into), patch.object(wire, "request_owned_model", request):
            yield self

    def save(self, response, directory, stem):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
            raise ValueError("unsafe capture filename")
        pair = self.pending.get(id(response))
        if pair is None or pair[0] is not response:
            raise RuntimeError("no received body for this response")
        start = time.monotonic_ns()
        _, views = pair
        size = sum(v.nbytes for v in views)
        received = hashlib.sha256(size.to_bytes(8, "big"))
        for view in views:
            received.update(view)
        if received.hexdigest() != response.frame_sha256:
            raise RuntimeError("received storage changed before post-close capture")
        path = Path(directory) / (stem + ".received-wire")
        plain, written = hashlib.sha256(), hashlib.sha256(size.to_bytes(8, "big"))
        with path.open("xb") as stream:
            for view in views:
                if stream.write(view) != view.nbytes:
                    raise IOError("short evidence write")
                plain.update(view)
                written.update(view)
        if written.hexdigest() != response.frame_sha256:
            raise RuntimeError("received storage changed while saving")
        del self.pending[id(response)]
        return dict(file=path.name, bytes=size, sha256=plain.hexdigest(),
            received_frame_sha256=response.frame_sha256, message_type=6,
            start_ns=start, end_ns=time.monotonic_ns())


@contextmanager
def owned_responses(out):
    """Adapter for the shared public client; new scope/reader required to launch."""
    from djinn.core import enhanced_model_manager as managers
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    from djinn.wire.owned_response import OwnedModelResponse
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    original_manager, original_encode = managers.get_model_manager, public._encode_complete
    original_decode = Codec.deserialize_execute_response
    waiting, saved, rows, failure = [], [], [], None
    capture = ReceiveCapture()

    def manager(*args, **kwargs):
        value = original_manager(*args, **kwargs)
        coordinator = value.coordinator
        if coordinator is not None and not any(c is coordinator for c, _ in saved):
            original_send = coordinator._send_tcp_request
            async def send(address, kind, payload, *args, **kwargs):
                response = await original_send(address, kind, payload, *args, **kwargs)
                if int(kind) == 6:
                    if waiting:
                        raise RuntimeError("uncaptured previous owned response")
                    waiting.append(response)
                return response
            saved.append((coordinator, original_send))
            coordinator._send_tcp_request = send
        return value

    def decode(payload):
        if isinstance(payload, OwnedModelResponse):
            if id(payload) not in capture.pending:
                raise RuntimeError("owned decode lacks receive evidence")
            return payload.result, payload.metrics, payload.status, payload.message
        return original_decode(payload)

    def encode(value, directory, stem, tensors=None):
        encoded = original_encode(value, directory, stem, tensors)
        if tensors is None:
            if len(waiting) != 1 or not isinstance(value, dict):
                raise RuntimeError("post-close capture lacks one owned response")
            kind, payload = waiting[0]
            if int(kind) != value.get("message_type") or not isinstance(payload, OwnedModelResponse):
                raise RuntimeError("owned response identity/type differs")
            receipt = capture.save(payload, directory, stem)
            waiting.pop()
            rows.append(receipt)
            encoded["owned_wire_receipt"] = receipt
        return encoded

    try:
        with capture.install(), patch.object(managers, "get_model_manager", manager), \
             patch.object(public, "_encode_complete", encode), \
             patch.object(Codec, "deserialize_execute_response", staticmethod(decode)):
            yield
            if waiting or capture.pending or capture.failed_requests:
                raise RuntimeError("qualification has incomplete/failed receive evidence")
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        for coordinator, method in saved:
            coordinator._send_tcp_request = method
        restored = (managers.get_model_manager is original_manager and public._encode_complete is original_encode
            and Codec.deserialize_execute_response is original_decode
            and all(c._send_tcp_request is method for c, method in saved))
        report = dict(schema=SCHEMA, responses=rows, pending_responses=len(capture.pending),
            adapters_restored=restored, failure=failure, failed_requests=capture.failed_requests,
            hash_during_receive=True,
            scope="actual receive destinations retained; post-close persistence; instrumented qualification only")
        with (Path(out) / "owned_response_capture.json").open("x") as stream:
            json.dump(report, stream, indent=2)
