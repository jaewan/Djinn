"""CPU offer clock and normal model-step client for the two-host experiment."""

import asyncio
import hashlib
import json
import socket
import sys
import struct
import time
import threading
from types import SimpleNamespace

PORT = 27553
OUTPUT_LOCK = threading.Lock()


def emit(event, **fields):
    with OUTPUT_LOCK:
        print(
            json.dumps(
                dict(event=event, clock=time.monotonic(), **fields), separators=(",", ":"), allow_nan=False
            ),
            flush=True,
        )


def call(data):
    with socket.create_connection(("127.0.0.1", PORT), timeout=240) as conn, conn.makefile("rwb") as stream:
        stream.write(json.dumps(data, separators=(",", ":")).encode() + b"\n")
        stream.flush()
        answer = json.loads(stream.readline())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer


def call_answer(data):
    from djinn.core.model_execution_serializer import ModelExecutionSerializer

    with socket.create_connection(("127.0.0.1", PORT), timeout=240) as conn, conn.makefile("rwb") as stream:
        stream.write(json.dumps(data, separators=(",", ":")).encode() + b"\n")
        stream.flush()
        header = stream.read(9)
        if len(header) != 9:
            raise ConnectionError("incomplete answer header")
        length = struct.unpack(">Q", header[1:])[0]
        body = stream.read(length)
        if len(body) != length:
            raise ConnectionError("incomplete answer body")
    output, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(body)
    if status != "success":
        raise RuntimeError(message)
    return output, metrics, len(header) + len(body)


async def rpc(op, data):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType
    from runners.djinn.runner import raw_rpc

    kind, raw = await asyncio.to_thread(raw_rpc, PORT, op, SecureSerializer.serialize_request(data), 150)
    reply = SecureSerializer.deserialize_response(raw)
    if kind == MessageType.ERROR or reply.get("status") == "error":
        raise RuntimeError(str(reply))
    return reply


class Route:
    def __init__(self):
        self.workers = SimpleNamespace(
            resolve=lambda _: SimpleNamespace(worker_id="default"), endpoints=lambda: ("default",)
        )

    def _address_for(self, _):
        return ("127.0.0.1", PORT)

    async def _query_remote_capabilities(self, _):
        from djinn.wire.transport.protocol import MessageType

        return await rpc(
            MessageType.GET_CAPABILITIES, {"protocol_min_version": 0, "protocol_max_version": 99}
        )

    async def _send_tcp_request(self, address, op, payload, **kw):
        from runners.djinn.runner import raw_rpc

        self.last_send = time.monotonic()
        kind, body = await asyncio.to_thread(raw_rpc, PORT, op, payload, 150)
        self.last_receive = time.monotonic()
        self.response_bytes = len(body) + 9
        return kind, body


async def step_client(sid):
    from djinn.core.model_step_client import ModelStepClient

    return await ModelStepClient.connect(Route(), sid, 1)


async def step(client, ids, choices=None):
    import torch

    output, meta = await client.execute(
        "llama3-8b",
        {"input_ids": torch.tensor([ids])},
        phase="prefill",
        options={"logits_reduction": "last_token"},
    )
    values = (output["output"] if isinstance(output, dict) else output).reshape(-1)
    assert values.numel() == 128256
    return dict(
        digest=hashlib.sha256(values.float().numpy().tobytes()).hexdigest(),
        letter="ABCD"[values[choices].argmax().item()] if choices else None,
        version=client.version,
        hit=bool(meta.get("public_prefix_hit")),
        parks=meta.get("pressure_parked", []),
    )


async def close(sid):
    from djinn.wire.transport.protocol import MessageType

    return await rpc(MessageType.CLOSE_SESSION, dict(session_id=sid, epoch=1))


if __name__ == "__main__":
    emit("client", host=socket.gethostname(), action=sys.argv[1])
    if sys.argv[1] == "guardrails":
        from guardrails import main

        asyncio.run(main(sys.argv[1:]))
    elif sys.argv[1] == "witness":
        from witness import main

        asyncio.run(main(sys.argv[1:]))
    elif sys.argv[1] == "dispatch":
        from dispatch_experiment import main

        asyncio.run(main(sys.argv[1:]))
    elif sys.argv[1] in ("calibration", "prototype"):
        from prototype_experiment import main

        asyncio.run(main(sys.argv[1:]))
    elif sys.argv[1] in ("factorial", "qualification", "power-dev"):
        from answer_experiment import main

        asyncio.run(main(sys.argv[1:]))
    else:
        from quality_client import main

        asyncio.run(main(sys.argv[1:]))
