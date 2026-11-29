"""Persistent centralized TCP control for the complete GPT-2 forward."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import time
import traceback

from .acquire import SNAPSHOT, digest, load, write_json
from .central_protocol import (
    ERROR, REQUEST, RESPONSE, checked_shape, contract_sha256, recv_frame,
    send_frame,
)


CONTRACT = {
    "schema": "djinn.central-transformer-control/1",
    "checkpoint": str(SNAPSHOT),
    "dtype": "float32",
    "attention": "eager",
    "use_cache": False,
    "connection_policy": "one request per TCP connection",
    "request": "contiguous int64 token ids",
    "response": "contiguous float32 full last-position logits",
}
MAX_TOKENS = 64
VOCAB_SIZE = 50257


def _tensor_bytes(value) -> bytes:
    return value.detach().contiguous().cpu().numpy().tobytes()


def _load_ids(torch, metadata, payload):
    if metadata != {
        "contract_sha256": contract_sha256(CONTRACT),
        "dtype": "int64",
        "op": "forward",
        "shape": metadata.get("shape"),
    }:
        raise ValueError("request metadata violates central-control contract")
    shape = checked_shape(metadata["shape"], maximum_elements=MAX_TOKENS)
    if len(payload) != 8 * shape[0] * (shape[1] if len(shape) == 2 else 1):
        raise ValueError("request payload does not match int64 geometry")
    if len(shape) != 2 or shape[0] != 1:
        raise ValueError("only one bounded token sequence is admitted")
    return torch.frombuffer(bytearray(payload), dtype=torch.int64).reshape(shape)


def serve(host, port, output):
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    import torch
    import transformers

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    loaded_started = time.perf_counter_ns()
    model, _ = load(torch, transformers)
    model = model.to("cuda:0")
    torch.cuda.synchronize()
    load_ms = (time.perf_counter_ns() - loaded_started) / 1e6
    stopped = False
    listener = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(128)
    listener.settimeout(0.5)

    def stop(_signum=None, _frame=None):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status = {
        "schema": CONTRACT["schema"], "contract_sha256": contract_sha256(CONTRACT),
        "checkpoint": str(SNAPSHOT), "load_ms": load_ms,
        "pid": os.getpid(), "gpu": torch.cuda.get_device_name(0),
        "requests": 0, "failures": 0,
    }
    write_json(output / "server.json", status)
    print(json.dumps({"status": "ready", "host": host, "port": port, **status}), flush=True)
    try:
        while not stopped:
            try:
                connection, _peer = listener.accept()
            except socket.timeout:
                continue
            accepted_ns = time.perf_counter_ns()
            with connection:
                connection.settimeout(180)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    kind, metadata, payload, request_bytes = recv_frame(connection)
                    received_ns = time.perf_counter_ns()
                    if kind != REQUEST:
                        raise ValueError("expected request frame")
                    ids = _load_ids(torch, metadata, payload).to("cuda:0")
                    decoded_ns = time.perf_counter_ns()
                    with torch.inference_mode():
                        result = model(
                            input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, return_dict=False,
                        )[0][:, -1, :]
                        torch.cuda.synchronize()
                    executed_ns = time.perf_counter_ns()
                    body = _tensor_bytes(result)
                    prepared_ns = time.perf_counter_ns()
                    response_metadata = {
                        "contract_sha256": contract_sha256(CONTRACT),
                        "dtype": "float32", "shape": list(result.shape),
                        "request_bytes": request_bytes,
                        "timings_ms": {
                            "accept_to_receive": (received_ns - accepted_ns) / 1e6,
                            "request_decode_and_h2d": (decoded_ns - received_ns) / 1e6,
                            "gpu_execute_and_sync": (executed_ns - decoded_ns) / 1e6,
                            "response_d2h_and_prepare": (prepared_ns - executed_ns) / 1e6,
                        },
                    }
                    send_frame(connection, RESPONSE, response_metadata, body)
                    status["requests"] += 1
                except (EOFError, ConnectionError):
                    # Readiness probes may disconnect before writing a frame.
                    continue
                except BaseException as error:
                    status["failures"] += 1
                    try:
                        send_frame(connection, ERROR, {"error": str(error)}, b"")
                    except BaseException:
                        pass
    finally:
        listener.close()
        status["stopped"] = True
        status["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
        status["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
        write_json(output / "server.json", status)


def invoke(host, port, ids, timeout=180):
    payload = _tensor_bytes(ids)
    metadata = {
        "contract_sha256": contract_sha256(CONTRACT), "dtype": "int64",
        "op": "forward", "shape": list(ids.shape),
    }
    started_ns = time.perf_counter_ns()
    with socket.create_connection((host, port), timeout=timeout) as connection:
        connected_ns = time.perf_counter_ns()
        connection.settimeout(timeout)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        request_bytes = send_frame(connection, REQUEST, metadata, payload)
        sent_ns = time.perf_counter_ns()
        kind, response, body, response_bytes = recv_frame(connection)
        received_ns = time.perf_counter_ns()
    if kind == ERROR:
        raise RuntimeError(response.get("error", "central control refused request"))
    if kind != RESPONSE or response.get("contract_sha256") != contract_sha256(CONTRACT):
        raise ValueError("invalid central-control response")
    shape = checked_shape(response.get("shape"), maximum_elements=VOCAB_SIZE)
    if shape != (1, VOCAB_SIZE) or response.get("dtype") != "float32" or len(body) != 4 * VOCAB_SIZE:
        raise ValueError("central-control output violates contract")
    import torch
    value = torch.frombuffer(bytearray(body), dtype=torch.float32).reshape(shape)
    timings = {
        "connect": (connected_ns - started_ns) / 1e6,
        "request_send": (sent_ns - connected_ns) / 1e6,
        "response_wait_receive_decode": (received_ns - sent_ns) / 1e6,
        "round_trip": (received_ns - started_ns) / 1e6,
        **{"server_" + key: val for key, val in response["timings_ms"].items()},
    }
    return value, timings, request_bytes, response_bytes


def client(address, reference_path, output, iterations, warmup):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers

    torch.set_num_threads(1)
    _model, ids = load(torch, transformers)
    del _model
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    host, port_text = address.rsplit(":", 1)
    samples, profiles, exact, errors = [], [], [], []
    for index in range(warmup + iterations):
        value, profile, sent, received = invoke(host, int(port_text), ids)
        error = float((value - reference).abs().max())
        if not torch.allclose(value, reference, rtol=1e-4, atol=1e-5):
            raise AssertionError(f"central output mismatch: {error}")
        if index >= warmup:
            samples.append(profile["round_trip"])
            profiles.append({**profile, "request_bytes": sent, "response_bytes": received})
            exact.append(bool(torch.equal(value, reference)))
            errors.append(error)
    write_json(output, {
        "arm": "central", "count": len(samples),
        "median_ms": statistics.median(samples), "max_ms": max(samples),
        "measured_ms": samples, "profiles": profiles,
        "exact": all(exact), "max_abs_error": max(errors),
        "digest": digest(torch, value),
        "cuda_initialized": torch.cuda.is_initialized(),
        "connection_policy": CONTRACT["connection_policy"],
        "contract_sha256": contract_sha256(CONTRACT),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("serve")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", required=True, type=int)
    command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("client")
    command.add_argument("--address", required=True)
    command.add_argument("--reference", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--iterations", type=int, default=4)
    command.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    try:
        if args.mode == "serve":
            serve(args.host, args.port, args.output)
        else:
            client(args.address, args.reference, args.output, args.iterations, args.warmup)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
