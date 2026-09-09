"""First measured comparison of state-management mechanisms.

The mechanism side is done: designated state can be parked and consumed in place
on the worker. What was missing is the comparison that makes it a claim, because
nothing here had ever been measured against the alternatives an application could
implement itself.

Arms, all through the public API, same worker, same state size, same workload:

``resident``
    Never signal a phase. State stays on the worker device for the whole idle
    interval. The no-reclamation reference.

``djinn_park``
    ``signal_phase("IO_WAIT")`` at idle start and ``"COMPUTE")`` at resume, so the
    worker parks to host memory and restores in place. Consumption uses
    ``as_lazy()``, so the value never crosses to the client.

``client_offload``
    What an application can already do without Djinn's policy: ``read()`` the
    value to the client and ``close()`` the handle at idle start, then
    ``persist()`` it again at resume. Same reclamation goal, but the bytes make a
    round trip through the client.

A fourth arm the plan asks for -- discard and recompute *on the worker* -- is NOT
implemented, because there is no primitive to persist the result of a worker-side
computation: recomputation would have to round-trip through the client and would
therefore measure ``client_offload`` plus arithmetic, not recomputation. That gap
is the honest reason this is a three-arm comparison.

Reported per arm: per-round resume latency (time from the end of the idle
interval to holding a correct result), state bytes crossing the client boundary,
total wall time, and worker GPU memory sampled across the run.

Scope, stated up front: ONE client, ONE state tensor, a short idle interval, and
GPU memory sampled with nvidia-smi (so it covers the whole worker process, not
just designated state). This is a first measurement, not a paper table. A paper
number needs the exclusive host-performance lock, an idle second GPU, several
state sizes and idle durations, repetitions, and the measured pinned-H2D ceiling.

Run as:

    flock -x /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_state_baselines.py --report <dir>
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os

import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SERVER_CONTROL_PORT = 15938
SERVER_DATA_PORT = 15939
CLIENT_CONTROL_PORT = 15948
CLIENT_DATA_PORT = 15949
ACTOR_PORT = 15950

ARMS = ("resident", "djinn_park", "client_offload", "server_local_pinned_host")


def canonical_tensor_receipt(tensor):
    """Return the complete byte/value identity used by the repaired oracle."""
    import torch

    if not torch.is_tensor(tensor):
        raise TypeError("canonical tensor receipt requires a torch.Tensor")
    tensor = tensor.detach().to("cpu").contiguous()
    return {
        "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "layout": str(tensor.layout),
        "element_count": int(tensor.numel()),
        "is_contiguous": bool(tensor.is_contiguous()),
    }


def exact_tensor_checkpoint(actual, expected):
    """Check every element and canonical byte, never a prefix sample."""
    import torch

    actual_receipt = canonical_tensor_receipt(actual)
    expected_receipt = canonical_tensor_receipt(expected)
    actual_receipt["expected_sha256"] = expected_receipt["sha256"]
    actual_receipt["torch_equal_native_reference"] = bool(torch.equal(actual, expected))
    actual_receipt["digest_matches_expected"] = (
        actual_receipt["sha256"] == expected_receipt["sha256"]
    )
    actual_receipt["complete"] = bool(
        actual_receipt["torch_equal_native_reference"]
        and actual_receipt["digest_matches_expected"]
        and actual_receipt["shape"] == expected_receipt["shape"]
        and actual_receipt["dtype"] == expected_receipt["dtype"]
        and actual_receipt["stride"] == expected_receipt["stride"]
        and actual_receipt["layout"] == expected_receipt["layout"]
        and actual_receipt["element_count"] == expected_receipt["element_count"]
    )
    return actual_receipt


SERVER_CODE = r'''
import asyncio, json, os, time


async def _actor_server(port):
    """Fixed-function semantically matched pinned-host baseline.

    Its wire protocol is intentionally fixture-specific: a contiguous fp32
    seed, phase-directed pinned-host park/restore, full `state * 2` result,
    full-state read, and close.  It is not Djinn and is not a runtime feature.
    """
    import torch
    actor = {"device": None, "host": None, "sequence": 0}

    async def serve(reader, writer):
        try:
            operation = await reader.readexactly(1)
            length = int.from_bytes(await reader.readexactly(8), "big")
            payload = await reader.readexactly(length)
            actor["sequence"] += 1
            traffic_request_id = f"{operation.decode()}:{actor['sequence']}"
            from djinn.wire.traffic_accounting import frame_payload_sha256, record_application_frame
            category = "state_management" if operation in {b"I", b"P", b"U", b"R", b"X"} else "control"
            record_application_frame(
                endpoint="server", direction="client_to_server", message_type=0xA0,
                serialized_frame_bytes=1 + 8 + len(payload), logical_tensor_payload_bytes=(len(payload) if operation == b"I" else 0),
                category=category, request_id=traffic_request_id,
                frame_sha256=frame_payload_sha256(payload),
            )
            if operation == b"I":
                actor["device"] = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone().cuda()
                actor["host"] = None
                response = b""
            elif operation == b"P":
                if actor["device"] is None:
                    raise RuntimeError("actor has no resident state to park")
                actor["host"] = actor["device"].detach().to("cpu").pin_memory()
                actor["device"] = None
                response = b""
            elif operation == b"U":
                if actor["device"] is None:
                    if actor["host"] is None:
                        raise RuntimeError("actor has no parked state to restore")
                    actor["device"] = actor["host"].cuda()
                    actor["host"] = None
                response = b""
            elif operation == b"C":
                if actor["device"] is None:
                    raise RuntimeError("actor compute requires resident state")
                response = (actor["device"] * 2).detach().to("cpu").contiguous().numpy().tobytes()
            elif operation == b"R":
                source = actor["device"] if actor["device"] is not None else actor["host"]
                if source is None:
                    raise RuntimeError("actor has no state to read")
                response = source.detach().to("cpu").contiguous().numpy().tobytes()
            elif operation == b"X":
                actor["device"] = actor["host"] = None
                response = b""
            else:
                raise ValueError("unknown actor operation")
            response_category = "returned_result" if operation == b"C" else category
            record_application_frame(
                endpoint="server", direction="server_to_client", message_type=0xA0,
                serialized_frame_bytes=1 + 8 + len(response), logical_tensor_payload_bytes=(len(response) if operation in {b"C", b"R"} else 0),
                category=response_category, request_id=traffic_request_id, status="success",
                frame_sha256=frame_payload_sha256(response),
            )
            writer.write(b"S" + len(response).to_bytes(8, "big") + response)
            await writer.drain()
        except Exception as exc:
            data = str(exc).encode()
            writer.write(b"E" + len(data).to_bytes(8, "big") + data)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    return await asyncio.start_server(serve, "127.0.0.1", port)

async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({
        "torch_cuda_devices": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
    }), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="asplos-state-baselines",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    actor_server = await _actor_server(int(os.environ["ACTOR_PORT"]))

    # Sample from INSIDE the worker. nvidia-smi shows the process reservation,
    # which the caching allocator retains after a free, so it structurally cannot
    # observe parking. memory_allocated is what actually frees room for another
    # session's tensors in this same worker.
    import threading

    def sample_worker_memory():
        from djinn.server.persistent_state_store import get_persistent_state_store

        while True:
            try:
                store_stats = get_persistent_state_store().stats()
                print("SAMPLE=" + json.dumps({
                    "t": time.time(),
                    "allocated_mib": torch.cuda.memory_allocated() / (1024 * 1024),
                    "reserved_mib": torch.cuda.memory_reserved() / (1024 * 1024),
                    "state_resident_mib": store_stats.get("resident_bytes", 0) / (1024 * 1024),
                    "state_parked_mib": store_stats.get("parked_bytes", 0) / (1024 * 1024),
                }), flush=True)
            except Exception:
                pass
            time.sleep(0.1)

    threading.Thread(target=sample_worker_memory, daemon=True).start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "1800")))
    finally:
        actor_server.close()
        await actor_server.wait_closed()
        await server.stop()

asyncio.run(main())
'''


CLIENT_CODE = r'''
import hashlib, json, os, socket, sys, time
from importlib.abc import MetaPathFinder


class Sentinel(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch
import djinn

arm = os.environ["ARM"]
rounds = int(os.environ["ROUNDS"])
idle_seconds = float(os.environ["IDLE_SECONDS"])
elements = int(os.environ["ELEMENTS"])
seed = 3.0

report = {"arm": arm, "rounds": [], "phases": [], "state_management_payload_bytes": 0}


def mark(event):
    report["phases"].append({"event": event, "t": time.time()})


if arm != "server_local_pinned_host":
    djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)

value = torch.full((elements,), seed)
state_bytes = value.numel() * value.element_size()
report["state_bytes"] = state_bytes
expected_result_digest = os.environ["EXPECTED_RESULT_SHA256"]
expected_state_digest = os.environ["EXPECTED_STATE_SHA256"]


def tensor_receipt(tensor):
    """Complete canonical evidence; no sampled-prefix oracle is permitted."""
    tensor = tensor.detach().to("cpu").contiguous()
    return {
        "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "layout": str(tensor.layout),
        "element_count": int(tensor.numel()),
        "is_contiguous": bool(tensor.is_contiguous()),
    }


actor_request_sequence = 0


def actor_request(operation, payload=b""):
    global actor_request_sequence
    actor_request_sequence += 1
    traffic_request_id = f"{operation.decode()}:{actor_request_sequence}"
    def recv_exact(conn, count):
        chunks = []
        while count:
            chunk = conn.recv(count)
            if not chunk:
                raise RuntimeError("actor closed response early")
            chunks.append(chunk)
            count -= len(chunk)
        return b"".join(chunks)

    address = os.environ["ACTOR_ADDRESS"].rsplit(":", 1)
    from djinn.wire.traffic_accounting import frame_payload_sha256, record_application_frame
    category = "state_management" if operation in {b"I", b"P", b"U", b"R", b"X"} else "control"
    record_application_frame(
        endpoint="client", direction="client_to_server", message_type=0xA0,
        serialized_frame_bytes=1 + 8 + len(payload), logical_tensor_payload_bytes=(len(payload) if operation == b"I" else 0),
        category=category, request_id=traffic_request_id,
        frame_sha256=frame_payload_sha256(payload),
    )
    with socket.create_connection((address[0], int(address[1])), timeout=300) as conn:
        conn.sendall(operation + len(payload).to_bytes(8, "big") + payload)
        kind = recv_exact(conn, 1)
        length = int.from_bytes(recv_exact(conn, 8), "big")
        response = recv_exact(conn, length)
    if kind != b"S":
        raise RuntimeError(response.decode(errors="replace"))
    record_application_frame(
        endpoint="client", direction="server_to_client", message_type=0xA0,
        serialized_frame_bytes=1 + 8 + len(response), logical_tensor_payload_bytes=(len(response) if operation in {b"C", b"R"} else 0),
        category=("returned_result" if operation == b"C" else category),
        request_id=traffic_request_id, status="success",
        frame_sha256=frame_payload_sha256(response),
    )
    return response

if arm == "server_local_pinned_host":
    actor_request(b"I", value.numpy().tobytes())
else:
    handle = djinn.persist(value, name="baseline-" + arm)
# Bytes the client pushed to create the state (all arms pay this once).
report["state_management_payload_bytes"] += state_bytes
mark("ready")

carried = value  # only client_offload needs to hold the value locally

for round_index in range(rounds):
    # --- idle interval -------------------------------------------------------
    mark("idle_start_%d" % round_index)
    if arm == "djinn_park":
        djinn.signal_phase("IO_WAIT")
    elif arm == "client_offload":
        # The application pulls its state back and frees the worker's copy.
        carried = handle.read()
        report["state_management_payload_bytes"] += state_bytes
        handle.close()
    elif arm == "server_local_pinned_host":
        actor_request(b"P")
    # "resident" does nothing: its state stays on the device.

    time.sleep(idle_seconds)
    mark("idle_end_%d" % round_index)

    # --- resume, timed in two separable phases -------------------------------
    # The first measurement folded RESTORE (getting state back onto the GPU) and
    # RESULT (compute + transfer the state to the client) into one number, and the
    # 512 MiB transfer dominated so every arm landed near 3.1 s. RESTORE is the
    # only phase where the arms differ; RESULT is a ~equal shared tail (all arms
    # move the same bytes). So we time them apart -- which isolates RESTORE without
    # needing a server-side slice of the result (the subgraph executor supports
    # only matmul/add/mul/gelu/attention; a slice is unsupported and, worse, the
    # worker hangs on it rather than refusing -- see FINDING in the commit msg).
    #
    # RESTORE: resume action alone.
    #   djinn_park:     COMPUTE is acked in a synchronous client, so its return
    #                   means the host->GPU restore has completed.
    #   client_offload: re-persist uploads the client's copy back to the worker.
    #   resident:       nothing -- its state never left the device.
    restore_start = time.perf_counter()
    if arm == "djinn_park":
        djinn.signal_phase("COMPUTE")
    elif arm == "client_offload":
        handle = djinn.persist(carried, name="baseline-" + arm)
        report["state_management_payload_bytes"] += state_bytes
    elif arm == "server_local_pinned_host":
        actor_request(b"U")
    restore_ms = (time.perf_counter() - restore_start) * 1000.0
    mark("restored_%d" % round_index)

    # RESULT: compute (*2) + transfer the full state back for the correctness
    # check. Shared across arms; measured separately so it no longer masks RESTORE.
    result_start = time.perf_counter()
    if arm == "server_local_pinned_host":
        result = torch.frombuffer(bytearray(actor_request(b"C")), dtype=torch.float32).clone()
    else:
        result = (handle.as_lazy() * 2).materialize()
    result_ms = (time.perf_counter() - result_start) * 1000.0
    resume_ms = restore_ms + result_ms  # original combined metric, retained
    mark("resumed_%d" % round_index)

    result_receipt = tensor_receipt(result)
    result_receipt["expected_sha256"] = expected_result_digest
    result_receipt["torch_equal_native_reference"] = bool(
        torch.equal(result, torch.full_like(result, seed * 2))
    )
    result_receipt["digest_matches_expected"] = (
        result_receipt["sha256"] == expected_result_digest
    )
    report["rounds"].append({
        "round": round_index,
        "restore_ms": round(restore_ms, 3),
        "result_ms": round(result_ms, 3),
        "resume_ms": round(resume_ms, 3),
        "correct": bool(
            result_receipt["torch_equal_native_reference"]
            and result_receipt["digest_matches_expected"]
            and result_receipt["element_count"] == elements
        ),
        "result": result_receipt,
    })

if arm == "server_local_pinned_host":
    final_state = torch.frombuffer(bytearray(actor_request(b"R")), dtype=torch.float32).clone()
else:
    final_state = handle.read()
final_state_receipt = tensor_receipt(final_state)
final_state_receipt["expected_sha256"] = expected_state_digest
final_state_receipt["torch_equal_declared_seed"] = bool(torch.equal(final_state, value))
final_state_receipt["digest_matches_expected"] = (
    final_state_receipt["sha256"] == expected_state_digest
)
report["final_state"] = final_state_receipt
if arm == "server_local_pinned_host":
    actor_request(b"X")
else:
    handle.close()
mark("done")

def _median(key):
    xs = [e[key] for e in report["rounds"] if key in e]
    return round(statistics.median(xs), 3) if xs else None

resume_times = [entry["resume_ms"] for entry in report["rounds"]]
report["resume_ms_median"] = round(statistics.median(resume_times), 3) if resume_times else None
report["resume_ms_max"] = round(max(resume_times), 3) if resume_times else None
# RESTORE is the phase that separates the arms; RESULT is the shared transfer tail.
report["restore_ms_median"] = _median("restore_ms")
report["result_ms_median"] = _median("result_ms")
report["all_correct"] = bool(
    all(entry["correct"] for entry in report["rounds"])
    and final_state_receipt["torch_equal_declared_seed"]
    and final_state_receipt["digest_matches_expected"]
)
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''
CLIENT_CODE = "import statistics\n" + CLIENT_CODE


class GpuSampler(threading.Thread):
    """Sample worker GPU memory so reclamation during idle is visible.

    nvidia-smi covers the whole worker process, not just designated state, so
    treat these as a floor on what parking reclaims rather than an attribution.
    """

    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list = []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        "0",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if out.returncode == 0:
                    self.samples.append((time.time(), int(out.stdout.strip().splitlines()[0])))
            except Exception:
                pass  # a dropped sample must not end the measurement
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()


def _window_stats(samples, start, end):
    inside = [mb for t, mb in samples if start <= t <= end]
    if not inside:
        return None
    return {"min_mib": min(inside), "max_mib": max(inside), "samples": len(inside)}


def _load_traffic_receipts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def reconcile_traffic(client_receipts: list[dict], server_receipts: list[dict]) -> dict:
    """Compare exactly the application frames observed on both endpoints."""
    identity_fields = (
        "direction",
        "message_type",
        "category",
        "serialized_frame_bytes",
        "logical_tensor_payload_bytes",
        "request_id",
        "attempt_id",
        "frame_sha256",
    )

    def frame_identity(receipt):
        # Endpoint and observation time necessarily differ. Every wire-level
        # identity/fact must agree, including the optional content digest used by
        # the upgraded protocol.
        return tuple(receipt.get(field) for field in identity_fields)

    def identity_record(identity, count):
        return {**dict(zip(identity_fields, identity)), "count": count}

    def duplicate_records(receipts):
        seen = set()
        duplicates = []
        for receipt in receipts:
            # A monotonic observation timestamp cannot distinguish a retranscribed
            # receipt from another wire frame. Use the stable attempt/frame facts.
            canonical = frame_identity(receipt)
            if canonical in seen:
                duplicates.append(receipt)
            seen.add(canonical)
        return duplicates

    def selected_identities(receipts, endpoint, direction):
        return Counter(
            frame_identity(receipt)
            for receipt in receipts
            if receipt.get("endpoint") == endpoint
            and receipt.get("direction") == direction
        )

    def totals(receipts, endpoint, direction):
        selected = [
            receipt for receipt in receipts
            if receipt["endpoint"] == endpoint and receipt["direction"] == direction
        ]
        categories = sorted({r["category"] for r in selected})
        return {
            "frames": len(selected),
            "serialized_frame_bytes": sum(r["serialized_frame_bytes"] for r in selected),
            "logical_tensor_payload_bytes": sum(
                r["logical_tensor_payload_bytes"] for r in selected
            ),
            "by_category": {
                category: {
                    "frames": sum(r["category"] == category for r in selected),
                    "serialized_frame_bytes": sum(
                        r["serialized_frame_bytes"] for r in selected
                        if r["category"] == category
                    ),
                    "logical_tensor_payload_bytes": sum(
                        r["logical_tensor_payload_bytes"] for r in selected
                        if r["category"] == category
                    ),
                }
                for category in categories
            },
        }

    client_sent = totals(client_receipts, "client", "client_to_server")
    server_received = totals(server_receipts, "server", "client_to_server")
    server_sent = totals(server_receipts, "server", "server_to_client")
    client_received = totals(client_receipts, "client", "server_to_client")
    pairs = {
        "client_sent_server_received": (
            client_sent,
            server_received,
            selected_identities(client_receipts, "client", "client_to_server"),
            selected_identities(server_receipts, "server", "client_to_server"),
        ),
        "server_sent_client_received": (
            server_sent,
            client_received,
            selected_identities(server_receipts, "server", "server_to_client"),
            selected_identities(client_receipts, "client", "server_to_client"),
        ),
    }
    duplicate_receipts = {
        "client": duplicate_records(client_receipts),
        "server": duplicate_records(server_receipts),
    }
    matches = {
        name: left["frames"] > 0
        and right["frames"] > 0
        and left == right
        and left_frames == right_frames
        for name, (left, right, left_frames, right_frames) in pairs.items()
    }
    frame_mismatches = {
        name: {
            "missing_from_right": [
                identity_record(identity, count)
                for identity, count in (left_frames - right_frames).items()
            ],
            "extra_on_right": [
                identity_record(identity, count)
                for identity, count in (right_frames - left_frames).items()
            ],
        }
        for name, (_left, _right, left_frames, right_frames) in pairs.items()
    }
    return {
        "boundary": "serialized application frames; excludes NIC/TCP/TLS/kernel bytes",
        "client_sent": client_sent,
        "server_received": server_received,
        "server_sent": server_sent,
        "client_received": client_received,
        "duplicate_receipts": duplicate_receipts,
        "frame_mismatches": frame_mismatches,
        "matches": matches,
        "reconciled": bool(
            all(matches.values())
            and not duplicate_receipts["client"]
            and not duplicate_receipts["server"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--idle-seconds", type=float, default=2.0)
    parser.add_argument(
        "--mib", type=int, default=64, help="state size in MiB (float32)"
    )
    parser.add_argument(
        "--arm",
        choices=ARMS,
        default=None,
        help="run exactly one arm in this fresh worker generation",
    )
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--client-python",
        default=os.environ.get("DJINN_STATE_BASELINE_CLIENT_PYTHON", sys.executable),
        help="CPU-only client interpreter; defaults only for local diagnostics",
    )
    args = parser.parse_args()

    recorded_root = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    report_dir = (
        Path(args.report)
        if args.report
        else Path(recorded_root) / "application"
        if recorded_root
        else REPO_ROOT / "artifacts/asplos/state_baselines_scratch"
    )
    report_dir.mkdir(parents=True, exist_ok=False)
    client_traffic_path = report_dir / "client_traffic.jsonl"
    server_traffic_path = report_dir / "server_traffic.jsonl"
    elements = args.mib * 1024 * 1024 // 4

    # Ordinary-PyTorch application behavior, recorded independently from all
    # remote arms.  Hash the complete result so the local reference is not a
    # sample-based oracle.
    import torch

    local_value = torch.full((elements,), 3.0, dtype=torch.float32)
    local_result = local_value * 2
    local_reference = {
        "shape": list(local_result.shape),
        "dtype": str(local_result.dtype),
        "stride": list(local_result.stride()),
        "layout": str(local_result.layout),
        "element_count": int(local_result.numel()),
        "sha256": hashlib.sha256(local_result.numpy().tobytes()).hexdigest(),
        "correct": bool(torch.all(local_result == 6.0)),
    }
    local_state = torch.full((elements,), 3.0, dtype=torch.float32)
    local_state_reference = {
        "shape": list(local_state.shape),
        "dtype": str(local_state.dtype),
        "stride": list(local_state.stride()),
        "layout": str(local_state.layout),
        "element_count": int(local_state.numel()),
        "sha256": hashlib.sha256(local_state.numpy().tobytes()).hexdigest(),
        "correct": bool(torch.all(local_state == 3.0)),
    }
    del local_result, local_value, local_state

    base = os.environ.copy()
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"

    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "HOLD_SECONDS": "1800",
            "ACTOR_PORT": str(ACTOR_PORT),
            "DJINN_TRAFFIC_RECEIPTS_PATH": str(server_traffic_path),
        }
    )
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER_CODE],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=server_env,
        cwd=str(REPO_ROOT),
    )

    summary: dict = {
        "state_mib": args.mib,
        "rounds": args.rounds,
        "idle_seconds": args.idle_seconds,
        "server_cuda_visible_devices": args.server_cuda,
        "local_reference": local_reference,
        "local_state_reference": local_state_reference,
        "arms": {},
    }

    sampler = GpuSampler()
    try:
        deadline = time.time() + 240
        ready = False
        while time.time() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            if line.startswith("SERVER_INFO="):
                summary["server_info"] = json.loads(line[len("SERVER_INFO="):])
            if "SERVER_READY" in line:
                ready = True
                break
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server did not become ready"
            (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            return 2

        worker_samples = []

        def drain_server_stdout():
            for line in server.stdout:
                if line.startswith("SAMPLE="):
                    try:
                        worker_samples.append(json.loads(line[len("SAMPLE="):]))
                    except Exception:
                        pass

        threading.Thread(target=drain_server_stdout, daemon=True).start()
        sampler.start()
        baseline_mib = None
        time.sleep(1.0)
        if sampler.samples:
            baseline_mib = sampler.samples[-1][1]
        summary["worker_baseline_mib"] = baseline_mib

        arms = (args.arm,) if args.arm is not None else ARMS
        summary["requested_arms"] = list(arms)
        for arm in arms:
            client_env = dict(base)
            client_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "",
                    "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
                    "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
                    "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                    "ACTOR_ADDRESS": f"127.0.0.1:{ACTOR_PORT}",
                    "ARM": arm,
                    "ROUNDS": str(args.rounds),
                    "IDLE_SECONDS": str(args.idle_seconds),
                    "ELEMENTS": str(elements),
                    "EXPECTED_RESULT_SHA256": local_reference["sha256"],
                    "EXPECTED_STATE_SHA256": local_state_reference["sha256"],
                    "DJINN_TRAFFIC_RECEIPTS_PATH": str(client_traffic_path),
                }
            )
            started = time.time()
            proc = subprocess.run(
                [args.client_python, "-c", CLIENT_CODE],
                capture_output=True,
                text=True,
                timeout=1800,
                env=client_env,
                cwd=str(REPO_ROOT),
            )
            wall = time.time() - started
            arm_report = None
            for line in proc.stdout.splitlines():
                if line.startswith("CLIENT_REPORT="):
                    arm_report = json.loads(line[len("CLIENT_REPORT="):])
            entry = {
                "returncode": proc.returncode,
                "wall_seconds": round(wall, 3),
                "report": arm_report,
            }
            if proc.returncode != 0:
                entry["stderr_tail"] = proc.stderr[-3000:]
            if arm_report:
                # Memory during each idle window: the floor is what got reclaimed.
                idles = []
                phases = {p["event"]: p["t"] for p in arm_report["phases"]}
                for index in range(args.rounds):
                    start = phases.get(f"idle_start_{index}")
                    end = phases.get(f"idle_end_{index}")
                    if start and end:
                        stats = _window_stats(sampler.samples, start, end)
                        if stats:
                            idles.append(stats)
                if idles:
                    entry["idle_gpu_min_mib"] = min(s["min_mib"] for s in idles)
                    entry["idle_gpu_max_mib"] = max(s["max_mib"] for s in idles)
                # Worker-side view: what parking actually frees for other sessions.
                idle_alloc = []
                idle_state_resident = []
                for index in range(args.rounds):
                    start = phases.get(f"idle_start_{index}")
                    end = phases.get(f"idle_end_{index}")
                    if not (start and end):
                        continue
                    window = [s for s in worker_samples if start <= s["t"] <= end]
                    if window:
                        idle_alloc.append(min(s["allocated_mib"] for s in window))
                        idle_state_resident.append(
                            min(s["state_resident_mib"] for s in window)
                        )
                if idle_alloc:
                    entry["idle_allocated_min_mib"] = round(min(idle_alloc), 1)
                    entry["idle_state_resident_min_mib"] = round(min(idle_state_resident), 1)
                active = [
                    s for s in worker_samples
                    if phases.get("ready", 0) <= s["t"] <= phases.get("done", 0)
                ]
                if active:
                    entry["peak_allocated_mib"] = round(max(s["allocated_mib"] for s in active), 1)
            summary["arms"][arm] = entry
            # Let the worker settle so one arm's memory does not colour the next.
            time.sleep(2.0)
    finally:
        sampler.stop()
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    summary["gpu_samples"] = len(sampler.samples)
    summary["traffic"] = reconcile_traffic(
        _load_traffic_receipts(client_traffic_path),
        _load_traffic_receipts(server_traffic_path),
    )
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"state size: {args.mib} MiB, rounds: {args.rounds}, idle: {args.idle_seconds}s")
    print(f"worker baseline GPU: {summary.get('worker_baseline_mib')} MiB")
    print(
        f"{'arm':<16}{'restore_ms_med':>15}{'result_ms_med':>14}{'resume_ms_med':>14}{'client_MiB':>12}"
        f"{'peak_alloc':>12}{'idle_alloc_min':>16}{'idle_state_res':>16}{'ok':>6}"
    )
    for arm, entry in summary["arms"].items():
        rep = entry.get("report") or {}
        client_mib = (rep.get("state_management_payload_bytes") or 0) / (1024 * 1024)
        print(
            f"{arm:<16}{str(rep.get('restore_ms_median')):>15}{str(rep.get('result_ms_median')):>14}"
            f"{str(rep.get('resume_ms_median')):>14}{client_mib:>12.0f}"
            f"{str(entry.get('peak_allocated_mib')):>12}"
            f"{str(entry.get('idle_allocated_min_mib')):>16}"
            f"{str(entry.get('idle_state_resident_min_mib')):>16}"
            f"{str(rep.get('all_correct')):>6}"
        )
    print(f"artifact written to {report_dir}")

    restore_slo_ms = 30_000.0
    application_slo_seconds = 300.0
    summary["slo"] = {
        "restore_ms": restore_slo_ms,
        "application_seconds": application_slo_seconds,
        "application_wall_seconds": round(
            sum(entry.get("wall_seconds", 0.0) for entry in summary["arms"].values()),
            3,
        ),
    }
    ok = bool(
        local_reference["correct"]
        and local_state_reference["correct"]
        and summary["traffic"]["reconciled"]
        and all(
            entry.get("returncode") == 0
            and (entry.get("report") or {}).get("all_correct")
            and max(
                (round_.get("restore_ms", float("inf"))
                 for round_ in (entry.get("report") or {}).get("rounds", [])),
                default=float("inf"),
            ) < restore_slo_ms
            for entry in summary["arms"].values()
        )
        and summary["slo"]["application_wall_seconds"] < application_slo_seconds
    )
    summary["application_pass"] = ok
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
