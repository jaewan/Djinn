"""Attribute continuation transport cost to hashing versus copying.

The transport kill experiment v1 targeted six full-copy sites and found them to
be noise. This script is the measurement that explained why: on this machine a
SHA-256 pass over the payload costs an order of magnitude more than the copy it
was supposed to be competing with, and the payload is hashed several times per
boundary. It is a diagnostic, never an endpoint -- protocol v2 §5.

The pass count is obtained by counting real calls through the digest primitive
during one build/split/join/restore cycle, not by reading the source, so a
refactor that silently reintroduces a pass is visible here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics as stats
import time
from pathlib import Path

import torch

import djinn.core.continuation_bundle as cb
from djinn.server.registered_transition import join_continuation, split_continuation

PAYLOAD_MIB = 5
STORAGES = 144
ELEMENTS = 9100


def _median_ms(call, repeats: int) -> float:
    for _ in range(3):
        call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000.0)
    return stats.median(samples)


def _primitive_costs(nbytes: int, repeats: int) -> dict:
    blob = bytes(nbytes)
    source = bytearray(nbytes)
    out = {
        "sha256_ms": _median_ms(lambda: hashlib.sha256(blob).hexdigest(), repeats),
        "blake2b_256_ms": _median_ms(
            lambda: hashlib.blake2b(blob, digest_size=32).hexdigest(), repeats
        ),
        # NOT `bytes(blob)`: CPython returns the same object for bytes->bytes,
        # so that measures nothing. Copy out of a mutable buffer instead.
        "bytes_copy_ms": _median_ms(lambda: bytes(source), repeats),
    }
    if torch.cuda.is_available():
        host = torch.empty(nbytes, dtype=torch.uint8)
        dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
        dev2 = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")

        def sync(fn):
            def inner():
                fn()
                torch.cuda.synchronize()

            return inner

        out["d2h_ms"] = _median_ms(sync(lambda: host.copy_(dev)), repeats)
        out["h2d_ms"] = _median_ms(sync(lambda: dev.copy_(host)), repeats)
        out["d2d_ms"] = _median_ms(sync(lambda: dev2.copy_(dev)), repeats)
    for key in [k for k in out if k.endswith("_ms")]:
        out[key] = round(out[key], 3)
        gbs = nbytes / (out[key] / 1000.0) / 1e9 if out[key] else float("inf")
        out[key.replace("_ms", "_gbs")] = round(gbs, 2)
    return out


def _count_hash_passes(device: str) -> dict:
    """Count digest calls, and bytes hashed, over one full boundary cycle.

    Two counts are reported and they differ, which matters. The *public API*
    cycle validates on every entry, so build/join/restore each hash the payload.
    The *execution path* in `execute_registered_transition` restores through the
    private `materialize_continuation` at a site where `join_continuation` has
    just validated the same bundle, so it does not re-hash. The execution path
    count is the one the endpoint depends on; the public count is reported so
    the gap is visible rather than assumed away.
    """
    calls: list[int] = []
    original = cb._digest

    def counting(data):
        calls.append(len(bytes(data)) if not isinstance(data, (bytes, bytearray)) else len(data))
        return original(data)

    tensors = {
        f"t{i}": torch.arange(ELEMENTS, dtype=torch.float32, device=device)
        for i in range(STORAGES)
    }
    cb._digest = counting
    try:
        bundle = cb.build_continuation(
            session_id="s", continuation_id="c", tensors=tensors
        )
        build_calls, build_bytes = len(calls), sum(calls)
        calls.clear()

        manifest, payload = split_continuation(bundle)
        rejoined = join_continuation(manifest, payload)
        join_calls, join_bytes = len(calls), sum(calls)
        calls.clear()

        cb.restore_continuation(rejoined, device=device)
        public_restore_calls, public_restore_bytes = len(calls), sum(calls)
        calls.clear()

        # What execute_registered_transition actually does after a join.
        cb.materialize_continuation(rejoined, device=device)
        exec_restore_calls, exec_restore_bytes = len(calls), sum(calls)
    finally:
        cb._digest = original

    payload_bytes = len(bundle.payload)
    public_total = build_bytes + join_bytes + public_restore_bytes
    exec_total = build_bytes + join_bytes + exec_restore_bytes
    return {
        "payload_bytes": payload_bytes,
        "digest_calls": {
            "build": build_calls,
            "join": join_calls,
            "restore_public": public_restore_calls,
            "restore_execution_path": exec_restore_calls,
        },
        "bytes_hashed": {
            "build": build_bytes,
            "join": join_bytes,
            "restore_public": public_restore_bytes,
            "restore_execution_path": exec_restore_bytes,
        },
        # v1's execution path hashed the payload 4x per boundary. v2's
        # transitive binding should take that to 2x.
        "payload_hash_passes_execution_path": round(exec_total / payload_bytes, 2),
        "payload_hash_passes_public_api": round(public_total / payload_bytes, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    nbytes = PAYLOAD_MIB * 1024**2
    record = {
        "schema": "djinn-continuation-digest-attribution-v1",
        "payload_mib": PAYLOAD_MIB,
        "storages": STORAGES,
        "device": args.device,
        "repeats": args.repeats,
        "primitives": _primitive_costs(nbytes, args.repeats),
        "passes": _count_hash_passes(args.device),
        "schema_version": cb.CONTINUATION_SCHEMA,
    }
    prims = record["primitives"]
    record["blake2b_speedup_over_sha256"] = round(
        prims["sha256_ms"] / prims["blake2b_256_ms"], 2
    )

    print(json.dumps(record, indent=2))
    if args.output:
        args.output.write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
