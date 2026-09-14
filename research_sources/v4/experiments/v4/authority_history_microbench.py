"""CPU diagnosis of V4 effect-once journal update cost.

Latency buckets are diagnostic only and are not a performance freeze. The
default receipt bound is a worker-lifetime safety fuse, not a 4,096-request
process contract.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority, ProcessAuthorityError
from djinn.tensor_process.resources import DeviceResourceLedger, ResourceTransferRequest
from djinn.tensor_process.v4 import (
    AuthorityOutputArtifact, BatchCompatibility, ExecutableKind, LifecycleTier,
    OutputHandle, PhysicalRootHandle, PreparedPublication, ProcessSnapshot,
    ProgramPlan, RepresentationKind, ResourceBounds, TerminalCompletion,
    V4Receipt, V4_EFFECT_ONCE_SAFETY_FUSE, causal_successor_root,
    output_artifact_id,
)
from tests.test_tensor_process_contract_v2 import MemoryV2Backend


def _bundle(session_id: str):
    return build_continuation(
        session_id=session_id, continuation_id="v2-continuation",
        tensors={"x": torch.ones(1)}, metadata={},
    )


DEFAULT_SAFETY_FUSE = V4_EFFECT_ONCE_SAFETY_FUSE
CONFIGURED_FUSE_PROBE = 8
ENLARGED_TRANSITION_COUNT = 8192
HISTORY_LATENCY_MARKERS = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
)
# Declared before observing post-repair samples. Covers interpreter noise and
# forbids restoring O(n) full-map copies.
LATENCY_BUCKETS = ((1, 256), (257, 1024), (1025, 4096), (4097, 8192))
DECLARED_P50_GROWTH_LIMIT = 3.0


class _PublicationBackend:
    backend_id = "authority-history-microbench"
    representation = RepresentationKind.FULL_COPY

    def topology_digest(self, snapshot):
        return "topology"

    def validate_snapshot(self, snapshot, plan):
        assert snapshot.plan_digest == plan.plan_digest

    def validate_successor(self, predecessor, successor, plan):
        assert successor.logical_version == predecessor.logical_version + 1

    def discard_candidate(self, snapshot):
        pass

    def retire_snapshot(self, predecessor, successor):
        pass

    def release_snapshot(self, snapshot):
        pass


def _plan() -> ProgramPlan:
    return ProgramPlan(
        "p", "g", ExecutableKind.INFERENCE_EFFECT, (), "topology", "effect",
        ("state",), (), RepresentationKind.FULL_COPY, ResourceBounds(),
        BatchCompatibility("one"), {},
    )


def _authority(*, max_receipts: int | None = None) -> tuple[ProcessAuthority, Any, Any, Any]:
    admin, publisher = object(), object()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    kwargs: dict[str, Any] = {
        "sessions": sessions,
        "state_backend": MemoryV2Backend(),
        "v4_administration_token": admin,
        "v4_publication_token": publisher,
    }
    if max_receipts is not None:
        kwargs["v4_max_receipts"] = max_receipts
    authority = ProcessAuthority(**kwargs)
    return authority, admin, publisher, sessions


def _bind(
    authority: ProcessAuthority, *, admin: object, ledger: DeviceResourceLedger,
    backend: object | None = None,
):
    capability = authority.create_process("owner", _bundle("history-microbench"))
    plan = _plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=8)
    snapshot = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle(
            "w", "a", "s", 0, RepresentationKind.FULL_COPY, "old",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        capability, plan=plan, snapshot=snapshot,
        backend=backend if backend is not None else _PublicationBackend(),
        administration_token=admin,
    )
    return capability, plan


def _publish_one(
    *, authority: ProcessAuthority, capability: Any, publisher: object,
    ledger: DeviceResourceLedger, plan: ProgramPlan, request_id: str,
    request_digest: str, slot: int, acknowledge: bool = True,
) -> int:
    import time
    predecessor = authority.v4_binding(capability).snapshot
    started = time.perf_counter_ns()
    permit = authority.begin_v4_attempt(
        capability, expected_root=predecessor.causal_root,
        request_id=request_id, request_digest=request_digest,
    )
    if isinstance(permit, V4Receipt):
        raise ProcessAuthorityError("history probe expected a fresh attempt permit")
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=8)
    output_lease = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=4)
    successor_root = causal_successor_root(
        predecessor_root=predecessor.causal_root, plan_digest=plan.plan_digest,
        request_digest=request_digest,
        next_logical_version=predecessor.logical_version + 1,
        deterministic_effect_metadata={"kind": "history-microbench"},
    )
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output_lease, "OUTPUT", "process"),
    ))
    successor = ProcessSnapshot(
        successor_root, predecessor.logical_version + 1,
        PhysicalRootHandle(
            "w", "a", "s", slot, RepresentationKind.FULL_COPY, f"gen-{slot}",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, transfer.targets[:1],
    )
    handle = OutputHandle(
        output_artifact_id(
            process_id=capability.process_id, request_id=request_id,
            request_digest=request_digest, successor_root=successor_root,
        ),
        capability.process_id, request_id, 4, LifecycleTier.RESIDENT,
    )
    receipt = V4Receipt(
        capability.process_id, request_id, request_digest, successor_root,
        predecessor.logical_version + 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], b"data"),
        transfer, {"kind": "history-microbench"}, TerminalCompletion.completed(),
    )
    published = authority.publish_v4_attempt(
        capability, package=package, publication_token=publisher,
    )
    if acknowledge:
        authority.acknowledge_v4_output(capability, handle=published.output_handle)
    return time.perf_counter_ns() - started


def _p50(samples: Sequence[int]) -> int:
    ordered = sorted(samples)
    return ordered[(len(ordered) - 1) // 2]


def summarize_latency_buckets(latencies: Sequence[int]) -> dict[str, Any]:
    buckets = {}
    for start, end in LATENCY_BUCKETS:
        values = list(latencies[start - 1:end])
        if len(values) != (end - start + 1):
            raise ProcessAuthorityError("latency probe is missing a declared bucket")
        buckets[f"{start}-{end}"] = {
            "p50_ns": _p50(values),
            "count": len(values),
        }
    first = buckets["1-256"]["p50_ns"]
    growth = {
        name: (None if first == 0 else stats["p50_ns"] / first)
        for name, stats in buckets.items()
    }
    return {
        "buckets": buckets,
        "p50_growth_vs_first_bucket": growth,
        "declared_p50_growth_limit": DECLARED_P50_GROWTH_LIMIT,
        "within_declared_limit": all(
            factor is not None and factor <= DECLARED_P50_GROWTH_LIMIT
            for factor in growth.values()
        ),
    }


def prove_configured_safety_fuse_refuses(
    *, limit: int = CONFIGURED_FUSE_PROBE,
) -> Mapping[str, Any]:
    """Fill an explicit fuse and refuse the next distinct request-id."""
    authority, admin, publisher, sessions = _authority(max_receipts=limit)
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)
    try:
        census = authority.v4_effect_once_census(capability)
        if census["max_receipts"] != limit:
            raise ProcessAuthorityError("configured safety fuse was not installed")
        for index in range(limit):
            _publish_one(
                authority=authority, capability=capability, publisher=publisher,
                ledger=ledger, plan=plan, request_id=f"r{index}",
                request_digest=f"d{index}", slot=index + 1,
            )
        full = authority.v4_effect_once_census(capability)
        if (
            full["request_count"] != limit
            or full["receipt_count"] != limit
            or full["output_count"] != 0
        ):
            raise ProcessAuthorityError("configured fuse dropped an effect-once tombstone")
        committed = authority.v4_binding(capability).snapshot
        try:
            authority.begin_v4_attempt(
                capability, expected_root=committed.causal_root,
                request_id=f"r{limit}", request_digest=f"d{limit}",
            )
        except ProcessAuthorityError as exc:
            if "history capacity" not in str(exc):
                raise
        else:
            raise ProcessAuthorityError("configured fuse admitted a request past capacity")
        if authority.v4_binding(capability).snapshot != committed:
            raise ProcessAuthorityError("refused request mutated the predecessor")
        return MappingProxyType({
            "configured_limit": limit,
            "retained_requests": full["request_count"],
            "refused_request_ordinal": limit + 1,
            "predecessor_unchanged": True,
        })
    finally:
        authority.destroy(capability)
        authority.close()
        sessions.close()
        if ledger.inventory()["used_bytes"] != 0:
            raise ProcessAuthorityError("history capacity probe leaked tickets")


def measure_history_latency(
    *, transitions: int = ENLARGED_TRANSITION_COUNT,
    limit: int | None = None,
) -> dict[str, Any]:
    """Time synthetic effect-once updates against the live-worker fuse."""
    if transitions < 8192:
        raise ProcessAuthorityError("history latency probe requires at least 8192 transitions")
    authority, admin, publisher, sessions = _authority(max_receipts=limit)
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)
    latencies: list[int] = []
    try:
        fuse = authority.v4_effect_once_census(capability)["max_receipts"]
        if fuse < transitions + 1:
            raise ProcessAuthorityError("safety fuse must admit the probe")
        if limit is None and fuse <= 4096:
            raise ProcessAuthorityError("default fuse must not be a 4096-request lifetime")
        for index in range(transitions):
            latencies.append(_publish_one(
                authority=authority, capability=capability, publisher=publisher,
                ledger=ledger, plan=plan, request_id=f"r{index}",
                request_digest=f"d{index}", slot=index + 1,
            ))
        census = authority.v4_effect_once_census(capability)
        if census["request_count"] != transitions:
            raise ProcessAuthorityError("history probe dropped an effect-once tombstone")
        markers = {}
        for depth in HISTORY_LATENCY_MARKERS:
            if depth <= len(latencies):
                markers[str(depth)] = latencies[depth - 1]
        summary = summarize_latency_buckets(latencies)
        return {
            "diagnostic_only": True,
            "performance_eligible": False,
            "safety_fuse": fuse,
            "transitions": transitions,
            "final_request_count": census["request_count"],
            "admitted_beyond_4096": transitions > 4096,
            "latency_ns_by_history_depth": markers,
            "latency_ns": latencies,
            **summary,
        }
    finally:
        authority.destroy(capability)
        authority.close()
        sessions.close()
        if ledger.inventory()["used_bytes"] != 0:
            raise ProcessAuthorityError("history latency probe leaked tickets")
