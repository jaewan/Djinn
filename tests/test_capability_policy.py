"""Capability policy must be async-isolated and worker-authoritative.

Two properties, both of which a naive implementation gets wrong:

**Async isolation.** The first version used ``threading.local()``. Concurrent
asyncio tasks share an OS thread, so a strict region in one task and a broad
region in another observed each other's policy, and a measured region could
silently execute under the wrong one. The concurrent plant below fails against
``threading.local()`` and passes against ``ContextVar``.

**Worker authority.** Strict mode is enforced where execution happens. A client
context manager is a local convenience a client can decline to enter, so the
worker binds its own policy and combines it with any client request by taking the
stricter of the two. A client may tighten; it may never loosen.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import torch

from djinn.frontend.core.capability_manifest import CapabilityLevel, build_manifest
from djinn.frontend.core import execution_mode as em
from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher


@pytest.fixture(autouse=True)
def _clean_policy():
    em.bind_worker_policy(mode=em.ExecutionMode.BROAD)
    em._worker_policy = None
    yield
    em._worker_policy = None


@pytest.fixture()
def manifest():
    return build_manifest(application_certified=["aten::add.Tensor"])


# --------------------------------------------------------------------------
# Async isolation
# --------------------------------------------------------------------------

def test_concurrent_tasks_do_not_inherit_each_others_policy(manifest):
    """The plant: one strict task, one broad task, interleaved at awaits."""
    observed: dict[str, list[str]] = {"strict": [], "broad": []}

    async def strict_task():
        with em.strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
            for _ in range(6):
                observed["strict"].append(em.current_mode())
                await asyncio.sleep(0)

    async def broad_task():
        for _ in range(6):
            observed["broad"].append(em.current_mode())
            await asyncio.sleep(0)

    async def main():
        await asyncio.gather(strict_task(), broad_task())

    asyncio.run(main())

    assert set(observed["strict"]) == {em.ExecutionMode.STRICT}, (
        "the strict task lost its policy to the broad task"
    )
    assert set(observed["broad"]) == {em.ExecutionMode.BROAD}, (
        "the broad task inherited strict policy from a concurrent task; this is "
        "the threading.local() leak"
    )


def test_concurrent_tasks_do_not_share_admission_outcomes(manifest):
    """Interleaving must not let one task's refusal escape into another."""
    results: dict[str, object] = {}

    async def strict_task():
        with em.strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
            await asyncio.sleep(0)
            try:
                em.check_admitted("aten::mul.Tensor")
                results["strict"] = "admitted"
            except em.OperatorNotAdmittedError:
                results["strict"] = "refused"

    async def broad_task():
        await asyncio.sleep(0)
        results["broad"] = em.check_admitted("aten::mul.Tensor").admitted

    async def main():
        await asyncio.gather(strict_task(), broad_task())

    asyncio.run(main())
    assert results["strict"] == "refused"
    assert results["broad"] is True


# --------------------------------------------------------------------------
# Worker authority
# --------------------------------------------------------------------------

def _write_manifest(tmp_path, **kwargs):
    manifest = build_manifest(**kwargs)
    payload = manifest.to_dict()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path, manifest


def test_worker_policy_is_bound_from_configuration(tmp_path):
    path, _ = _write_manifest(tmp_path, application_certified=["aten::add.Tensor"])
    policy = em.bind_worker_policy(
        mode=em.ExecutionMode.STRICT,
        level=CapabilityLevel.APPLICATION_CERTIFIED,
        manifest_path=path,
    )
    assert policy is not None
    described = policy.describe()
    assert described["mode"] == em.ExecutionMode.STRICT
    assert described["manifest_digest"]
    assert described["operator_schema_digest"]


def test_strict_worker_without_a_manifest_refuses_startup():
    with pytest.raises(em.CapabilityPolicyError, match="requires DJINN_CAPABILITY_MANIFEST"):
        em.bind_worker_policy(mode=em.ExecutionMode.STRICT, manifest_path=None)


def test_manifest_digest_mismatch_refuses_startup(tmp_path):
    path, _ = _write_manifest(tmp_path)
    with pytest.raises(em.CapabilityPolicyError, match="digest mismatch"):
        em.bind_worker_policy(
            mode=em.ExecutionMode.STRICT,
            manifest_path=path,
            expected_manifest_digest="0" * 64,
        )


def test_operator_schema_digest_mismatch_refuses_startup(tmp_path):
    path, _ = _write_manifest(tmp_path)
    with pytest.raises(em.CapabilityPolicyError, match="operator schema digest mismatch"):
        em.bind_worker_policy(
            mode=em.ExecutionMode.STRICT,
            manifest_path=path,
            expected_operator_schema_digest="0" * 64,
        )


def test_missing_manifest_file_refuses_startup(tmp_path):
    with pytest.raises(em.CapabilityPolicyError, match="not found"):
        em.bind_worker_policy(
            mode=em.ExecutionMode.STRICT, manifest_path=tmp_path / "absent.json"
        )


def test_a_client_cannot_weaken_worker_policy(tmp_path):
    """The asymmetry that makes the worker authoritative."""
    path, _ = _write_manifest(tmp_path, application_certified=["aten::add.Tensor"])
    em.bind_worker_policy(
        mode=em.ExecutionMode.STRICT,
        level=CapabilityLevel.APPLICATION_CERTIFIED,
        manifest_path=path,
    )
    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)

    # No client context at all: the worker's strict policy still applies.
    with pytest.raises(em.OperatorNotAdmittedError):
        dispatcher.dispatch("aten::mul.Tensor", [x, x], {})

    # A client asking for a *lower* bar does not get one.
    with em.strict_mode(level=CapabilityLevel.RESOLVABLE):
        assert em.required_level() == CapabilityLevel.APPLICATION_CERTIFIED
        with pytest.raises(em.OperatorNotAdmittedError):
            dispatcher.dispatch("aten::mul.Tensor", [x, x], {})


def test_a_client_may_tighten_worker_policy(tmp_path):
    path, _ = _write_manifest(tmp_path, differential_tested=["aten::mul.Tensor"])
    em.bind_worker_policy(
        mode=em.ExecutionMode.STRICT,
        level=CapabilityLevel.DIFFERENTIAL_TESTED,
        manifest_path=path,
    )
    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    assert dispatcher.dispatch("aten::mul.Tensor", [x, x], {}).shape == (2, 2)

    with em.strict_mode(level=CapabilityLevel.APPLICATION_CERTIFIED):
        with pytest.raises(em.OperatorNotAdmittedError):
            dispatcher.dispatch("aten::mul.Tensor", [x, x], {})


# --------------------------------------------------------------------------
# Receipts
# --------------------------------------------------------------------------

def test_receipt_names_the_overloads_decisions_level_and_digest(tmp_path):
    from djinn.server.capability_receipts import clear_receipts, recent_receipts
    from djinn.server.subgraph_executor import SubgraphExecutor

    path, _ = _write_manifest(tmp_path, application_certified=["aten::add.Tensor"])
    em.bind_worker_policy(
        mode=em.ExecutionMode.STRICT,
        level=CapabilityLevel.APPLICATION_CERTIFIED,
        manifest_path=path,
    )

    clear_receipts()
    executor = SubgraphExecutor(gpu_id=0)
    request = {
        "operations": [
            {"op_id": 7, "operation": "aten::add.Tensor", "inputs": [0, 1], "kwargs": {}}
        ],
        "output_id": 7,
    }
    executor.execute(request, {"0": torch.randn(2, 2), "1": torch.randn(2, 2)})

    receipt = recent_receipts()[-1]
    assert receipt["mode"] == em.ExecutionMode.STRICT
    assert receipt["required_level"] == CapabilityLevel.APPLICATION_CERTIFIED
    assert receipt["manifest_digest"]
    assert receipt["decisions"], "a receipt with no decisions cannot be audited"
    assert receipt["decisions"][0]["qualified_name"] == "aten::add.Tensor"
    assert receipt["decisions"][0]["admitted"] is True


def test_receipt_records_a_refusal(tmp_path):
    from djinn.server.capability_receipts import clear_receipts, recent_receipts
    from djinn.server.subgraph_executor import SubgraphExecutor

    path, _ = _write_manifest(tmp_path, application_certified=["aten::add.Tensor"])
    em.bind_worker_policy(
        mode=em.ExecutionMode.STRICT,
        level=CapabilityLevel.APPLICATION_CERTIFIED,
        manifest_path=path,
    )

    clear_receipts()
    executor = SubgraphExecutor(gpu_id=0)
    request = {
        "operations": [
            {"op_id": 7, "operation": "aten::mul.Tensor", "inputs": [0, 1], "kwargs": {}}
        ],
        "output_id": 7,
    }
    with pytest.raises(Exception):
        executor.execute(request, {"0": torch.randn(2, 2), "1": torch.randn(2, 2)})

    receipt = recent_receipts()[-1]
    assert receipt["refused"] == ["aten::mul.Tensor"]
    assert receipt["error"]


def test_the_concurrency_plant_is_not_vacuous():
    """Demonstrate that the plant above would fail under `threading.local()`.

    A passing isolation test proves nothing unless the mechanism it guards can
    actually fail. This runs the same interleaving against a thread-local holder
    and requires it to leak, so the ContextVar test cannot pass by accident.
    """
    import threading
    from contextvars import ContextVar

    thread_local = threading.local()
    context_var: ContextVar[str] = ContextVar("plant_mode", default="broad")

    def run(set_mode, read_mode):
        observed: dict[str, list[str]] = {"strict": [], "broad": []}

        async def strict_task():
            token = set_mode("strict")
            try:
                for _ in range(6):
                    observed["strict"].append(read_mode())
                    await asyncio.sleep(0)
            finally:
                set_mode("broad") if token is None else context_var.reset(token)

        async def broad_task():
            for _ in range(6):
                observed["broad"].append(read_mode())
                await asyncio.sleep(0)

        async def main():
            await asyncio.gather(strict_task(), broad_task())

        asyncio.run(main())
        return observed

    thread_observed = run(
        lambda value: (setattr(thread_local, "mode", value), None)[1],
        lambda: getattr(thread_local, "mode", "broad"),
    )
    assert "strict" in thread_observed["broad"], (
        "threading.local() did not leak in this interleaving, so the isolation "
        "test above would pass for the wrong reason"
    )

    context_observed = run(lambda value: context_var.set(value), lambda: context_var.get())
    assert set(context_observed["broad"]) == {"broad"}, "ContextVar leaked"
