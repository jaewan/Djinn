from __future__ import annotations

import threading
from collections.abc import Mapping

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority
from djinn.tensor_process.resources import DeviceResourceLedger
from djinn.tensor_process.resources import ResourceAdmissionError
from djinn.tensor_process.v4 import (
    AsyncRuntimeError, AsyncTransitionExecutor, AuthorityAttemptContext,
    AuthorityCompletionPublisher, AuthorityOutputArtifact,
    BatchCompatibility, CertificationError, CertifiedLineage,
    CertifiedRingDeltaProducer,
    CertifiedTorchExecutable, ExecutableKind, LifecycleTier, OutputHandle,
    PagedKVResidencyArena, PreparedPublication, ProgramArena, ProgramPlan,
    RepresentationKind, ResourceBounds, RingResidencyArena,
    RingV4Error, SealedArtifactManifest, SpecializedIssuanceStrategy, V4Receipt,
    ReceiverIngressHandle, TransferEngine, TransitionCancelled,
    canonical_cpu_request_digest,
    TransferEngineError, output_artifact_id,
)
from djinn.tensor_process.v4.transaction import AttemptPermit
from tests.test_tensor_process_contract_v2 import MemoryV2Backend, _bundle


def test_receiver_ingress_binds_digest_generation_and_tensor_custody():
    original = {"delta": torch.tensor([1.0])}
    digest = canonical_cpu_request_digest(original)
    permit = AttemptPermit(
        "p", 0, 1, "request", digest, "root", 0, "plan", "nonce",
    )
    transfer = TransferEngine(device="cpu", owner="bound-ingress")
    transfer.warm(original, buffers=1)
    with pytest.raises(TransferEngineError, match="digest differs"):
        transfer.receive_bound({"delta": torch.tensor([2.0])}, permit=permit)

    handle = transfer.receive_bound(original, permit=permit)
    assert not hasattr(handle, "buffers")
    original["delta"].fill_(7)
    resolved = handle.resolve(permit)
    torch.testing.assert_close(resolved.inputs["delta"], torch.tensor([1.0]))
    with pytest.raises(TransferEngineError, match="stale or consumed"):
        handle.resolve(permit)
    foreign = TransferEngine(device="cpu", owner="foreign-ingress")
    foreign.warm({"delta": torch.tensor([1.0])})
    with pytest.raises(TransferEngineError, match="foreign"):
        foreign.resolve(handle, permit=permit)
    with pytest.raises(TransferEngineError, match="runtime-claimed"):
        handle.release()
    # A failed duplicate claim cannot release or invalidate the first claim.
    torch.testing.assert_close(resolved.inputs["delta"], torch.tensor([1.0]))
    resolved.release()
    transfer.close()
    foreign.close()


def test_receiver_handle_is_privately_minted_immutable_and_rejection_is_non_owning():
    first = {"delta": torch.tensor([1.0])}
    second = {"delta": torch.tensor([2.0])}
    first_permit = AttemptPermit(
        "p", 0, 1, "first", canonical_cpu_request_digest(first),
        "root", 0, "plan", "first-nonce",
    )
    second_permit = AttemptPermit(
        "p", 0, 2, "second", canonical_cpu_request_digest(second),
        "root", 0, "plan", "second-nonce",
    )
    transfer = TransferEngine(device="cpu", owner="linear-ingress")
    transfer.warm(first, buffers=1)
    handle = transfer.receive_bound(first, permit=first_permit)

    with pytest.raises(TransferEngineError, match="only be minted"):
        ReceiverIngressHandle(
            handle.process_id, handle.request_digest, handle.permit_nonce,
            handle.buffer_id, handle.generation, handle.nbytes,
            handle._batch, transfer, authority=object(),
        )
    with pytest.raises(AttributeError, match="immutable"):
        handle.request_digest = second_permit.request_digest
    with pytest.raises(TransferEngineError, match="another attempt"):
        handle.resolve(second_permit)

    # Refusal did not acquire or release this handle; its rightful attempt can
    # still atomically exchange it for the sole private runtime claim.
    claim = handle.resolve(first_permit)
    with pytest.raises(TransferEngineError, match="runtime-claimed"):
        handle.release()
    with pytest.raises(TransferEngineError, match="stale or consumed"):
        handle.resolve(first_permit)
    claim.release()
    transfer.close()


def test_receiver_dequeue_cannot_race_past_engine_close():
    payload = {"delta": torch.tensor([1.0])}
    ledger = DeviceResourceLedger(1024)
    transfer = TransferEngine(
        device="cpu", owner="close-race-ingress", ledger=ledger,
    )
    schema = transfer.warm(payload, buffers=1)
    pool = transfer._available[schema]
    original_get = pool.get
    dequeued = threading.Event()
    resume = threading.Event()
    result: list[BaseException | object] = []

    def gated_get(*args, **kwargs):
        buffer = original_get(*args, **kwargs)
        dequeued.set()
        assert resume.wait(timeout=2)
        return buffer

    pool.get = gated_get

    def receive():
        try:
            result.append(transfer.receive(payload))
        except BaseException as exc:
            result.append(exc)

    thread = threading.Thread(target=receive)
    thread.start()
    assert dequeued.wait(timeout=1)
    transfer.close()
    resume.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert len(result) == 1
    assert isinstance(result[0], TransferEngineError)
    assert "closed" in str(result[0])
    assert ledger.inventory()["used_bytes"] == 0


def test_receiver_digest_binds_exact_staged_cpu_snapshot():
    original = {"delta": torch.tensor([1.0])}
    permit = AttemptPermit(
        "p", 0, 1, "request", canonical_cpu_request_digest(original),
        "root", 0, "plan", "nonce",
    )
    transfer = TransferEngine(device="cpu", owner="snapshot-binding")
    transfer.warm(original, buffers=1)

    class MutatingMapping(Mapping):
        def __init__(self):
            self.accesses = 0

        def __iter__(self):
            return iter(("delta",))

        def __len__(self):
            return 1

        def __getitem__(self, key):
            assert key == "delta"
            self.accesses += 1
            return torch.tensor([1.0 if self.accesses == 1 else 2.0])

    with pytest.raises(TransferEngineError, match="digest differs"):
        transfer.receive_bound(MutatingMapping(), permit=permit)
    # The mismatch path returned the buffer to the receiver pool.
    handle = transfer.receive_bound(original, permit=permit)
    handle.release()
    transfer.close()


def test_staged_receiver_snapshot_is_linear_and_requires_a_real_permit():
    payload = {"delta": torch.tensor([3.0])}
    digest = canonical_cpu_request_digest(payload)
    permit = AttemptPermit(
        "p", 0, 1, "request", digest, "root", 0, "plan", "nonce",
    )
    transfer = TransferEngine(device="cpu", owner="staged-linear-ingress")
    transfer.warm(payload, buffers=1)
    staged = transfer.stage(payload)
    payload["delta"].fill_(17)
    assert staged.request_digest == digest
    with pytest.raises(TypeError, match="authority permit"):
        staged.bind(object())  # type: ignore[arg-type]
    handle = staged.bind(permit)
    with pytest.raises(TransferEngineError, match="stale or consumed"):
        staged.bind(permit)
    resolved = handle.resolve(permit)
    torch.testing.assert_close(resolved.inputs["delta"], torch.tensor([3.0]))
    resolved.release()
    transfer.close()


def _fixture(
    kind: str, gate: threading.Event | None = None, *, alias_output: bool = False,
    artifact_device: str = "cpu",
):
    seed_tensor = torch.arange(4, dtype=torch.float32)
    # Keep the reusable integration fixture inside the frozen N=1 geometry;
    # controller evidence must describe the backend that was actually bound.
    capacity, block_records = 16, 8
    if kind == "ring":
        backend = RingResidencyArena
        probe = backend()
        topology = probe.topology_digest_for(
            capacity=capacity, dtype=seed_tensor.dtype,
            block_records=block_records, stable_device_metadata=True,
        )
        active_bytes = 2 * capacity * seed_tensor.element_size() + 32
        input_names = ("storage", "metadata", "delta")
        bind_options = {
            "capacity": capacity, "block_records": block_records,
            "stable_device_metadata": True,
        }
    else:
        backend = PagedKVResidencyArena
        probe = backend()
        spare_blocks = 2
        topology = probe.topology_digest_for(
            capacity=capacity, block_records=block_records,
            spare_blocks=spare_blocks, dtype=seed_tensor.dtype,
            tail_shape=(),
        )
        logical_blocks = capacity // block_records
        active_bytes = (
            (logical_blocks + spare_blocks) * block_records
            * seed_tensor.element_size()
            + 2 * (logical_blocks + 2) * 8
        )
        input_names = ("pages", "block_table", "metadata", "delta")
        bind_options = {
            "capacity": capacity, "block_records": block_records,
            "spare_blocks": spare_blocks,
        }
    plan = ProgramPlan(
        f"async-{kind}", "fixed", ExecutableKind.INFERENCE_EFFECT, (),
        topology, f"{kind}-effect", (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=active_bytes,
            candidate_data_bytes=seed_tensor.element_size(),
            output_bytes=seed_tensor.element_size(),
        ),
        BatchCompatibility(f"async-{kind}"),
    )
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=input_names, output_names=("delta", "response"),
        toolchain_identity=(
            {"device_type": "cpu"}
            if artifact_device == "cpu"
            else {"device_type": "cuda", "device_index": 0}
        ), admission_runtime_identity={},
        inductor_configs={},
    )

    def runner(*args):
        if gate is not None:
            gate.wait(timeout=5)
        delta = args[-1]
        return {
            "delta": delta,
            "response": delta if alias_output else delta + 1,
        }

    executable = CertifiedTorchExecutable(
        plan=plan, lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest, runner=runner, parameter_names=input_names,
        package_path=f"sealed-{kind}-test", artifact_owner=None,
        allow_test_artifact=True,
    )
    return (
        seed_tensor, backend, plan, bind_options, executable,
        CertifiedRingDeltaProducer(
            executable=executable, delta_output_name="delta",
        ),
    )


@pytest.mark.parametrize(
    "kind,refuse_publication",
    (("ring", False), ("paged", False), ("ring", True)),
)
def test_specialized_transition_uses_one_async_authority_path(
    kind, refuse_publication,
):
    (
        seed_tensor, backend_type, plan, bind_options, executable, producer,
    ) = _fixture(kind)
    ledger = DeviceResourceLedger(plan.resource_bounds.active_data_bytes + 4096)
    backend = backend_type(ledger=ledger)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    administration_token, publication_token = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=administration_token,
        v4_publication_token=publication_token,
    )
    capability = authority.create_process(f"{kind}-owner", _bundle(kind))
    continuation = build_continuation(
        session_id="s", continuation_id=kind, tensors={"cache": seed_tensor},
        metadata={"schema": kind}, version=0, produced_by="async-test",
    )
    predecessor = backend.bind(
        process_id=capability.process_id, plan=plan, bundle=continuation,
        **bind_options,
    )
    authority.install_v4_binding(
        capability, plan=plan, snapshot=predecessor, backend=backend,
        administration_token=administration_token,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    request_digest = canonical_cpu_request_digest(request_inputs)
    permit = authority.begin_v4_attempt(
        capability, expected_root=predecessor.causal_root,
        request_id="request-1", request_digest=request_digest,
    )
    transfer_engine = TransferEngine(
        device="cpu", owner=f"ingress-{kind}", ledger=ledger,
    )
    transfer_engine.warm(request_inputs)
    ingress = transfer_engine.receive_bound(request_inputs, permit=permit)
    effect = {"kind": f"async-{kind}"}
    context = AuthorityAttemptContext(permit, predecessor, effect)
    package_thread = []

    def build_package(envelope):
        package_thread.append(threading.current_thread().name)
        assert envelope.successor_snapshot is not None
        output = envelope.outputs["response"]
        assert envelope.attempt_resources is not None
        transfer, output_target = envelope.attempt_resources.prepare_output(
            process_id=capability.process_id,
        )
        successor = envelope.successor_snapshot
        handle = OutputHandle(
            output_artifact_id(
                process_id=capability.process_id,
                request_id=permit.request_id,
                request_digest=permit.request_digest,
                successor_root=successor.causal_root,
            ),
            capability.process_id, permit.request_id, output.nbytes,
            LifecycleTier.RESIDENT,
        )
        receipt = V4Receipt(
            capability.process_id, permit.request_id, permit.request_digest,
            successor.causal_root, successor.logical_version, handle,
        )
        return PreparedPublication(
            permit, successor, receipt,
            AuthorityOutputArtifact(handle, output_target, output),
            transfer, effect, envelope.terminal, envelope.physical_commit,
        )

    publisher = AuthorityCompletionPublisher(
        authority=authority, capability=capability,
        publication_token=publication_token, attempt_permit=permit,
        build_package=build_package,
    )
    program = ProgramArena(
        arena_id=f"program-{kind}", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    if refuse_publication:
        authority.publish_v4_attempt = lambda *_args, **_kwargs: (
            (_ for _ in ()).throw(RuntimeError("planted authority refusal"))
        )
    future = runtime.submit(
        process_id=capability.process_id,
        ingress=ingress, publisher=publisher, attempt_context=context,
    )
    assert future.wait_submitted(timeout=1)
    if refuse_publication:
        with pytest.raises(RuntimeError, match="planted authority refusal"):
            future.result(timeout=2)
        assert authority.v4_binding(capability).snapshot == predecessor
        assert backend.custody_census() == {
            "pending_candidates": 0, "inflight_executions": 0,
        }
        runtime.close()
        transfer_engine.close()
        authority.destroy(capability)
        authority.close()
        program.close()
        sessions.close()
        assert ledger.inventory()["used_bytes"] == 0
        return
    completed = future.result(timeout=2)
    assert package_thread == ["lane-0-completion"]
    assert completed.residency == authority.v4_binding(capability).snapshot
    assert completed.residency.logical_version == 1
    torch.testing.assert_close(
        authority.v4_output(
            capability, handle=completed.publication.output_handle,
        ).materialize_tensor(),
        torch.tensor([10.0]),
    )
    assert backend.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }

    authority.acknowledge_v4_output(
        capability, handle=completed.publication.output_handle,
    )
    runtime.close()
    transfer_engine.close()
    authority.destroy(capability)
    authority.close()
    program.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_specialized_cancellation_discards_before_authority_publication():
    gate = threading.Event()
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "ring", gate,
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "ring"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    request_digest = canonical_cpu_request_digest(request_inputs)
    permit = AttemptPermit(
        "p", 0, 1, "request", request_digest, predecessor.causal_root, 0,
        plan.plan_digest, "nonce",
    )
    ledger = DeviceResourceLedger(4096)
    transfer_engine = TransferEngine(
        device="cpu", owner="cancel-ingress", ledger=ledger,
    )
    transfer_engine.warm(request_inputs)
    ingress = transfer_engine.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.published = 0
            self.aborted = []

        def publish_v4_attempt(self, *_args, **_kwargs):
            self.published += 1
            return "impossible"

        def discard_v4_publication(self, *_args, **_kwargs):
            raise AssertionError("no publication package should exist")

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

    authority = Authority()
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=lambda _envelope: pytest.fail(
            "cancelled specialized transition reached package construction"
        ),
    )
    program = ProgramArena(
        arena_id="cancel-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    future = runtime.submit(
        process_id="p", ingress=ingress, publisher=publisher,
        attempt_context=AuthorityAttemptContext(
            permit, predecessor, {"kind": "cancel"},
        ),
    )
    assert future.wait_submitted(timeout=1)
    assert future.cancel()
    gate.set()
    with pytest.raises(TransitionCancelled, match="after submission"):
        future.result(timeout=2)
    assert authority.published == 0
    assert authority.aborted == [(permit, True)]
    assert backend.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    torch.testing.assert_close(backend.snapshot_tensor("p"), seed_tensor)
    runtime.close()
    transfer_engine.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_closed_executor_releases_claim_and_aborts_authority_intent():
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "ring",
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "ring"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    permit = AttemptPermit(
        "p", 0, 1, "request", canonical_cpu_request_digest(request_inputs),
        predecessor.causal_root, 0, plan.plan_digest, "nonce",
    )
    ledger = DeviceResourceLedger(4096)
    transfer = TransferEngine(
        device="cpu", owner="closed-runtime-ingress", ledger=ledger,
    )
    transfer.warm(request_inputs, buffers=1)
    ingress = transfer.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.aborted = []

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

    authority = Authority()
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=lambda _envelope: pytest.fail("closed runtime published"),
    )
    program = ProgramArena(
        arena_id="closed-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    runtime.close()
    with pytest.raises(AsyncRuntimeError, match="closed"):
        runtime.submit(
            process_id="p", ingress=ingress, publisher=publisher,
            attempt_context=AuthorityAttemptContext(
                permit, predecessor, {"kind": "closed-runtime"},
            ),
        )
    assert authority.aborted == [(permit, False)]
    transfer.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_specialized_device_mismatch_refuses_before_ingress_claim():
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "ring", artifact_device="cuda",
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "ring"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    permit = AttemptPermit(
        "p", 0, 1, "request", canonical_cpu_request_digest(request_inputs),
        predecessor.causal_root, 0, plan.plan_digest, "nonce",
    )
    ledger = DeviceResourceLedger(4096)
    transfer = TransferEngine(
        device="cpu", owner="device-refusal-ingress", ledger=ledger,
    )
    transfer.warm(request_inputs, buffers=1)
    ingress = transfer.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.aborted = []

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

    authority = Authority()
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=lambda _envelope: pytest.fail("mismatched device published"),
    )
    program = ProgramArena(
        arena_id="device-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    with pytest.raises(AsyncRuntimeError, match="artifact.*devices differ"):
        runtime.submit(
            process_id="p", ingress=ingress, publisher=publisher,
            attempt_context=AuthorityAttemptContext(
                permit, predecessor, {"kind": "device-refusal"},
            ),
        )
    assert authority.aborted == [(permit, False)]
    # Device refusal happened before resolution, so caller custody remains.
    ingress.release()
    runtime.close()
    transfer.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_certified_artifact_refuses_missing_device_identity():
    _seed, _backend, plan, _options, executable, _producer = _fixture("ring")
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=executable.manifest.input_names,
        output_names=executable.manifest.output_names,
        toolchain_identity={}, admission_runtime_identity={},
        inductor_configs={},
    )
    with pytest.raises(CertificationError, match="device identity"):
        CertifiedTorchExecutable(
            plan=plan, lineage=executable.lineage, manifest=manifest,
            runner=lambda *_args: None,
            parameter_names=manifest.input_names,
            package_path="missing-device-test", artifact_owner=None,
        )
    with pytest.raises(AttributeError):
        executable.manifest = manifest


def test_specialized_output_cannot_alias_receiver_ingress():
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "ring", alias_output=True,
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "ring"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    permit = AttemptPermit(
        "p", 0, 1, "request", canonical_cpu_request_digest(request_inputs),
        predecessor.causal_root, 0, plan.plan_digest, "nonce",
    )
    ledger = DeviceResourceLedger(4096)
    transfer = TransferEngine(
        device="cpu", owner="alias-ingress", ledger=ledger,
    )
    transfer.warm(request_inputs, buffers=1)
    ingress = transfer.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.aborted = []

        def publish_v4_attempt(self, *_args, **_kwargs):
            raise AssertionError("aliased output reached publication")

        def discard_v4_publication(self, *_args, **_kwargs):
            raise AssertionError("aliased output built a package")

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

    authority = Authority()
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=lambda _envelope: pytest.fail(
            "aliased output reached package construction"
        ),
    )
    program = ProgramArena(
        arena_id="alias-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    future = runtime.submit(
        process_id="p", ingress=ingress, publisher=publisher,
        attempt_context=AuthorityAttemptContext(
            permit, predecessor, {"kind": "alias-plant"},
        ),
    )
    with pytest.raises(RingV4Error, match="aliases protected storage"):
        future.result(timeout=2)
    assert authority.aborted == [(permit, False)]
    assert backend.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    torch.testing.assert_close(backend.snapshot_tensor("p"), seed_tensor)
    runtime.close()
    transfer.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_output_quota_refuses_and_aborts_before_specialized_issue():
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "ring",
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "ring"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    permit = AttemptPermit(
        "p", 0, 1, "request", canonical_cpu_request_digest(request_inputs),
        predecessor.causal_root, 0, plan.plan_digest, "nonce",
    )
    # CPU ingress charges one pinned-class and one device-class buffer (8 B).
    # The admitted 4 B output therefore cannot fit in this 11 B ledger.
    ledger = DeviceResourceLedger(11)
    transfer = TransferEngine(
        device="cpu", owner="quota-ingress", ledger=ledger,
    )
    transfer.warm(request_inputs, buffers=1)
    ingress = transfer.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.aborted = []

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

        def publish_v4_attempt(self, *_args, **_kwargs):
            raise AssertionError("quota refusal reached publication")

        def discard_v4_publication(self, *_args, **_kwargs):
            raise AssertionError("quota refusal built a package")

    authority = Authority()
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=lambda _envelope: pytest.fail(
            "quota refusal reached package construction"
        ),
    )
    program = ProgramArena(
        arena_id="quota-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    with pytest.raises(ResourceAdmissionError, match="capacity exceeded"):
        runtime.submit(
            process_id="p", ingress=ingress, publisher=publisher,
            attempt_context=AuthorityAttemptContext(
                permit, predecessor, {"kind": "quota"},
            ),
        )
    assert authority.aborted == [(permit, False)]
    assert backend.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    runtime.close()
    transfer.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0


@pytest.mark.parametrize("failure_mode", ("raises", "malformed"))
def test_specialized_package_failure_discards_then_aborts_authority(
    failure_mode,
):
    seed_tensor, backend_type, plan, options, executable, producer = _fixture(
        "paged",
    )
    backend = backend_type()
    predecessor = backend.bind(
        process_id="p", plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c",
            tensors={"cache": seed_tensor}, metadata={"schema": "paged"},
            version=0, produced_by="async-test",
        ),
        **options,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    request_digest = canonical_cpu_request_digest(request_inputs)
    permit = AttemptPermit(
        "p", 0, 1, "request", request_digest, predecessor.causal_root, 0,
        plan.plan_digest, "nonce",
    )
    ledger = DeviceResourceLedger(4096)
    transfer_engine = TransferEngine(
        device="cpu", owner="failure-ingress", ledger=ledger,
    )
    transfer_engine.warm(request_inputs)
    ingress = transfer_engine.receive_bound(request_inputs, permit=permit)

    class Authority:
        def __init__(self):
            self.aborted = []

        def publish_v4_attempt(self, *_args, **_kwargs):
            raise AssertionError("package failure reached publication")

        def discard_v4_publication(self, *_args, **_kwargs):
            raise AssertionError("an unbuilt package cannot be discarded")

        def abort_v4_attempt(self, _capability, *, permit, cancelled):
            self.aborted.append((permit, cancelled))

    authority = Authority()
    def fail_package(_envelope):
        if failure_mode == "raises":
            raise RuntimeError("planted package failure")
        return object()

    publisher = AuthorityCompletionPublisher(
        authority=authority, capability="capability",
        publication_token=object(), attempt_permit=permit,
        build_package=fail_package,
    )
    program = ProgramArena(
        arena_id="failure-program", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    context = AuthorityAttemptContext(
        permit, predecessor, {"nested": {"version": 1}},
    )
    with pytest.raises(TypeError):
        context.deterministic_effect_metadata["nested"]["version"] = 2
    future = runtime.submit(
        process_id="p", ingress=ingress, publisher=publisher,
        attempt_context=context,
    )
    expected = (
        "planted package failure" if failure_mode == "raises"
        else "not a prepared V4 publication"
    )
    with pytest.raises((RuntimeError, AsyncRuntimeError), match=expected):
        future.result(timeout=2)
    assert authority.aborted == [(permit, False)]
    assert backend.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    torch.testing.assert_close(backend.snapshot_tensor("p"), seed_tensor)
    runtime.close()
    transfer_engine.close()
    backend.release_snapshot(predecessor)
    program.close()
    assert ledger.inventory()["used_bytes"] == 0
