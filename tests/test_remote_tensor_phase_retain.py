"""Retain phases stage compute/snapshot and publish once after completion."""
import gc
import weakref

import pytest
import torch

from djinn.core.operator_identity import identity_from_callable
from djinn.core.remote_tensor_contract import PHASE_RETAIN_SCHEMA, encode_tree
from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker, completed_delivery  # noqa: F401


@pytest.mark.parametrize("retire", [False, True])
def test_retain_joins_once_and_retires_completed_private_backing_without_gc(worker, monkeypatch, retire):
    import djinn.server.remote_tensor_runtime as runtime

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.))
        original_storages = set(session._versions)
        original = runtime.run_completion_safe
        joins, refs = [], []

        async def counted(operation, synchronize, **kwargs):
            def launch():
                result = operation()
                private, snapshot = result
                refs.extend(weakref.ref(value) for sid, value in private.handles.values()
                            if sid not in original_storages)
                assert snapshot.device.type == "cpu"
                return result

            def fence():
                assert refs and all(ref() is not None for ref in refs)
                synchronize()
                joins.append(True)

            return await original(launch, fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "run_completion_safe", counted)
            with session.phase(x, terminal_placement="retain", retire_outputs=retire) as phase:
                y = x + 1
                z = torch.relu(y)
                assert x.copy_(z) is x
        assert joins == [True]
        assert torch.equal(phase.materialized, torch.arange(8.) + 1)
        assert phase.placement == dict(phase="retained", moved_storages=[], failed_storages=[])
        record = worker.runtime.sessions[session.session_id]
        if retire:
            assert set(record.handles) == {x.handle_id}
            assert set(record.versions) == original_storages
            # No gc.collect(): completed private tables/closures must retire
            # before the worker returns its response and releases exclusion.
            assert refs and all(ref() is None for ref in refs)
            for stale in (y, z):
                with pytest.raises(RemoteTensorV2Error, match="released|stale"):
                    stale.materialize()
        else:
            assert len(record.handles) == 3
            assert torch.equal(y.materialize(), torch.arange(8.) + 1)
        assert torch.equal(x.materialize(), torch.arange(8.) + 1)


def test_retire_all_preserves_original_aliases_and_hidden_inplace_results(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(6.))
        alias = x.view(2, 3)
        out = session.tensor(torch.zeros(6))
        original_handles = set(session._views)
        original_storages = set(session._versions)
        for turn in range(3):
            with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
                assert alias.add_(1) is alias
                temporary = x.clone()
                assert temporary.add_(2) is temporary
                escaped_view = x.view(6)
                assert torch.add(x, x, out=out) is out
            assert torch.equal(phase.materialized, torch.arange(6.) + turn + 1)
            assert x.remote_view.version == alias.remote_view.version == turn + 1
            assert out.remote_view.version == turn + 1
            assert set(session._views) == original_handles
            assert set(session._versions) == original_storages
            record = worker.runtime.sessions[session.session_id]
            assert set(record.handles) == original_handles
            assert set(record.versions) == original_storages
            assert all(type(version) is int for version in record.versions.values())
            for stale in (temporary, escaped_view):
                with pytest.raises(RemoteTensorV2Error, match="released|stale"):
                    stale.materialize()
        assert torch.equal(out.materialize(), (torch.arange(6.) + 3) * 2)


def test_retirement_clears_shadow_even_when_completed_future_retains_outcome(worker, monkeypatch):
    import gc
    import djinn.server.remote_tensor_runtime as runtime

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(6.))
        alias = x.view(2, 3)
        original_handles, original_storages = set(session._views), set(session._versions)
        completion = runtime.run_completion_safe
        outcomes, refs = [], []

        async def keep_completed_outcome(operation, synchronize, **kwargs):
            result = await completion(operation, synchronize, **kwargs)
            # A completed concurrent Future/_Outcome is permitted to outlive
            # the awaiting request. Retain its actual tuple deliberately so
            # retirement cannot depend on prompt future destruction or GC.
            outcomes.append(result)
            refs.extend(weakref.ref(value) for sid, value in result[0].handles.values()
                        if sid not in original_storages)
            assert refs and all(ref() is not None for ref in refs)
            return result

        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(runtime, "run_completion_safe", keep_completed_outcome)
                with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
                    temporary = x + 1
                    new_view = temporary.view(2, 3)
                    x.copy_(new_view.reshape(6))
            assert len(outcomes) == 1
            shadow = outcomes[0][0]
            assert set(shadow.handles) == original_handles
            assert set(shadow.transaction_workspace.geometry) == original_handles
            assert set(shadow.transaction_workspace.logical) == original_storages
            assert all(ref() is None for ref in refs)
            assert torch.equal(phase.materialized, torch.arange(6.) + 1)
            assert torch.equal(alias.materialize(), (torch.arange(6.) + 1).reshape(2, 3))
            assert set(session._views) == original_handles
            assert set(session._versions) == original_storages
        finally:
            if gc_enabled:
                gc.enable()


@pytest.mark.parametrize("terminal", ["retain", "park"])
def test_snapshot_failure_changes_no_retain_values_but_legacy_park_stays_committed(worker, monkeypatch, terminal):
    import djinn.server.remote_tensor_runtime as runtime

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        original = runtime.run_completion_safe
        joins, replies = [], []
        serialize = SecureSerializer.serialize_response

        async def counted(operation, synchronize, **kwargs):
            def fence():
                synchronize()
                joins.append(True)
            return await original(operation, fence, **kwargs)

        def failed_snapshot(value):
            assert torch.equal(value, torch.ones(4))
            raise RuntimeError("retain snapshot failure after staged mutation")

        def capture(response):
            if response.get("error", "").startswith("retain snapshot failure"):
                replies.append(dict(response))
            return serialize(response)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "run_completion_safe", counted)
            patch.setattr(runtime, "_materialized_cpu_snapshot", failed_snapshot)
            patch.setattr(SecureSerializer, "serialize_response", staticmethod(capture))
            with pytest.raises(RemoteTensorV2Error, match="snapshot failure"):
                with session.phase(x, terminal_placement=terminal):
                    x.add_(1)
        assert len(joins) == (1 if terminal == "retain" else 2)
        assert len(replies) == 1
        reply = replies[0]
        assert reply["commit_state"] == ("uncommitted" if terminal == "retain" else "committed")
        assert reply["completion_state"] == "completed"
        record = worker.runtime.sessions[session.session_id]
        assert torch.equal(record.handles[x.handle_id][1],
                           torch.zeros(4) if terminal == "retain" else torch.ones(4))
        assert record.versions[x.storage_id] == (0 if terminal == "retain" else 1)
        assert session._ambiguous is (terminal == "park")
        assert worker.runtime.output_admission._outstanding_bytes == 0
        if terminal == "retain":
            assert torch.equal(x.materialize(), torch.zeros(4))


def test_retain_restores_dependencies_without_unrelated_parked_backing(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        spare = session.tensor(torch.full((4,), 7.))
        session.park()
        with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
            x.add_(1)
        assert torch.equal(phase.materialized, torch.ones(4))
        record = worker.runtime.sessions[session.session_id]
        assert record.handles[x.handle_id][1].device.type == "cpu"
        assert record.handles[spare.handle_id][1].device.type == "meta"
        assert spare.storage_id in worker.runtime.residency.parked
        assert not record.idle
        session.park()
        assert torch.equal(spare.materialize(), torch.full((4,), 7.))
        assert torch.equal(x.materialize(), torch.ones(4))


def test_retiring_results_does_not_bypass_transient_group_quota(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        worker.runtime.max_bytes = 40
        # Meta prospective backing fits (x plus clone = 32 bytes). The live
        # original, private write candidate and clone would require 48 bytes.
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            with session.phase(x, terminal_placement="retain", retire_outputs=True):
                x.add_(1)
                x.clone()
        assert worker.runtime.executions == before + 1
        assert not session._ambiguous
        assert x.remote_view.version == 0
        assert torch.equal(x.materialize(), torch.zeros(4))
        assert worker.runtime.output_admission._outstanding_bytes == 0


@pytest.mark.parametrize("terminal,retire", [("park", False), ("retain", False)])
def test_phase_response_cap_refuses_high_rank_before_execution(worker, terminal, retire):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        record = worker.runtime.sessions[session.session_id]
        # The request fits the 10 MiB serializer limit (~2.4 MiB), while eight
        # shape+stride publication descriptors exceed the 4 MiB response cap.
        nodes = [dict(
            operator=identity_from_callable(torch.ops.aten.view.default).to_dict(),
            args=encode_tree((x, [1] * 100000), lambda value: value.handle_id),
            kwargs=encode_tree({}, lambda value: value.handle_id),
            outputs=["group:rank" + str(index)],
        ) for index in range(8)]
        fields = dict(nodes=nodes, expected_versions=dict(record.versions),
                      materialize_handle=x.handle_id, materialize_bytes=4,
                      terminal_placement=terminal, retire_outputs=retire)
        if terminal == "retain":
            fields["phase_retain_schema"] = PHASE_RETAIN_SCHEMA
        before, versions = worker.runtime.executions, dict(record.versions)
        with pytest.raises(RemoteTensorV2Error, match="response metadata exceeds wire limit"):
            session._call("phase", **fields)
        assert worker.runtime.executions == before
        assert record.versions == versions
        assert set(record.handles) == {x.handle_id}
        assert not worker.runtime.residency.has_retained_backing()
        assert worker.runtime.output_admission._outstanding_bytes == 0
        assert not session._ambiguous


@pytest.mark.parametrize("payload", [4, 1024, 1028])
def test_phase_wire_cap_accounts_for_serializer_prefix_and_binary_entry(worker, monkeypatch, payload):
    import djinn.server.remote_tensor_groups as groups

    metadata = 700
    wire_bytes = metadata + 5 + (20 + payload if payload > 1024 else 0)
    request = dict(op="phase", materialize_bytes=payload)
    monkeypatch.setattr(groups, "response_max_bytes", lambda *args: wire_bytes)
    groups._validate_output_wire_bound(worker.runtime, request, metadata, payload)
    monkeypatch.setattr(groups, "response_max_bytes", lambda *args: wire_bytes - 1)
    with pytest.raises(ValueError, match="response metadata exceeds wire limit"):
        groups._validate_output_wire_bound(worker.runtime, request, metadata, payload)


@pytest.mark.parametrize("terminal,retire", [("park", False), ("retain", False), ("retain", True)])
@pytest.mark.parametrize("payload", [4, 1024, 1028])
def test_complete_phase_wire_envelope_fits_certified_plan(worker, monkeypatch, terminal, retire, payload):
    import struct
    import djinn.server.remote_tensor_groups as groups
    import djinn.frontend.core.remote_tensor_rpc as rpc

    plans, frames = [], []
    plan, exchange = groups.plan_output, rpc._exchange

    def capture_plan(*args, **kwargs):
        result = plan(*args, **kwargs)
        plans.append(result)
        return result

    def capture_exchange(*args, **kwargs):
        response, sent, received = exchange(*args, **kwargs)
        if response.get("group_committed"):
            copied = dict(response, data=bytes(response["data"]))
            body = SecureSerializer.serialize_response(copied)
            frames.append((len(body), struct.unpack(">I", body[1:5])[0]))
        return response, sent, received

    monkeypatch.setattr(groups, "plan_output", capture_plan)
    monkeypatch.setattr(rpc, "_exchange", capture_exchange)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(payload // 4))
        node = dict(operator=identity_from_callable(torch.ops.aten.add_.Tensor).to_dict(),
                    args=encode_tree((x, 1), lambda value: value.handle_id),
                    kwargs=encode_tree({}, lambda value: value.handle_id),
                    outputs=['group:' + '"\\\x00💥' * 12])
        fields = dict(nodes=[node], expected_versions=dict(session._versions),
                      materialize_handle=x.handle_id, materialize_bytes=payload,
                      terminal_placement=terminal, retire_outputs=retire,
                      _request_id='correlation:"\\\x00💥' * 200)
        if terminal == "retain":
            fields["phase_retain_schema"] = PHASE_RETAIN_SCHEMA
        session._call("phase", **fields)
        assert len(plans) == len(frames) == 1
        body_bytes, metadata_bytes = frames[0]
        assert plans[0]["metadata_bytes"] >= metadata_bytes
        assert 5 + plans[0]["metadata_bytes"] + (20 + payload if payload > 1024 else 0) >= body_bytes


@pytest.mark.parametrize("terminal,retire", [("park", False), ("retain", False), ("retain", True)])
def test_large_escaped_correlation_refused_before_phase_mutation(worker, terminal, retire):
    from djinn.core.remote_tensor_contract import response_max_bytes

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(1))
        record = worker.runtime.sessions[session.session_id]
        node = dict(operator=identity_from_callable(torch.ops.aten.add_.Tensor).to_dict(),
                    args=encode_tree((x, 1), lambda value: value.handle_id),
                    kwargs=encode_tree({}, lambda value: value.handle_id), outputs=["group:result"])
        # The request fits the serializer. Echoing this escaped string leaves
        # less room than a success envelope, but enough for the early refusal.
        cap = response_max_bytes(session.max_bytes, "phase", 4)
        fields = dict(nodes=[node], expected_versions=dict(record.versions),
                      materialize_handle=x.handle_id, materialize_bytes=4,
                      terminal_placement=terminal, retire_outputs=retire,
                      _request_id="\\" * ((cap - 700) // 2))
        if terminal == "retain":
            fields["phase_retain_schema"] = PHASE_RETAIN_SCHEMA
        before = worker.runtime.executions
        with pytest.raises(Exception):
            # An arbitrary raw caller can also make an error echo exceed its
            # own response cap; the required invariant is no device effects.
            session._call("phase", **fields)
        assert worker.runtime.executions == before
        assert record.versions[x.storage_id] == 0
        assert torch.equal(record.handles[x.handle_id][1], torch.zeros(1))
        assert worker.runtime.output_admission._outstanding_bytes == 0


@pytest.mark.parametrize("op", ["materialize", "observe", "observe_many", "phase"])
def test_output_metadata_reserves_complete_correlation_echo(worker, monkeypatch, op):
    import json
    from djinn.server.remote_tensor_groups import validate_output_metadata

    request = dict(op=op, session_id="session", epoch=1, sequence=1,
                   materialize_bytes=4, region=dict(exports=["group:value"]),
                   _request_id='"\\\x00💥' * 20000)
    if op == "phase":
        # Phase builds its full envelope in plan_output; the end-to-end test
        # above covers it. This branch checks the shared correlation typing.
        from djinn.server.remote_tensor_groups import phase_options
        request.update(terminal_placement="retain", phase_retain_schema=PHASE_RETAIN_SCHEMA)
        request["_request_id"] = b"unsupported binary correlation"
        with pytest.raises(ValueError, match="correlation ID must be a string"):
            phase_options(request)
        return
    plan = dict(geometry=((((1,), "torch.float32"),),), payload_bytes=4,
                metadata_bytes=4096, terminal_bytes=0)
    validate_output_metadata(worker.runtime, request, plan)
    assert plan["metadata_bytes"] >= len(json.dumps(request["_request_id"]).encode("utf-8"))
    request["_request_id"] = b"unsupported binary correlation"
    with pytest.raises(ValueError, match="correlation ID must be a string"):
        validate_output_metadata(worker.runtime, request, plan)


@pytest.mark.parametrize("bad", [dict(phase_retain_schema="old"), dict(retire_outputs=1),
                                dict(terminal_placement="park", retire_outputs=True)])
def test_worker_independently_refuses_bad_retain_envelope_before_launch(worker, bad):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        record = worker.runtime.sessions[session.session_id]
        node = dict(operator=identity_from_callable(torch.ops.aten.add_.Tensor).to_dict(),
                    args=encode_tree((x, 1), lambda value: value.handle_id),
                    kwargs=encode_tree({}, lambda value: value.handle_id), outputs=["group:result"])
        fields = dict(nodes=[node], expected_versions=dict(record.versions),
                      materialize_handle=x.handle_id, materialize_bytes=16,
                      terminal_placement="retain", retire_outputs=True,
                      phase_retain_schema=PHASE_RETAIN_SCHEMA)
        fields.update(bad)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error):
            session._call("phase", **fields)
        assert worker.runtime.executions == before
        assert torch.equal(x.materialize(), torch.zeros(4))
        assert not session._ambiguous


def test_retain_reply_loss_commits_once_and_disables_followup(worker, monkeypatch, completed_delivery):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        serialize = SecureSerializer.serialize_response_segments
        replies = []

        def lose(response):
            if response.get("phase_retain_schema") == PHASE_RETAIN_SCHEMA:
                replies.append(dict(response))
                raise RuntimeError("lost committed retain reply")
            return serialize(response)

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, "serialize_response_segments", staticmethod(lose))
            with pytest.raises(RemoteTensorV2Error, match="lost committed retain reply"):
                with session.phase(x, terminal_placement="retain", retire_outputs=True):
                    temporary = x + 1
                    x.copy_(temporary)
        assert len(replies) == 1 and replies[0]["commit_state"] == "committed"
        assert worker.runtime.executions == before + 2
        assert session._ambiguous
        record = worker.runtime.sessions[session.session_id]
        assert set(record.handles) == {x.handle_id}
        assert record.versions[x.storage_id] == 1
        assert torch.equal(record.handles[x.handle_id][1], torch.ones(4))
        with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
            with session.phase(x, terminal_placement="retain", retire_outputs=True):
                x.add_(1)
        assert worker.runtime.executions == before + 2
        completed_delivery(session.session_id, "phase")
        assert worker.runtime.output_admission._outstanding_bytes == 0


@pytest.mark.parametrize("partial_snapshot", [False, True])
def test_failed_retain_fence_quarantines_private_candidates_and_output_charge(worker, monkeypatch, partial_snapshot):
    import djinn.server.remote_tensor_runtime as runtime
    import djinn.server.completion_safe_launch as completion

    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.zeros(4))
        original = runtime.run_completion_safe
        refs, fenced = [], []

        def failed_snapshot(value):
            snapshot = torch.empty_like(value)
            snapshot.copy_(value)
            refs.extend((weakref.ref(value), weakref.ref(snapshot)))
            raise RuntimeError("partial retain snapshot")

        async def broken(operation, synchronize, **kwargs):
            def launch():
                result = operation()
                refs.extend(weakref.ref(value) for _, value in result[0].handles.values())
                refs.append(weakref.ref(result[1]))
                return result

            def fail_fence():
                synchronize()
                fenced.append(True)  # CPU work really completed in this fake failure.
                raise RuntimeError("injected retain terminal fence failure")

            return await original(launch, fail_fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(completion, "_completion_fault", None)
            patch.setattr(completion, "_quarantine", [])
            patch.setattr(runtime, "run_completion_safe", broken)
            if partial_snapshot:
                patch.setattr(runtime, "_materialized_cpu_snapshot", failed_snapshot)
            with pytest.raises(RemoteTensorV2Error, match="synchronization"):
                with session.phase(x, terminal_placement="retain", retire_outputs=True):
                    temporary = x + 1
                    x.copy_(temporary)
            assert fenced and refs and all(ref() is not None for ref in refs)
            assert completion._quarantine
            assert worker.runtime.output_admission._outstanding_bytes > 0
            record = worker.runtime.sessions[session.session_id]
            assert record.versions[x.storage_id] == 0
            assert torch.equal(record.handles[x.handle_id][1], torch.zeros(4))
            with pytest.raises(completion.GpuCompletionUnknown):
                completion.assert_gpu_completion_known()
            # Only this CPU control may drain the deliberately fake failure;
            # production offers no reset of unknown CUDA completion.
            retained = list(completion._quarantine)
            completion._completion_fault = None
            completion._quarantine.clear()
            for owner in retained:
                if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                    owner[1].release()
                    owner[2][1].release()
    finally:
        session.close()


def test_known_completed_cancellation_does_not_leave_private_backing_in_retained_outcome(worker, monkeypatch):
    import asyncio
    from djinn.server import owned_thread
    owned = owned_thread.run_owned_thread
    held, refs, cancelled = [], [], []
    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.zeros(8))
        original_handles, original_storages = set(session._views), set(session._versions)
        async def known_completed_cancel(function, *args, **kwargs):
            outcome, cancellation = await owned(function, *args, **kwargs)
            value = getattr(outcome, 'value', None)
            if type(value) is tuple and len(value) == 2 and hasattr(value[0], 'transaction_workspace'):
                held.append(outcome)
                refs.extend(weakref.ref(tensor) for _, tensor in value[0].handles.values())
                refs.append(weakref.ref(value[1]))
                assert outcome.completion_error is None
                cancellation = asyncio.CancelledError('deferred after actual completed CPU work')
                cancelled.append(cancellation)
                return outcome, cancellation
            return outcome, cancellation
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owned_thread, 'run_owned_thread', known_completed_cancel)
                with pytest.raises((EOFError, ConnectionError)):
                    with session.phase(x, terminal_placement='retain', retire_outputs=True):
                        y = x + 1
                        x.copy_(y)
            assert held and refs
            record = worker.runtime.sessions[session.session_id]
            assert set(record.handles) == original_handles
            assert record.versions[x.storage_id] == 0
            assert worker.runtime.output_admission._outstanding_bytes == 0
            assert record.lease.resource_borrows == 0
            assert all(ref() is None for ref in refs), 'completed cancelled outcome still owns uncharged private backing'
        finally:
            held.clear()
            cancelled.clear()
            if gc_enabled:
                gc.enable()
    finally:
        session.close()


def test_known_completed_failure_plus_cancellation_drops_partial_error_buffers(worker, monkeypatch):
    import asyncio
    from djinn.server import owned_thread
    from djinn.server import remote_tensor_runtime as runtime
    owned = owned_thread.run_owned_thread
    held, refs = [], []
    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.zeros(8))
        async def known_completed_failed_cancel(function, *args, **kwargs):
            outcome, cancellation = await owned(function, *args, **kwargs)
            failure = getattr(outcome, 'launch_error', None)
            if failure is not None and 'independent partial snapshot' in str(failure):
                held.append(outcome)
                assert outcome.completion_error is None
                return outcome, asyncio.CancelledError('deferred cancellation after failed completed CPU work')
            return outcome, cancellation
        def partial_snapshot(value):
            target = torch.empty_like(value)
            target.copy_(value)
            refs.extend((weakref.ref(value), weakref.ref(target)))
            raise RuntimeError('independent partial snapshot')
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owned_thread, 'run_owned_thread', known_completed_failed_cancel)
                patch.setattr(runtime, '_materialized_cpu_snapshot', partial_snapshot)
                with pytest.raises((EOFError, ConnectionError)):
                    with session.phase(x, terminal_placement='retain', retire_outputs=True):
                        x.add_(1)
            assert held and refs
            record = worker.runtime.sessions[session.session_id]
            assert record.versions[x.storage_id] == 0
            assert worker.runtime.output_admission._outstanding_bytes == 0
            assert record.lease.resource_borrows == 0
            assert all(ref() is None for ref in refs), 'known-completed cancelled launch_error still owns partial buffers'
        finally:
            held.clear()
            if gc_enabled:
                gc.enable()
    finally:
        session.close()


@pytest.mark.parametrize('cut', ['publication_preparation', 'wire_view'])
def test_postjoin_python_refusal_drops_completed_shadow_and_snapshot(worker, monkeypatch, cut, completed_delivery):
    from djinn.server import owned_thread
    from djinn.server import remote_tensor_runtime as runtime
    from djinn.server import remote_tensor_groups as groups
    owned = owned_thread.run_owned_thread
    held, refs, errors = [], [], []
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(8))
        original_storages = set(session._versions)
        async def completed_outcome(function, *args, **kwargs):
            outcome, cancellation = await owned(function, *args, **kwargs)
            value = getattr(outcome, 'value', None)
            if type(value) is tuple and len(value) == 2 and hasattr(value[0], 'transaction_workspace'):
                held.append(outcome)
                refs.extend(weakref.ref(tensor) for sid, tensor in value[0].handles.values()
                            if sid not in original_storages)
                refs.append(weakref.ref(value[1]))
            return outcome, cancellation
        def fail(*args, **kwargs):
            error = RuntimeError('independent completed postjoin ' + cut)
            errors.append(error)
            raise error
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owned_thread, 'run_owned_thread', completed_outcome)
                if cut == 'publication_preparation':
                    patch.setattr(groups, 'prepare_group_publication', fail)
                else:
                    patch.setattr(runtime, '_materialized_wire_data', fail)
                with pytest.raises(RemoteTensorV2Error, match='independent completed postjoin'):
                    with session.phase(x, terminal_placement='retain', retire_outputs=True):
                        y = x + 1
                        x.copy_(y)
            # Peer receipt can precede the queued admission reconciliation.
            # Check final accounting at the existing server-task boundary.
            completed_delivery(session.session_id, "phase")
            assert held and refs and errors
            record = worker.runtime.sessions[session.session_id]
            assert record.versions[x.storage_id] == 0
            assert worker.runtime.output_admission._outstanding_bytes == 0
            assert record.lease.resource_borrows == 0
            assert all(ref() is None for ref in refs), 'postjoin Python error owns uncharged completed buffers'
            assert not session._ambiguous
        finally:
            held.clear()
            errors.clear()
            if gc_enabled:
                gc.enable()

