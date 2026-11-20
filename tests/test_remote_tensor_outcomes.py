"""Failure-cut controls for the public eager tensor mutation boundary."""
from dataclasses import replace


import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.core.remote_tensor_contract import OUTCOME_SCHEMA, validate_outcome
from tests.test_remote_tensor_rpc import worker  # noqa: F401


@pytest.mark.parametrize("completion,placement", [
    ("not_launched", "completed"),
    ("completed", "unchanged"),
])
def test_successful_phase_requires_completed_work_and_terminal_placement(completion, placement):
    request = dict(op="phase", session_id="session", epoch=1, sequence=2)
    response = dict(
        status="success", outcome_schema=OUTCOME_SCHEMA,
        outcome_identity=dict(session_id="session", epoch=1, sequence=2,
                              worker_epoch="worker"),
        commit_state="committed", completion_state=completion,
        placement_state=placement, request_consumed=True, worker_health="usable",
    )
    with pytest.raises(ValueError):
        validate_outcome(response, request, "worker")


def _value(worker, session, handle):
    return worker.runtime.sessions[session.session_id].handles[handle][1].clone()


def test_committed_mutation_serialization_failure_cannot_be_retried(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id
        serialize = SecureSerializer.serialize_response
        fired = []

        def fail_committed_reply(response, *args, **kwargs):
            if not fired and 'result' in response:
                fired.append(True)
                raise RuntimeError('injected serialization after commit')
            return serialize(response, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(fail_committed_reply))
            with pytest.raises(Exception, match='serializ|ambiguous|outcome'):
                x.add_(1)
        assert fired
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
        assert session._ambiguous
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            x.add_(1)
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))


def test_diagnostic_failure_does_not_disguise_committed_mutation(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id

        stats = worker.runtime.stats
        failures = []

        def fail_stats():
            if torch.equal(_value(worker, session, handle), torch.tensor([2.0])):
                failures.append(True)
                raise RuntimeError('injected diagnostic failure')
            return stats()

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, 'stats', fail_stats)
            call = session._call
            def with_diagnostics(op, **fields):
                fields['include_stats'] = True
                return call(op, **fields)
            patch.setattr(session, '_call', with_diagnostics)
            assert x.add_(1) is x
        assert failures == [True]
        assert not session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
        assert x.remote_view.version == 1


@pytest.mark.parametrize('corruption', ['missing', 'invalid_commit', 'wrong_identity', 'false_completion'])
def test_malformed_mutation_outcome_disables_followup(worker, monkeypatch, corruption):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id
        serialize = SecureSerializer.serialize_response
        fired = []

        def corrupt(response, *args, **kwargs):
            if not fired and 'result' in response:
                fired.append(True)
                response = dict(response)
                if corruption == 'missing':
                    response.pop('commit_state', None)
                elif corruption == 'invalid_commit':
                    response['commit_state'] = 'probably_committed'
                elif corruption == 'false_completion':
                    response['completion_state'] = 'not_launched'
                else:
                    response['outcome_identity'] = dict(
                        session_id='foreign', epoch=999, sequence=999, worker_epoch='foreign'
                    )
            return serialize(response, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(corrupt))
            with pytest.raises(RemoteTensorV2Error):
                x.add_(1)
        assert fired and session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            x.add_(1)


def test_known_uncommitted_staged_failure_keeps_client_usable(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        prepare = worker.runtime._prepare

        def fail_after_staging(record, request):
            prepared = prepare(record, request)

            def execute():
                prepared.operation()
                raise RuntimeError('injected staged failure')

            return replace(prepared, operation=execute)

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, '_prepare', fail_after_staging)
            with pytest.raises(RemoteTensorV2Error, match='injected staged failure'):
                x.add_(1)
        assert not session._ambiguous
        assert torch.equal(x.materialize(), torch.ones(1))
        x.add_(1)
        assert torch.equal(x.materialize(), torch.tensor([2.0]))


def test_malformed_committed_result_disables_followup(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id
        serialize = SecureSerializer.serialize_response
        fired = []

        def corrupt(response, *args, **kwargs):
            if not fired and 'result' in response:
                fired.append(True)
                response = dict(response)
                response['result'] = {'tensor': {'handle': 'malformed'}}
            return serialize(response, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(corrupt))
            with pytest.raises(Exception):
                x.add_(1)
        assert fired and session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            x.add_(1)


def test_rejected_unconsumed_sequence_disables_followup(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id
        session._sequence += 1  # A request gap cannot be repaired by automatic replay.
        with pytest.raises(RemoteTensorV2Error, match='sequence'):
            x.add_(1)
        assert session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.ones(1))
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            x.add_(1)


def test_local_serialization_failure_does_not_consume_sequence(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        client_sequence = session._sequence
        worker_sequence = worker.runtime.sessions[session.session_id].sequence

        def refuse_request(*args, **kwargs):
            raise ValueError('local serialization refusal')

        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_request', staticmethod(refuse_request))
            with pytest.raises(ValueError, match='local serialization refusal'):
                x.add_(1)
        assert session._sequence == client_sequence
        assert worker.runtime.sessions[session.session_id].sequence == worker_sequence
        assert not session._ambiguous
        x.add_(1)
        assert torch.equal(x.materialize(), torch.tensor([2.0]))


def test_failed_joined_launch_reports_completed_uncommitted(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id
        prepare = worker.runtime._prepare
        serialize = SecureSerializer.serialize_response
        errors = []

        def fail_after_staging(record, request):
            prepared = prepare(record, request)

            def execute():
                prepared.operation()
                raise RuntimeError('joined launch failure')

            return replace(prepared, operation=execute)

        def observe(response, *args, **kwargs):
            if response.get('error') == 'joined launch failure':
                errors.append(dict(response))
            return serialize(response, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, '_prepare', fail_after_staging)
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(observe))
            with pytest.raises(RemoteTensorV2Error, match='joined launch failure'):
                x.add_(1)
        assert len(errors) == 1
        assert errors[0]['completion_state'] == 'completed'
        assert errors[0]['commit_state'] == 'uncommitted'
        assert errors[0]['worker_health'] == 'usable'
        assert errors[0]['request_consumed'] is True
        assert not session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.ones(1))


def test_admission_usage_failure_refuses_before_mutation(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id

        def fail_stats():
            raise RuntimeError('admission inventory unavailable')

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, 'resident_bytes', fail_stats)
            with pytest.raises(RemoteTensorV2Error, match='admission inventory unavailable'):
                x.add_(1)
        assert not session._ambiguous
        assert torch.equal(_value(worker, session, handle), torch.ones(1))
        x.add_(1)
        assert torch.equal(x.materialize(), torch.tensor([2.0]))


def test_completed_restore_survives_failed_value_transaction(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle, storage = x.handle_id, x.storage_id
        session.park()
        assert storage in worker.runtime.residency.parked
        prepare = worker.runtime._prepare
        serialize = SecureSerializer.serialize_response
        errors = []

        def fail_after_staging(record, request):
            prepared = prepare(record, request)

            def execute():
                prepared.operation()
                raise RuntimeError('value failure after restoration')

            return replace(prepared, operation=execute)

        def observe(response, *args, **kwargs):
            if response.get('error') == 'value failure after restoration':
                errors.append(dict(response))
            return serialize(response, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, '_prepare', fail_after_staging)
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(observe))
            with pytest.raises(RemoteTensorV2Error, match='value failure after restoration'):
                x.add_(1)
        assert storage not in worker.runtime.residency.parked
        assert torch.equal(_value(worker, session, handle), torch.ones(1))
        assert len(errors) == 1
        assert errors[0]['commit_state'] == 'uncommitted'
        assert errors[0]['placement_state'] == 'completed'
        assert errors[0]['completion_state'] == 'completed'
        assert not session._ambiguous
        x.add_(1)
        assert torch.equal(x.materialize(), torch.tensor([2.0]))


def test_postcommit_unknown_completion_is_not_hidden_by_diagnostics(worker, monkeypatch):
    import weakref
    from djinn.server import completion_safe_launch as completion
    from djinn.server.completion_safe_launch import GpuCompletionUnknown

    with monkeypatch.context() as fault_patch:
        fault_patch.setattr(completion, '_completion_fault', None)
        fault_patch.setattr(completion, '_quarantine', [])
        with RemoteTensorSession(worker.address) as session:
            x = session.tensor(torch.ones(1))
            handle = x.handle_id
            record = worker.runtime.sessions[session.session_id]
            original = weakref.ref(record.handles[handle][1])
            stats = worker.runtime.stats
            serialize = SecureSerializer.serialize_response
            errors = []

            def fail_after_commit():
                if torch.equal(_value(worker, session, handle), torch.tensor([2.0])):
                    raise GpuCompletionUnknown('injected postcommit observation fault')
                return stats()

            def observe(response, *args, **kwargs):
                if response.get('error_type') == 'GpuCompletionUnknown':
                    errors.append(dict(response))
                return serialize(response, *args, **kwargs)

            try:
                with monkeypatch.context() as patch:
                    patch.setattr(worker.runtime, 'stats', fail_after_commit)
                    patch.setattr(SecureSerializer, 'serialize_response', staticmethod(observe))
                    call = session._call
                    def with_diagnostics(op, **fields):
                        fields['include_stats'] = True
                        return call(op, **fields)
                    patch.setattr(session, '_call', with_diagnostics)
                    with pytest.raises(RemoteTensorV2Error, match='GPU_COMPLETION_UNKNOWN'):
                        x.add_(1)
                assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
                assert len(errors) == 1
                assert errors[0]['commit_state'] == 'committed'
                assert errors[0]['completion_state'] == 'unknown'
                assert errors[0]['worker_health'] == 'restart_required'
                assert 'diagnostics_unavailable' not in errors[0]
                assert session._ambiguous
                with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
                    x.add_(1)
                # Causal unknown after publication now poisons the actual
                # process gate and keeps original/prepared as well as newly
                # committed backing and request accounting in quarantine.
                assert original() is not None
                assert record.handles[handle][1] is not original()
                assert record.lease.resource_borrows > 0
                assert record.lease.request_holds
                assert completion._quarantine
                with pytest.raises(GpuCompletionUnknown):
                    completion.assert_gpu_completion_known()
            finally:
                # This is an injected CPU-only diagnostic error: no device
                # work is pending. Production has no poison reset/recovery.
                # Retire only this test's exact quarantined holds before the
                # session context attempts its ordinary close.
                retained = list(completion._quarantine)
                completion._completion_fault = None
                completion._quarantine.clear()
                for owner in retained:
                    if type(owner) is tuple and len(owner) == 3 and owner[0] is worker.runtime:
                        owner[1].release()


def test_alias_correction_failure_after_commit_disables_followup(worker, monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as rpc

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        handle = x.handle_id

        def fail_alias_correction(*args, **kwargs):
            raise RuntimeError('injected alias correction failure')

        with monkeypatch.context() as patch:
            patch.setattr(rpc, 'return_and_correct_aliasing', fail_alias_correction)
            with pytest.raises(RuntimeError, match='injected alias correction failure'):
                x.add_(1)
        assert torch.equal(_value(worker, session, handle), torch.tensor([2.0]))
        assert session._ambiguous
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            x.add_(1)
