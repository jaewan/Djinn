"""Proposed actual-code regressions; require runtime_effect_guard.patch applied.

CPU only. These are not historical GPU recertification or C3 value evidence.
Until main applies the separately reviewed patch, the refusal tests should fail
against the current accepted in-place program surface; that is the before arm.
"""
from contextlib import nullcontext
import copy
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from djinn.core.state_program import (
    STATE_PROGRAM_SCHEMA_VERSION, state_program_digest, state_program_batch_digest,
)
from djinn.evaluation.real_state_protocol import SMOKE_CONFIGS
from djinn.evaluation.state_program_workloads import state_program_spec
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.state_program_executor import (
    InvalidStateProgram, execute_state_program, execute_state_program_batch,
)
from djinn.server.subgraph_executor import SubgraphExecutor


def scalar(value):
    return {'type': 'scalar', 'value': value}


def op(index, name, inputs, kwargs=None):
    return dict(op_id=index, operation='aten::' + name, inputs=inputs,
                kwargs={} if kwargs is None else kwargs)


def request(operations):
    result = dict(schema_version=STATE_PROGRAM_SCHEMA_VERSION, session_id='A',
        transition_id='test', expected_versions={'a': 0}, state_inputs={1: 'a'},
        input_tensors={}, operations=operations, state_outputs={'a': operations[-1]['op_id']},
        result_outputs={})
    result['program_digest'] = state_program_digest(**{key: result[key] for key in (
        'session_id', 'transition_id', 'expected_versions', 'state_inputs',
        'input_tensors', 'operations', 'state_outputs', 'result_outputs')})
    return result


@pytest.fixture
def actual(monkeypatch):
    assert not torch.cuda.is_initialized()
    from djinn.frontend.core import execution_mode
    monkeypatch.setattr(execution_mode, '_worker_policy', None)
    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    store.persist(state_id='a', session_id='A', tensor=torch.tensor([1.0, 2.0]))
    store.persist(state_id='other', session_id='B', tensor=torch.tensor([7.0]))
    executor = SubgraphExecutor(0)
    executor.device = torch.device('cpu')
    yield store, executor
    store.release_session('A')
    store.release_session('B')
    assert store.stats()['entries'] == 0
    assert not torch.cuda.is_initialized()


BAD_GRAPHS = [
    [op(2, 'add_.Tensor', [1, scalar(10.0)])],
    [op(2, 'view.default', [1, {'type': 'list', 'value': [2]}]),
     op(3, 'add_.Tensor', [2, scalar(10.0)])],
    [op(2, 'add', [1, 1], {'out': 1})],
    [op(2, 'add.out', [1, 1], {'out': 1})],
    [op(2, 'add.Scalar_out', [1, scalar(2.0)])],
    [op(2, 'rand_like.default', [1])],
    [op(2, 'batch_norm.default', [1])],
    [op(2, 'float', [1])],  # Previously eligible for tensor-method fallback.
    [op(2, 'nonexistent_default', [1])],
    [op(2, 'mul.Tensor', [1, 1], {'arbitrary': True})],
]


@pytest.mark.parametrize('graph', BAD_GRAPHS)
def test_unsafe_whole_dag_refuses_before_actual_borrow_and_executor(actual, monkeypatch, graph):
    store, executor = actual
    counts = {'borrow': 0, 'executor': 0}
    begin, execute = store._begin_borrow_locked, executor.execute_bounded_program
    def observed_begin(entry):
        counts['borrow'] += 1
        return begin(entry)
    def observed_execute(*args, **kwargs):
        counts['executor'] += 1
        return execute(*args, **kwargs)
    monkeypatch.setattr(store, '_begin_borrow_locked', observed_begin)
    monkeypatch.setattr(executor, 'execute_bounded_program', observed_execute)
    # A valid leading operation must not execute before the later unsafe one.
    graph = [op(99, 'add.Tensor', [1, 1]), *copy.deepcopy(graph)]
    with pytest.raises(InvalidStateProgram, match='state_program_pure_v1'):
        execute_state_program(store=store, executor=executor, request=request(graph),
                              publication_guard=nullcontext)
    assert counts == {'borrow': 0, 'executor': 0}
    value, version = store.read_versioned(state_id='a', session_id='A')
    assert value.tolist() == [1.0, 2.0] and version == 0
    assert store.read(state_id='other', session_id='B').tolist() == [7.0]
    assert not store._transition_receipts


def test_batch_unsafe_template_refuses_before_any_borrow(actual, monkeypatch):
    store, executor = actual
    template = request([op(2, 'add_.Tensor', [1, scalar(10.0)])])
    steps = [dict(transition_id='batch-' + str(i), expected_versions={'a': i},
                  input_tensors={}, chain_step=None) for i in range(2)]
    batch = {key: template[key] for key in (
        'schema_version', 'session_id', 'state_inputs', 'operations', 'state_outputs', 'result_outputs')}
    batch['steps'] = steps
    batch['batch_digest'] = state_program_batch_digest(**{key: batch[key] for key in (
        'session_id', 'state_inputs', 'operations', 'state_outputs', 'result_outputs', 'steps')})
    def no_borrow(_entry):
        raise AssertionError('unsafe batch reached authoritative borrow')
    monkeypatch.setattr(store, '_begin_borrow_locked', no_borrow)
    with pytest.raises(InvalidStateProgram, match='state_program_pure_v1'):
        execute_state_program_batch(store=store, executor=executor, request=batch,
                                    publication_guard=nullcontext)
    assert store.read(state_id='a', session_id='A').tolist() == [1.0, 2.0]
    assert not store._transition_receipts


def test_direct_bounded_executor_cannot_bypass_effect_guard(actual):
    from djinn.server.state_program_effects import UnsafeStateProgramEffect
    _store, executor = actual
    tensor = torch.tensor([1.0, 2.0])
    with pytest.raises(UnsafeStateProgramEffect, match='state_program_pure_v1'):
        executor.execute_bounded_program(BAD_GRAPHS[0], [2], {'1': tensor})
    assert tensor.tolist() == [1.0, 2.0]


def test_pure_later_failure_preserves_snapshot_and_zero_receipts(actual):
    store, executor = actual
    graph = [op(2, 'add.Tensor', [1, scalar(10.0)]),
             op(3, 'view.default', [2, {'type': 'list', 'value': [3]}])]
    with pytest.raises(RuntimeError, match="shape '\\[3\\]' is invalid"):
        execute_state_program(store=store, executor=executor, request=request(graph),
                              publication_guard=nullcontext)
    value, version = store.read_versioned(state_id='a', session_id='A')
    assert value.tolist() == [1.0, 2.0] and version == 0
    assert store._entries['a'].active_borrows == 0 and not store._transition_receipts


@pytest.mark.parametrize('name', ['add', 'add.Tensor', 'add.Scalar'])
def test_pure_success_is_not_over_refused_and_replay_skips_execution(actual, name):
    store, executor = actual
    program = request([op(2, name, [1, scalar(10.0)])])
    before = program['program_digest']
    first = execute_state_program(store=store, executor=executor, request=program)
    again = execute_state_program(store=store, executor=executor, request=program)
    assert store.read_versioned(state_id='a', session_id='A')[0].tolist() == [11.0, 12.0]
    assert first['versions'] == again['versions'] == {'a': 1}
    assert first['replayed'] is False and again['replayed'] is True
    assert program['program_digest'] == before
    assert executor.stats['subgraphs_executed'] == 1


def test_read_only_view_publication_uses_independent_staging(actual):
    store, executor = actual
    old = store._entries['a'].device_tensor
    receipt = execute_state_program(store=store, executor=executor,
        request=request([op(2, 'view.default', [1, {'type': 'tuple', 'value': [2, 1]}])]))
    assert receipt['versions'] == {'a': 1}
    new = store._entries['a'].device_tensor
    assert new.shape == (2, 1) and new.data_ptr() != old.data_ptr()
    assert old.tolist() == [1.0, 2.0]


def test_generic_dispatcher_and_special_handler_are_not_on_bounded_path(actual, monkeypatch):
    store, executor = actual
    def forbidden(*_args, **_kwargs):
        raise AssertionError('unreviewed universal route reached')
    monkeypatch.setattr(executor.universal_dispatcher, 'dispatch', forbidden)
    monkeypatch.setitem(executor.universal_dispatcher.special_handlers, 'add', forbidden)
    receipt = execute_state_program(store=store, executor=executor,
        request=request([op(2, 'add.Tensor', [1, 1])]))
    assert receipt['versions'] == {'a': 1}
    assert store.read(state_id='a', session_id='A').tolist() == [2.0, 4.0]


@pytest.mark.parametrize('name', ['add_.Tensor', 'add.out', 'rand_like.default', 'batch_norm.default'])
def test_schema_write_and_effect_tags_are_a_second_fence(name):
    from djinn.server.state_program_effects import _check_schema, UnsafeStateProgramEffect
    packet, overload = name.split('.')
    native = getattr(getattr(torch.ops.aten, packet), overload)
    with pytest.raises(UnsafeStateProgramEffect):
        _check_schema(native, 'aten::' + name)


def test_read_only_alias_schema_is_not_globally_rejected():
    from djinn.server.state_program_effects import _check_schema
    _check_schema(torch.ops.aten.view.default, 'aten::view.default')


def test_strict_capability_refusal_and_exact_admission_are_preserved(actual):
    from djinn.frontend.core.capability_manifest import CapabilityManifest, CapabilityEntry, CapabilityClass, CapabilityLevel
    from djinn.frontend.core.operator_identity import schema_hash
    from djinn.frontend.core.execution_mode import strict_mode, MissingOperatorIdentityError, OperatorNotAdmittedError, collect_decisions
    _store, executor = actual
    schema = str(torch.ops.aten.add.Tensor._schema)
    entry = CapabilityEntry('aten::add.Tensor', schema, schema_hash(schema),
        CapabilityClass.EXACT_GENERIC, certified=True, level=CapabilityLevel.APPLICATION_CERTIFIED)
    manifest = CapabilityManifest(torch.__version__, {'aten::add.Tensor': entry})
    tensors = {'1': torch.tensor([1.0])}
    with strict_mode(manifest=manifest):
        with pytest.raises(MissingOperatorIdentityError):
            executor.execute_bounded_program([op(2, 'add', [1, 1])], [2], tensors)
        with pytest.raises(OperatorNotAdmittedError):
            executor.execute_bounded_program([op(2, 'mul.Tensor', [1, 1])], [2], tensors)
        with collect_decisions() as decisions:
            result = executor.execute_bounded_program([op(2, 'add.Tensor', [1, 1])], [2], tensors)
        assert result[2].item() == 2.0
        assert len(decisions) == 1 and decisions[0].qualified_name == 'aten::add.Tensor'


def _runner():
    path = Path(__file__).resolve().parents[3] / 'scripts/djinn_real_state_workloads.py'
    spec = importlib.util.spec_from_file_location('c3_proposed_real_workload_runner', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('name', ['gru', 'kalman', 'conjugate_gradient'])
@pytest.mark.parametrize('batched', [False, True])
def test_real_workload_graphs_match_native_without_universal_dispatch(actual, monkeypatch, name, batched):
    _base_store, executor = actual
    runner = _runner()
    prepared = runner._prepare(name, dict(SMOKE_CONFIGS[name]), torch.device('cpu'))
    expected, _chain = runner._run_reference(prepared)
    # Use the real client runner's resident selection. CG's target is a native
    # task-quality oracle constant, not a frozen transition operand.
    spec, values = runner._transition_resident_tensors(prepared)
    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    for key, value in values.items():
        store.persist(state_id=key, session_id=name, tensor=value)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('real workload used universal dispatcher instead of finite resolver')
    monkeypatch.setattr(executor.universal_dispatcher, 'dispatch', forbidden)
    versions = {key: 0 for key in values}
    base = dict(schema_version=STATE_PROGRAM_SCHEMA_VERSION, session_id=name,
                state_inputs=spec.state_inputs, operations=spec.operations,
                state_outputs=spec.state_outputs, result_outputs={})
    try:
        if batched:
            steps = []
            for index, inputs in enumerate(prepared.step_inputs):
                steps.append(dict(transition_id=name + '-' + str(index),
                    expected_versions=dict(versions), input_tensors={
                        key: inputs[label] for key, label in spec.ordinary_inputs.items()}, chain_step=None))
                for key in spec.state_outputs:
                    versions[key] += 1
            program = dict(base, steps=steps)
            program['batch_digest'] = state_program_batch_digest(**{key: program[key] for key in (
                'session_id', 'state_inputs', 'operations', 'state_outputs', 'result_outputs', 'steps')})
            execute_state_program_batch(store=store, executor=executor, request=program)
        else:
            for index, inputs in enumerate(prepared.step_inputs):
                program = dict(base, transition_id=name + '-' + str(index),
                    expected_versions=dict(versions), input_tensors={
                        key: inputs[label] for key, label in spec.ordinary_inputs.items()})
                program['program_digest'] = state_program_digest(**{key: program[key] for key in (
                    'session_id', 'transition_id', 'expected_versions', 'state_inputs',
                    'input_tensors', 'operations', 'state_outputs', 'result_outputs')})
                receipt = execute_state_program(store=store, executor=executor, request=program)
                versions.update(receipt['versions'])
        for key, expected_value in expected.items():
            value, version = store.read_versioned(state_id=key, session_id=name)
            assert torch.equal(value, expected_value), key
            assert version == len(prepared.step_inputs)
        for key, original in prepared.constants.items():
            if key not in values:
                continue
            value, version = store.read_versioned(state_id=key, session_id=name)
            assert torch.equal(value, original) and version == 0, key
    finally:
        store.release_session(name)
        assert store.stats()['entries'] == 0
