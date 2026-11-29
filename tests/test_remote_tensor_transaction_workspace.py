"""Private transaction accounting, publication failure and traversal controls."""
from dataclasses import replace
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from djinn.frontend.core.operator_identity import identity_from_callable
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
from djinn.server.remote_tensor_transaction import (
    TransactionWorkspace, PrivateBindingDelta, prepare_publication, install_publication)
from tests.test_remote_tensor_rpc import worker


class TraversalDict(dict):
    """Count full-table visits, including dict(subclass) construction."""
    def __init__(self, *args):
        super().__init__(*args)
        self.traversals = 0

    def __iter__(self):
        self.traversals += 1
        return super().__iter__()

    def keys(self):
        self.traversals += 1
        return super().keys()

    def items(self):
        self.traversals += 1
        return super().items()

    def values(self):
        self.traversals += 1
        return super().values()

    def copy(self):
        self.traversals += 1
        return super().copy()


def private_record(count=2):
    tensors = [torch.ones(8) for _ in range(count)]
    handles = {f'h{i}': (f'private:{i}', t) for i, t in enumerate(tensors)}
    return SimpleNamespace(handles=TraversalDict(handles),
        versions=TraversalDict({sid: 0 for sid, _ in handles.values()}),
        group_original_handles=frozenset(handles),
        group_original={t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in tensors},
        group_worker_bytes=count * 32, region_temporary_bytes=0)


def runtime():
    result = RemoteTensorRuntime.__new__(RemoteTensorRuntime)
    result.device = torch.device('cpu')
    result.max_bytes = 16 * 1024 ** 2
    result.max_handles = 256
    result.worker_capacity_bytes = None
    result.executions = 0
    result.shared = {}
    return result


def request():
    return dict(op='execute', operator=identity_from_callable(torch.ops.aten.add_.Scalar).to_dict(),
                args={'tuple': [{'tensor': 'h0'}, 1]}, kwargs={'dict': {}})


def assert_census(record):
    workspace = record.transaction_workspace
    handles = record.handles
    backing = {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for _, t in handles.values()}
    original_objects = {id(handles[h][1]) for h in record.group_original_handles}
    private = {id(t) for h, (_, t) in handles.items() if h not in record.group_original_handles} - original_objects
    assert workspace.extra_bytes == sum(n for token, n in backing.items() if token not in record.group_original)
    assert workspace.owned_handles == len(record.group_original_handles) + len(private)
    assert set(workspace.physical) == set(backing)
    assert set(workspace.geometry) == set(handles)
    assert set(workspace.logical) == {sid for sid, _ in handles.values()}
    assert set(workspace.objects) == {id(t) for _, t in handles.values()}


@pytest.mark.parametrize('handles', [2, 64, 240])
@pytest.mark.parametrize('nodes', [1, 12])
def test_private_nodes_do_not_traverse_or_copy_whole_tables(handles, nodes):
    """Structural gate independent of CPU/GPU timing or small live inventories."""
    record = private_record(handles)
    record.transaction_workspace = TransactionWorkspace(record)
    owner = runtime()
    original = record.handles['h0'][1]
    starting = record.handles.traversals, record.versions.traversals
    for node in range(nodes):
        prepared = owner._prepare(record, request())
        result = prepared.operation()
        publication = prepare_publication(owner, record, prepared, result,
                                          output_names=[f'group:{node}'])
        install_publication(owner, record, publication)
    assert (record.handles.traversals, record.versions.traversals) == starting
    assert torch.equal(original, torch.ones(8))
    assert torch.equal(record.handles['h0'][1], torch.full((8,), 1. + nodes))
    assert record.versions['private:0'] == nodes
    assert_census(record)


def test_local_revision_rejects_double_or_stale_publication():
    record = private_record()
    record.transaction_workspace = TransactionWorkspace(record)
    owner = runtime()
    prepared = owner._prepare(record, request())
    result = prepared.operation()
    publication = prepare_publication(owner, record, prepared, result, output_names=['g0'])
    install_publication(owner, record, publication)
    with pytest.raises(ValueError, match='stale'):
        install_publication(owner, record, publication)
    with pytest.raises(ValueError, match='stale'):
        prepare_publication(owner, record, prepared, result, output_names=['g1'])
    assert record.versions['private:0'] == 1


def test_original_handle_multiplicity_and_last_alias_retirement():
    record = private_record(1)
    record.handles['also_owned'] = record.handles['h0']
    record.group_original_handles = frozenset(record.handles)
    workspace = record.transaction_workspace = TransactionWorkspace(record)
    assert workspace.owned_handles == 2
    workspace.apply(PrivateBindingDelta(workspace.revision, {'same': record.handles['h0']}, {}))
    assert workspace.owned_handles == 2
    workspace.retire(['same'])
    assert workspace.owned_handles == 2
    temporary = torch.ones(16)
    view = temporary[:1]
    token, obj = temporary.untyped_storage()._cdata, id(temporary)
    ref = weakref.ref(temporary)
    delta = PrivateBindingDelta(workspace.revision, {'g0': ('temp', temporary), 'g1': ('temp', temporary),
                                    'g2': ('temp', view)}, {'temp': 0})
    workspace.apply(delta)
    assert workspace.owned_handles == 4  # two original handles plus two distinct private objects
    assert workspace.extra_bytes == 64
    del delta, temporary, view
    workspace.retire(['g0'])
    assert workspace.extra_bytes == 64 and workspace.owned_handles == 4
    workspace.retire(['g1'])
    assert obj not in workspace.objects
    assert workspace.extra_bytes == 64 and workspace.owned_handles == 3
    workspace.retire(['g2'])
    gc.collect()
    assert ref() is None
    assert token not in workspace.physical and 'temp' not in record.versions
    assert workspace.extra_bytes == 0 and workspace.owned_handles == 2
    assert_census(record)


@pytest.mark.parametrize('failure_site', ['remove', 'add', 'versions', 'retire'])
def test_partial_private_apply_poison_prevents_continuation(failure_site, monkeypatch):
    record = private_record()
    workspace = record.transaction_workspace = TransactionWorkspace(record)
    original = record.handles['h0'][1]
    replacement = original.clone()
    if failure_site in ('remove', 'add'):
        name = '_' + failure_site
        operation = getattr(workspace, name)
        def fail(*args):
            operation(*args)
            raise MemoryError('delta failure')
        monkeypatch.setattr(workspace, name, fail)
    elif failure_site == 'versions':
        class FailVersions(dict):
            def update(self, value):
                super().update(value)
                raise MemoryError('delta failure')
        workspace.versions = record.versions = FailVersions(record.versions)
    else:
        workspace.apply(PrivateBindingDelta(0, {'g0': ('temp', torch.ones(1))}, {'temp': 0}))
        operation = workspace._remove
        def fail(handle):
            sid = operation(handle)
            if handle == 'g0':
                raise MemoryError('delta failure')
            return sid
        monkeypatch.setattr(workspace, '_remove', fail)
    delta = PrivateBindingDelta(workspace.revision, {'h0': ('private:0', replacement)}, {'private:0': 1})
    with pytest.raises(MemoryError, match='delta failure'):
        workspace.apply(delta, retire=['g0'] if failure_site == 'retire' else ())
    assert workspace.failed
    with pytest.raises(ValueError, match='failed'):
        runtime()._prepare(record, request())
    assert torch.equal(original, torch.ones(8))


def test_group_partial_delta_failure_rolls_back_live_state(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        original = TransactionWorkspace.apply
        seen = []
        def fail(self, delta, **kwargs):
            if not seen:
                seen.append(True)
                add = self._add
                def broken(*args):
                    add(*args)
                    raise MemoryError('injected private delta failure')
                self._add = broken
            return original(self, delta, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(TransactionWorkspace, 'apply', fail)
            with pytest.raises(RemoteTensorV2Error, match='injected private delta'):
                with session.group():
                    x.add_(1)
                    x.add_(2)
        assert torch.equal(x.materialize(), torch.ones(8))
        assert x.remote_view.version == 0
        assert worker.runtime.region_plan_cache.stats()['entries'] == 0
        with session.group():
            x.add_(3)
        assert torch.equal(x.materialize(), torch.full((8,), 4.))


@pytest.mark.parametrize('handles', [2, 64, 240])
@pytest.mark.parametrize('nodes', [1, 12])
def test_functional_group_retirement_uses_last_use_buckets(handles, nodes, monkeypatch):
    from OSDI_Evaluation.managed_effect_comparison.workspace_probe import case
    from djinn.server.remote_tensor_groups import prepare_group
    owner, record, request = case(handles, nodes, functional=True)
    original = TransactionWorkspace.__init__
    def instrument(self, shadow):
        shadow.handles = TraversalDict(shadow.handles)
        shadow.versions = TraversalDict(shadow.versions)
        original(self, shadow)
        self.starting = shadow.handles.traversals, shadow.versions.traversals
    monkeypatch.setattr(TransactionWorkspace, '__init__', instrument)
    candidate = prepare_group(owner, record, request).operation()
    workspace = candidate.transaction_workspace
    assert (candidate.handles.traversals, candidate.versions.traversals) == workspace.starting
    assert len(candidate.handles) == handles + 1
    assert workspace.extra_bytes == 32
    assert torch.equal(candidate.handles[f'group:{nodes - 1}'][1], torch.full((8,), 1. + nodes))
    assert_census(candidate)


def _differential_record(indexed):
    base = torch.arange(16.).reshape(4, 4)
    shared = torch.ones(4)
    table = {'base': ('private:base', base), 'alias': ('private:base', base.t()),
             'shared0': ('shared:test', shared), 'shared1': ('shared:test', shared)}
    record = SimpleNamespace(handles=table, versions={'private:base': 0, 'shared:test': 0},
        group_original_handles=frozenset(table),
        group_original={t.untyped_storage()._cdata: t.untyped_storage().nbytes() for _, t in table.values()},
        group_worker_bytes=80, region_temporary_bytes=0)
    if indexed:
        record.transaction_workspace = TransactionWorkspace(record)
    return record, base.clone()


def _binding_snapshot(record):
    """Compare values and topology without comparing process-local/random IDs."""
    result = {}
    storages, objects = {}, {}
    for handle, (sid, value) in record.handles.items():
        storage = storages.setdefault(value.untyped_storage()._cdata, len(storages))
        obj = objects.setdefault(id(value), len(objects))
        result[handle] = (storage, obj, record.versions[sid], tuple(value.shape),
                          tuple(value.stride()), value.storage_offset(), value.clone())
    return result


def _assert_same_bindings(left, right):
    a, b = _binding_snapshot(left), _binding_snapshot(right)
    assert a.keys() == b.keys()
    for handle in a:
        assert a[handle][:-1] == b[handle][:-1]
        assert torch.equal(a[handle][-1], b[handle][-1])


def _node(function, *args):
    from djinn.core.remote_tensor_contract import encode_tree
    # References are represented by tiny marker objects so ordinary scalar/string
    # arguments keep their actual wire type.
    def encode(value):
        if type(value) is str and value.startswith('@'):
            return {'tensor': value[1:]}
        if type(value) is tuple:
            return {'tuple': [encode(item) for item in value]}
        return encode_tree(value, lambda _: None)
    return dict(op='execute', operator=identity_from_callable(function).to_dict(),
                args=encode(args), kwargs={'dict': {}})


@pytest.mark.parametrize('max_bytes', [80, 144, 208, 272, 288, 512])
@pytest.mark.parametrize('max_handles', [4, 5, 6, 8, 16])
def test_workspace_matches_full_census_admission_values_and_identity(max_bytes, max_handles):
    """Near-boundary byte/handle refusal must occur at exactly the same node."""
    indexed, _ = _differential_record(True)
    reference, _ = _differential_record(False)
    originals = [record.handles['base'][1] for record in (indexed, reference)]
    engines = [runtime(), runtime()]
    for engine in engines:
        engine.max_bytes, engine.max_handles = max_bytes, max_handles
    trace = [
        _node(torch.ops.aten.add_.Scalar, '@alias', 1),
        _node(torch.ops.aten.clone.default, '@base'),
        _node(torch.ops.aten.view.default, '@g1', (2, 8)),
        _node(torch.ops.aten.mul_.Scalar, '@g2', 2),
        _node(torch.ops.aten.add.Tensor, '@base', '@g1'),
        _node(torch.ops.aten.slice.Tensor, '@g4', 0, 0, 1),
        _node(torch.ops.aten.clone.default, '@g5'),
        _node(torch.ops.aten.add_.Scalar, '@g2', 3),
    ]
    for index, node in enumerate(trace):
        outcomes = []
        for engine, record in zip(engines, (indexed, reference)):
            try:
                prepared = engine._prepare(record, node)
                value = prepared.operation()
                publication = prepare_publication(engine, record, prepared, value,
                                                  output_names=[f'g{index}'])
                install_publication(engine, record, publication)
                outcomes.append(('ok', prepared.allocation_bytes))
            except MemoryError as error:
                outcomes.append(('refused', str(error)))
        assert outcomes[0] == outcomes[1]
        _assert_same_bindings(indexed, reference)
        assert_census(indexed)
        for original in originals:
            assert torch.equal(original, torch.arange(16.).reshape(4, 4))
        if outcomes[0][0] == 'refused':
            break


def test_functional_private_writes_and_retirement_match_full_census():
    """A removed exact object may leave its backing alive through a view."""
    indexed, _ = _differential_record(True)
    reference, _ = _differential_record(False)
    engines = [runtime(), runtime()]
    steps = [
        (_node(torch.ops.aten.clone.default, '@base'), ()),
        (_node(torch.ops.aten.view.default, '@g0', (2, 8)), ('g0',)),
        (_node(torch.ops.aten.add_.Scalar, '@g1', 3), ('g1',)),
        (_node(torch.ops.aten.slice.Tensor, '@g2', 0, 0, 1), ('g2',)),
        (_node(torch.ops.aten.clone.default, '@g3'), ('g3',)),
        (_node(torch.ops.aten.mul_.Scalar, '@g4', 2), ()),
    ]
    for index, (node, retired) in enumerate(steps):
        for engine, record in zip(engines, (indexed, reference)):
            prepared = engine._prepare(record, node)
            value = prepared.operation()
            publication = prepare_publication(engine, record, prepared, value,
                                              output_names=[f'g{index}'])
            install_publication(engine, record, publication)
            del prepared, value, publication
        indexed.transaction_workspace.retire(retired)
        reference.handles = {h: entry for h, entry in reference.handles.items() if h not in retired}
        live = {sid for sid, _ in reference.handles.values()}
        reference.versions = {sid: version for sid, version in reference.versions.items() if sid in live}
        _assert_same_bindings(indexed, reference)
        assert_census(indexed)
    assert indexed.transaction_workspace.extra_bytes == 32
    assert torch.equal(indexed.handles['g5'][1], (torch.arange(8.).reshape(1, 8) + 3) * 2)


def test_partial_delta_and_unknown_completion_quarantine_private_workspace(worker, monkeypatch):
    """Even a poisoned partial shadow must retain its launched-work backing."""
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as runtime_module

    session = RemoteTensorSession(worker.address)
    references, fenced = [], []
    retained = []
    try:
        x = session.tensor(torch.ones(8))
        live = worker.runtime.sessions[session.session_id]
        original_table, original_versions = live.handles, live.versions
        add = TransactionWorkspace._add
        initialize = TransactionWorkspace.__init__
        launch = runtime_module.run_completion_safe

        def initialized(self, record):
            initialize(self, record)
            self.test_initialized = True

        def fail_binding(self, handle, entry):
            add(self, handle, entry)
            if getattr(self, 'test_initialized', False):
                references.extend((weakref.ref(self), weakref.ref(entry[1])))
                raise MemoryError('partial delta before unknown completion')

        async def fail_fence(operation, synchronize, **kwargs):
            def fence():
                synchronize()
                fenced.append(True)  # CPU work has really completed in this test.
                raise RuntimeError('injected post-completion fence error')
            return await launch(operation, fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(TransactionWorkspace, '__init__', initialized)
            patch.setattr(TransactionWorkspace, '_add', fail_binding)
            patch.setattr(runtime_module, 'run_completion_safe', fail_fence)
            with pytest.raises(RemoteTensorV2Error, match='GPU_COMPLETION_UNKNOWN'):
                with session.group():
                    x.add_(1)
            gc.collect()
            assert fenced and len(references) == 2
            assert all(reference() is not None for reference in references)
            assert references[0]().failed
            assert torch.equal(references[1](), torch.full((8,), 2.))
            assert live.handles is original_table and live.versions is original_versions
            assert torch.equal(live.handles[x.handle_id][1], torch.ones(8))
            assert live.versions[x.storage_id] == 0
            assert live.lease.resource_borrows == 1
            assert worker.runtime.region_plan_cache.stats()['entries'] == 0
    finally:
        # Test-only release is permitted because the actual CPU fence completed
        # before the injected report failure. Production cannot make this inference.
        with completion._fault_lock:
            if completion._completion_fault is not None:
                assert fenced
            completion._completion_fault = None
            retained = list(completion._quarantine)
            completion._quarantine.clear()
        for owner in retained:
            if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                if owner[2] is not None:
                    owner[2][1].release()
                owner[1].release()
        session.close()
        retained.clear()
