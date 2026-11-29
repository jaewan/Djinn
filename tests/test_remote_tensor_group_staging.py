"""Transaction-private backing reuse, with physical clone and quota controls."""
from dataclasses import replace

import pytest
import torch
from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error


def observe_allocations(worker, monkeypatch):
    original = worker.runtime._prepare
    rows = []
    def prepare(record, request):
        prepared = original(record, request)
        if hasattr(record, 'group_original'):
            operation = prepared.operation
            def measured():
                before = {h: t.untyped_storage()._cdata for h, (_, t) in record.handles.items()}
                result = operation()
                replaced = {sid for h, (sid, t) in prepared.staged.items()
                            if before[h] != t.untyped_storage()._cdata}
                rows.append((prepared.allocation_bytes, len(replaced)))
                return result
            prepared = replace(prepared, operation=measured)
        return prepared
    monkeypatch.setattr(worker.runtime, '_prepare', prepare)
    return rows


def test_twelve_writes_copy_original_once_and_preserve_aliases(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        native = torch.arange(12.).reshape(3, 4)
        x = session.tensor(native)
        alias = x.t()
        rows = observe_allocations(worker, monkeypatch)
        with session.group():
            for _ in range(12):
                alias.add_(1)
        assert sum(count for _, count in rows) == 1
        assert [size for size, _ in rows] == [48] + [0] * 11
        assert x.remote_view.version == alias.remote_view.version == 12
        assert torch.equal(x.materialize(), native + 12)


def test_fresh_output_needs_no_protective_copy_and_snapshot_stays_independent(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        rows = observe_allocations(worker, monkeypatch)
        with session.group():
            fresh = x.clone()
            before = fresh.clone()
            fresh.add_(2)
            view = fresh.view(2, 4)
            view.mul_(3)
        assert sum(count for _, count in rows) == 0
        assert sum(size for size, _ in rows) == 64  # the two explicit clones
        assert torch.equal(x.materialize(), torch.ones(8))
        assert torch.equal(before.materialize(), torch.ones(8))
        assert torch.equal(fresh.materialize(), torch.full((8,), 9.))
        assert fresh.remote_view.version == view.remote_view.version == 2


def test_repeated_private_writes_rollback_on_late_failure(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        rows = observe_allocations(worker, monkeypatch)
        original = worker.runtime._prepare
        count = 0
        def fail_late(record, request):
            nonlocal count
            prepared = original(record, request)
            if hasattr(record, 'group_original'):
                count += 1
                if count == 4:
                    def fail():
                        raise RuntimeError('late native failure')
                    prepared = replace(prepared, operation=fail)
            return prepared
        monkeypatch.setattr(worker.runtime, '_prepare', fail_late)
        with pytest.raises(RemoteTensorV2Error, match='late native failure'):
            with session.group():
                for _ in range(4):
                    x.add_(1)
        assert sum(n for _, n in rows) == 1
        assert torch.equal(x.materialize(), torch.ones(8))
        assert x.remote_view.version == 0


def test_budget_counts_committed_and_private_backing_until_commit(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        monkeypatch.setattr(worker.runtime, 'max_bytes', 64)
        with session.group():
            for _ in range(12):
                x.add_(1)
        assert torch.equal(x.materialize(), torch.full((8,), 13.))
        with pytest.raises(RemoteTensorV2Error, match='quota'):
            with session.group():
                x.add_(1)  # original32 + staged32 fit exactly
                extra = x.clone()  # retaining another32 exceeds session bound
        assert torch.equal(x.materialize(), torch.full((8,), 13.))
        assert x.remote_view.version == 12


def test_group_captures_worker_byte_census_once(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        original = worker.runtime.resident_bytes
        count = 0
        def stats():
            nonlocal count
            count += 1
            return original()
        monkeypatch.setattr(worker.runtime, 'resident_bytes', stats)
        with session.group():
            for _ in range(12):
                x.add_(1)
        # Groups sample lightweight backing usage once; diagnostic census is
        # independent and never needed for allocation admission.
        assert count == 1
        assert torch.equal(x.materialize(), torch.full((8,), 13.))


def test_full_handle_capacity_allows_symbolic_inplace_group_outputs(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        monkeypatch.setattr(worker.runtime, 'max_handles', 1)
        with session.group():
            for _ in range(12):
                x.add_(1)
        assert len(worker.runtime.sessions[session.session_id].handles) == 1
        assert torch.equal(x.materialize(), torch.full((8,), 13.))


def test_existing_duplicate_shared_handles_each_consume_capacity(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        first = session.tensor(torch.ones(8), immutable=True)
        second = session.tensor(torch.ones(8), immutable=True)
        record = worker.runtime.sessions[session.session_id]
        assert len(record.handles) == 2
        assert len({id(t) for _, t in record.handles.values()}) == 1
        monkeypatch.setattr(worker.runtime, 'max_handles', 2)
        executed = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match='quota'):
            with session.group():
                first.view(2, 4)
        assert worker.runtime.executions == executed
        assert len(record.handles) == 2
        assert torch.equal(second.materialize(), torch.ones(8))
