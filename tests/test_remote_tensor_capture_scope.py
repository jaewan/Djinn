"""Capture inspects argument geometry without rescanning unrelated symbols."""
import pytest
import torch

from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error


class NoWholeTableScan(dict):
    def items(self):
        raise AssertionError('capture traversed unrelated symbolic values')


def test_capture_chain_preserves_aliases_without_whole_history_scan(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.))
        out = session.tensor(torch.zeros(8))
        with session.group() as group:
            view = x.view(2, 4)
            group.values = NoWholeTableScan(group.values)
            for _ in range(12):
                assert view.add_(1) is view
            assert torch.add(x, x, out=out) is out
            final = out.clone()
        assert torch.equal(x.materialize(), torch.arange(8.) + 12)
        assert torch.equal(final.materialize(), (torch.arange(8.) + 12) * 2)
        assert view.remote_view.version == 12


def test_keyword_out_resize_aborts_capture_and_preserves_session(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        out = session.tensor(torch.zeros(2))
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match='metadata mutation/resize'):
            with session.group():
                x.add_(2)
                torch.add(x, x, out=out)
        assert worker.runtime.executions == before
        assert torch.equal(x.materialize(), torch.ones(8))
        assert torch.equal(out.materialize(), torch.zeros(2))
        assert x.remote_view.version == 0


@pytest.mark.parametrize('action', ['dispose', 'close'])
def test_disposal_during_capture_cannot_restore_bindings_or_commit(worker, action):
    session = RemoteTensorSession(worker.address)
    x = session.tensor(torch.ones(8))
    before = worker.runtime.executions
    try:
        with pytest.raises(RemoteTensorV2Error):
            with session.group():
                x.add_(2)
                getattr(session, action)()
        assert session._views == {} and session._versions == {}
        assert worker.runtime.executions == before
        with pytest.raises(RemoteTensorV2Error):
            with session.group():
                pass
    finally:
        session.close()
