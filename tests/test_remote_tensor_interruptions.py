"""User interruption cannot reopen an uncertain remote mutation outcome."""
import asyncio

import pytest
import torch

from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error


@pytest.mark.parametrize('interruption', [KeyboardInterrupt, asyncio.CancelledError])
@pytest.mark.parametrize('boundary', ['transport', 'validation'])
def test_interrupted_committed_mutation_fences_session(worker, monkeypatch, interruption, boundary):
    import djinn.frontend.core.remote_tensor_rpc as rpc
    session = RemoteTensorSession(worker.address)
    value = session.tensor(torch.ones(4))
    try:
        with monkeypatch.context() as patch:
            if boundary == 'transport':
                exchange = rpc._exchange
                def interrupted(*args, **kwargs):
                    exchange(*args, **kwargs)  # actual committed worker mutation
                    raise interruption('after remote commit')
                patch.setattr(rpc, '_exchange', interrupted)
            else:
                validate = rpc.validate_outcome
                def interrupted(*args, **kwargs):
                    validate(*args, **kwargs)
                    raise interruption('during acknowledgement validation')
                patch.setattr(rpc, 'validate_outcome', interrupted)
            with pytest.raises(interruption):
                value.add_(1)
        backing = worker.runtime.sessions[session.session_id].handles[value.handle_id][1]
        assert torch.equal(backing, torch.full((4,), 2.))
        assert session._ambiguous
        with pytest.raises(RemoteTensorV2Error, match='closed or ambiguous'):
            session.stats()
    finally:
        session.close()


@pytest.mark.parametrize('interruption', [KeyboardInterrupt, asyncio.CancelledError])
def test_interruption_before_send_restores_sequence_and_keeps_session_usable(worker, monkeypatch, interruption):
    import djinn.frontend.core.remote_tensor_rpc as rpc
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        sequence = session._sequence
        with monkeypatch.context() as patch:
            def interrupted(*args, **kwargs):
                raise interruption('serialization interrupted before send')
            patch.setattr(rpc.SecureSerializer, 'serialize_request', interrupted)
            with pytest.raises(interruption):
                value.add_(1)
        assert session._sequence == sequence
        assert not session._ambiguous
        assert torch.equal(value.materialize(), torch.ones(4))
        value.add_(1)
        assert torch.equal(value.materialize(), torch.full((4,), 2.))
