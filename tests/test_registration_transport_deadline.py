"""Registration budget must survive the owning-transport wrapper's default cap."""
import asyncio
from types import SimpleNamespace
import pytest
from djinn.core.coordinator import DjinnCoordinator
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType


def coordinator(monkeypatch, delay=0.04):
    import djinn.wire.owned_response as owned
    monkeypatch.setattr(owned, 'MODEL_RPC_TIMEOUT_SECONDS', 0.005)
    c=object.__new__(DjinnCoordinator)
    c._get_server_address=lambda:'fixture:1'
    c.completed=False
    async def impl(*args, **kwargs):  # _send_tcp_request_impl also takes execution_timeout
        try:
            await asyncio.sleep(delay)
            return MessageType.REGISTER_MODEL, SecureSerializer.serialize_response({'status':'success'})
        finally:
            c.completed=True
    c._send_tcp_request_impl=impl
    return c


@pytest.mark.asyncio
async def test_ghost_budget_survives_inner_default(monkeypatch):
    c=coordinator(monkeypatch)
    monkeypatch.setenv('DJINN_MODEL_REGISTRATION_TIMEOUT_S','1')
    await c.register_remote_model('fixture',SimpleNamespace(),model_id='fixture/model',
        ghost_metadata={'model_id':'fixture/model','revision':'a'*40,'config':{}})
    assert c.completed


@pytest.mark.asyncio
async def test_reproduced_inner_cap_reports_elapsed_not_requested_budget(monkeypatch):
    c=coordinator(monkeypatch)
    monkeypatch.setenv('DJINN_MODEL_REGISTRATION_TIMEOUT_S','1')
    bounded=c._send_tcp_request
    async def old_cap(address,kind,data,**kwargs):
        return await bounded(address,kind,data)  # reproduce the lost override
    c._send_tcp_request=old_cap
    with pytest.raises(RuntimeError,match=r'after 0\.0s \(configured budget 1s\)'):
        await c.register_remote_model('fixture',SimpleNamespace(),model_id='fixture/model',
            ghost_metadata={'model_id':'fixture/model','revision':'a'*40})
    assert c.completed


@pytest.mark.asyncio
@pytest.mark.parametrize('kind',[MessageType.REGISTER_MODEL,MessageType.EXECUTE_MODEL])
async def test_default_unchanged_without_explicit_override(monkeypatch,kind):
    c=coordinator(monkeypatch)
    with pytest.raises(TimeoutError): await c._send_tcp_request('fixture:1',kind,b'')
    assert c.completed


@pytest.mark.asyncio
async def test_short_registration_budget_still_cancels(monkeypatch):
    c=coordinator(monkeypatch)
    with pytest.raises(TimeoutError):
        await c._send_tcp_request('fixture:1',MessageType.REGISTER_MODEL,b'',registration_timeout=0.001)
    assert c.completed


@pytest.mark.asyncio
@pytest.mark.parametrize('budget',[0,-1,float('nan'),float('inf'),True,'1'])
async def test_invalid_explicit_budget_refused(monkeypatch,budget):
    c=coordinator(monkeypatch)
    with pytest.raises(ValueError):
        await c._send_tcp_request('fixture:1',MessageType.REGISTER_MODEL,b'',registration_timeout=budget)
    assert not c.completed


@pytest.mark.asyncio
async def test_cannot_extend_model_execution(monkeypatch):
    c=coordinator(monkeypatch)
    with pytest.raises(ValueError):
        await c._send_tcp_request('fixture:1',MessageType.EXECUTE_MODEL,b'',registration_timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize('budget',['nan','inf','0','-1'])
async def test_invalid_ghost_budget_fails_before_send(monkeypatch,budget):
    c=coordinator(monkeypatch)
    monkeypatch.setenv('DJINN_MODEL_REGISTRATION_TIMEOUT_S',budget)
    with pytest.raises(ValueError):
        await c.register_remote_model('fixture',SimpleNamespace(),model_id='fixture/model',
            ghost_metadata={'model_id':'fixture/model','revision':'a'*40})
    assert not c.completed
