"""H1: a selected execution budget must reach BOTH waits, and change nothing else.

`a31a758` gave registration an explicit budget that survives the owning
transport wrapper. Execution was deliberately left alone, so an ordinary
EXECUTE_MODEL still met `MODEL_RPC_TIMEOUT_SECONDS` (300 s) in
`_send_tcp_request` and then the identical default again inside
`request_owned_model`. The preserved native G50 observation is 758.223 s, which
neither wait can accommodate, so the request is cut off by transport rather than
by anything about the model.

The budget here is an explicitly selected engineering limit, not a service-level
objective. It enables no retry, it does not lengthen any default, and it is
refused outright when malformed -- choosing the limit is the point of setting it.
"""
import asyncio
from types import SimpleNamespace

import pytest

from djinn.core.coordinator import (
    DjinnCoordinator,
    EXECUTION_TIMEOUT_ENV,
    _configured_execution_budget,
)
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType


def coordinator(monkeypatch, delay=0.04):
    """A coordinator whose transport takes `delay`, with a 5 ms inner default."""
    import djinn.wire.owned_response as owned
    monkeypatch.setattr(owned, 'MODEL_RPC_TIMEOUT_SECONDS', 0.005)
    c = object.__new__(DjinnCoordinator)
    c._get_server_address = lambda: 'fixture:1'
    c.completed = False

    async def impl(*args, **kwargs):
        try:
            await asyncio.sleep(delay)
            return MessageType.EXECUTE_MODEL, SecureSerializer.serialize_response(
                {'status': 'success'})
        finally:
            c.completed = True
    c._send_tcp_request_impl = impl
    return c


@pytest.mark.asyncio
async def test_execution_budget_survives_the_wrapper_default(monkeypatch):
    c = coordinator(monkeypatch)
    kind, data = await c._send_tcp_request(
        'fixture:1', MessageType.EXECUTE_MODEL, b'', execution_timeout=1)
    assert kind == MessageType.EXECUTE_MODEL
    assert c.completed


@pytest.mark.asyncio
async def test_default_is_unchanged_without_an_explicit_budget(monkeypatch):
    """No request gains a longer deadline merely by upgrading."""
    c = coordinator(monkeypatch)
    with pytest.raises(TimeoutError):
        await c._send_tcp_request('fixture:1', MessageType.EXECUTE_MODEL, b'')
    assert c.completed


@pytest.mark.asyncio
async def test_short_budget_still_cancels(monkeypatch):
    c = coordinator(monkeypatch)
    with pytest.raises(TimeoutError):
        await c._send_tcp_request(
            'fixture:1', MessageType.EXECUTE_MODEL, b'', execution_timeout=0.001)
    assert c.completed


@pytest.mark.asyncio
async def test_expiry_names_the_deadline_that_fired(monkeypatch):
    """A transport budget expiring is a different finding from a worker wait."""
    c = coordinator(monkeypatch)
    with pytest.raises(TimeoutError, match=r'DJINN_DEADLINE stage=model_execution'):
        await c._send_tcp_request(
            'fixture:1', MessageType.EXECUTE_MODEL, b'', execution_timeout=0.001)


@pytest.mark.asyncio
async def test_default_expiry_is_labelled_as_the_default(monkeypatch):
    c = coordinator(monkeypatch)
    with pytest.raises(TimeoutError, match=r'DJINN_DEADLINE stage=model_rpc_default'):
        await c._send_tcp_request('fixture:1', MessageType.EXECUTE_MODEL, b'')


@pytest.mark.asyncio
@pytest.mark.parametrize('budget', [0, -1, float('nan'), float('inf'), True, '1'])
async def test_invalid_explicit_budget_refused_before_send(monkeypatch, budget):
    c = coordinator(monkeypatch)
    with pytest.raises(ValueError):
        await c._send_tcp_request(
            'fixture:1', MessageType.EXECUTE_MODEL, b'', execution_timeout=budget)
    assert not c.completed


@pytest.mark.asyncio
async def test_execution_budget_cannot_extend_another_operation(monkeypatch):
    """An unrelated control operation must not quietly lose its cap."""
    c = coordinator(monkeypatch)
    with pytest.raises(ValueError):
        await c._send_tcp_request(
            'fixture:1', MessageType.REGISTER_MODEL, b'', execution_timeout=1)
    assert not c.completed


@pytest.mark.asyncio
async def test_registration_and_execution_budgets_are_mutually_exclusive(monkeypatch):
    """Keep the deadlines distinct; one request has one of them."""
    c = coordinator(monkeypatch)
    with pytest.raises(ValueError):
        await c._send_tcp_request(
            'fixture:1', MessageType.EXECUTE_MODEL, b'',
            registration_timeout=1, execution_timeout=1)
    assert not c.completed


@pytest.mark.asyncio
async def test_budget_reaches_the_owning_receiver(monkeypatch):
    """The repair that matters: the INNER wait must get the same budget.

    The outer wrapper honouring a budget while `request_owned_model` keeps its
    own 300 s default is precisely the shape of the original defect.
    """
    import djinn.wire.owned_response as owned
    seen = {}

    async def fake(server_address, data, **kwargs):
        seen.update(kwargs)
        return MessageType.EXECUTE_MODEL, b''
    monkeypatch.setattr(owned, 'request_owned_model', fake)

    c = object.__new__(DjinnCoordinator)
    monkeypatch.delenv('DJINN_TRAFFIC_RECEIPTS_PATH', raising=False)
    await c._send_tcp_request_impl('fixture:1', 0x06, b'', execution_timeout=900.0)
    assert seen['timeout'] == 900.0

    seen.clear()
    await c._send_tcp_request_impl('fixture:1', 0x06, b'')
    assert seen['timeout'] is None, 'absent budget must leave the default in place'


@pytest.mark.parametrize('raw', ['nan', 'inf', '0', '-1', 'abc', '1e400'])
def test_malformed_configured_budget_is_refused(monkeypatch, raw):
    monkeypatch.setenv(EXECUTION_TIMEOUT_ENV, raw)
    with pytest.raises(ValueError):
        _configured_execution_budget()


@pytest.mark.parametrize('raw', [None, '', '   '])
def test_absent_configured_budget_leaves_the_default(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv(EXECUTION_TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(EXECUTION_TIMEOUT_ENV, raw)
    assert _configured_execution_budget() is None


def test_selected_budget_is_read_as_given(monkeypatch):
    monkeypatch.setenv(EXECUTION_TIMEOUT_ENV, '900')
    assert _configured_execution_budget() == 900.0
