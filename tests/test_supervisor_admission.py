"""Public supervisor reservations cover ingress through terminal delivery."""
import asyncio
import struct

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.server.request_admission import RequestBudget
from tests.test_response_framing import Writer
from tests.test_supervisor_bounded_delivery import frame, rig


def decoded(writer):
    return SecureSerializer.deserialize_response(writer.transport.delivered[9:])


def assert_drained(h):
    assert h.supervisor.request_budget.used == 0
    assert h.supervisor.response_budget.used == 0
    assert h.fences == []
    assert h.supervisor.control_budget.used == 0


@pytest.mark.asyncio
async def test_ingress_refusal_precedes_body_read_and_worker_dispatch(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    h.supervisor.request_budget = RequestBudget(capacity=1)
    class HeaderOnly:
        async def readexactly(self, n):
            assert n == 9, 'refused request must not consume body'
            return bytes([0x20]) + struct.pack('>Q', 100000)
    async def forbidden():
        pytest.fail('refused request must not start worker')
    monkeypatch.setattr(h.supervisor, 'ensure_generation', forbidden)
    writer = Writer()
    await h.supervisor._handle_connection(HeaderOnly(), writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_ADMISSION_REFUSED'
    assert decoded(writer)['commit_state'] == 'uncommitted'
    assert_drained(h)


@pytest.mark.asyncio
async def test_response_refusal_reads_bounded_metadata_but_precedes_dispatch(monkeypatch):
    body = SecureSerializer.serialize_request({'op': 'group'})
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    h.supervisor.response_budget = RequestBudget(capacity=1)
    reader = asyncio.StreamReader()
    reader.feed_data(frame(body, kind=0x20))
    reader.feed_eof()
    async def forbidden():
        pytest.fail('response refusal must not start worker')
    monkeypatch.setattr(h.supervisor, 'ensure_generation', forbidden)
    writer = Writer()
    await h.supervisor._handle_connection(reader, writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_ADMISSION_REFUSED'
    assert_drained(h)


def test_remote_response_bound_inspects_metadata_without_decoding_binary():
    from djinn.core.remote_tensor_contract import (
        MAX_BYTES, METADATA_RESPONSE_MAX_BYTES, peek_remote_tensor_operation,
        response_max_bytes,
    )
    group = SecureSerializer.serialize_request({'op': 'group', 'data': b'x' * 4096})
    materialize = SecureSerializer.serialize_request({'op': 'materialize'})
    assert peek_remote_tensor_operation(group) == 'group'
    assert peek_remote_tensor_operation(materialize) == 'materialize'
    assert response_max_bytes(256 * 1024**2, 'group') == METADATA_RESPONSE_MAX_BYTES
    assert response_max_bytes(256 * 1024**2, 'materialize') == 260 * 1024**2
    assert response_max_bytes(256 * 1024**2, 'phase', 4) == METADATA_RESPONSE_MAX_BYTES + 4
    with pytest.raises(ValueError, match='output bound'):
        response_max_bytes(256 * 1024**2, 'phase', 256 * 1024**2 + 1)
    assert response_max_bytes(256 * 1024**2, None) == 260 * 1024**2
    # Sixty-four independent metadata replies fit the default supervisor
    # response budget even under RequestBudget's four-copy/scratch model.
    assert 64 * (4 * response_max_bytes(256 * 1024**2, 'close') + 2 * 1024**2) < 8 * 1024**3


@pytest.mark.asyncio
async def test_response_bound_checked_before_body_and_does_not_fence(monkeypatch):
    h = rig(monkeypatch, bytes([0x20]) + struct.pack('>Q', 49), request_kind=0x20, eof=False)
    h.supervisor.response_max_bytes = 48
    writer = Writer()
    await asyncio.wait_for(h.supervisor._handle_connection(h.reader, writer), .5)
    result = decoded(writer)
    assert result['code'] == 'SUPERVISOR_RESPONSE_BOUND'
    assert result['commit_state'] == 'unknown'
    assert result['retryable'] is False
    assert h.supervisor._generation is h.generation
    assert_drained(h)


@pytest.mark.asyncio
async def test_aggregate_reservation_refuses_second_slow_sender(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    charge = 4 * 100000 + 2 * 1024**2
    h.supervisor.request_budget = RequestBudget(capacity=charge, max_body=100000)
    reader = asyncio.StreamReader()
    reader.feed_data(bytes([0x20]) + struct.pack('>Q', 100000))
    first = asyncio.create_task(h.supervisor._handle_connection(reader, Writer()))
    for _ in range(20):
        if h.supervisor.request_budget.used:
            break
        await asyncio.sleep(0)
    assert h.supervisor.request_budget.used == charge
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_ADMISSION_REFUSED'
    assert h.supervisor.request_budget.used == charge
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert_drained(h)


@pytest.mark.asyncio
async def test_ingress_has_one_deadline_across_header_and_body(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    h.supervisor.request_timeout = .08
    class SlowReader:
        async def readexactly(self, n):
            await asyncio.sleep(.06)
            if n == 9:
                return bytes([0x20]) + struct.pack('>Q', 1)
            pytest.fail('body finished after ingress absolute deadline')
    await h.supervisor._handle_connection(SlowReader(), Writer())
    assert_drained(h)


@pytest.mark.asyncio
async def test_delivery_retains_reservations_and_cancel_releases(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    entered = asyncio.Event()
    async def blocked_delivery(*args, **kwargs):
        entered.set()
        await asyncio.Future()
    monkeypatch.setattr(h.supervisor, '_write_completed_reply', blocked_delivery)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, Writer()))
    await entered.wait()
    assert h.supervisor.request_budget.used > 0
    assert h.supervisor.response_budget.used > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_drained(h)


@pytest.mark.asyncio
async def test_truncated_ingress_releases_without_fencing(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    reader = asyncio.StreamReader()
    reader.feed_data(bytes([0x20]) + struct.pack('>Q', 100) + b'partial')
    reader.feed_eof()
    await h.supervisor._handle_connection(reader, Writer())
    assert_drained(h)


@pytest.mark.asyncio
async def test_legacy_eof_reply_is_bounded(monkeypatch):
    from djinn.wire.transport.protocol import MessageType
    h = rig(monkeypatch, b'x' * 17, request_kind=MessageType.EXECUTE_SUBGRAPH)
    h.supervisor.response_max_bytes = 16
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_RESPONSE_BOUND'
    assert_drained(h)


@pytest.mark.asyncio
async def test_slow_receiver_holds_response_capacity_against_second_request(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    h.supervisor.response_max_bytes = 48
    charge = 4 * 48 + 2 * 1024**2
    h.supervisor.response_budget = RequestBudget(capacity=charge, max_body=48)
    entered = asyncio.Event()
    first_writer = Writer()
    original = h.supervisor._write_completed_reply
    async def delivery(writer, response, **kwargs):
        if writer is first_writer:
            entered.set()
            await asyncio.Future()
        await original(writer, response, **kwargs)
    monkeypatch.setattr(h.supervisor, '_write_completed_reply', delivery)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, first_writer))
    await entered.wait()
    assert h.supervisor.response_budget.used == 4 * 2 + 2 * 1024**2
    second = asyncio.StreamReader()
    second.feed_data(frame(b'request', kind=0x20))
    second.feed_eof()
    writer = Writer()
    await h.supervisor._handle_connection(second, writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_ADMISSION_REFUSED'
    assert h.supervisor.response_budget.used == 4 * 2 + 2 * 1024**2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_drained(h)


def renewal_body(**changes):
    from djinn.core.remote_tensor_contract import SCHEMA, RENEWAL_SCHEMA
    request = dict(op='renew', schema=SCHEMA, renewal_schema=RENEWAL_SCHEMA,
                   session_id='owner', epoch=1, token='credential', worker_epoch='worker')
    request.update(changes)
    return SecureSerializer.serialize_request(request)


@pytest.mark.asyncio
async def test_renewal_uses_independent_lane_under_data_saturation(monkeypatch):
    response = frame(SecureSerializer.serialize_response({'renewed': True}), kind=0x21)
    h = rig(monkeypatch, response, request_kind=0x20)
    h.supervisor.request_budget = RequestBudget(capacity=1)
    h.supervisor.response_budget = RequestBudget(capacity=1)
    reader = asyncio.StreamReader()
    reader.feed_data(frame(renewal_body(), kind=0x21))
    reader.feed_eof()
    writer = Writer()
    await h.supervisor._handle_connection(reader, writer)
    assert writer.transport.delivered == response
    assert h.supervisor.control_budget.peak > 0
    assert_drained(h)


@pytest.mark.parametrize('body', [
    renewal_body(op='execute'), renewal_body(extra='field'), renewal_body(epoch=True),
    renewal_body(token={'_is_tensor': True}), renewal_body() + b'binary',
])
@pytest.mark.asyncio
async def test_nonrenewal_cannot_dispatch_using_control_reservation(monkeypatch, body):
    h = rig(monkeypatch, frame(b'ok'), request_kind=0x20)
    h.supervisor.request_budget = RequestBudget(capacity=1)
    reader = asyncio.StreamReader()
    reader.feed_data(frame(body, kind=0x21))
    reader.feed_eof()
    async def forbidden():
        pytest.fail('nonrenewal must pass data admission before dispatch')
    monkeypatch.setattr(h.supervisor, 'ensure_generation', forbidden)
    writer = Writer()
    await h.supervisor._handle_connection(reader, writer)
    assert decoded(writer)['code'] == 'SUPERVISOR_ADMISSION_REFUSED'
    assert_drained(h)


@pytest.mark.asyncio
async def test_generic_response_reservation_shrinks_at_header(monkeypatch):
    h = rig(monkeypatch, frame(b'ok'))
    entered = asyncio.Event()
    async def delivery(*args, **kwargs):
        entered.set()
        await asyncio.Future()
    monkeypatch.setattr(h.supervisor, '_write_completed_reply', delivery)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, Writer()))
    await entered.wait()
    assert h.supervisor.response_budget.peak == 4 * h.supervisor.response_max_bytes + 2 * 1024**2
    assert h.supervisor.response_budget.used == 4 * 2 + 2 * 1024**2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_drained(h)


@pytest.mark.asyncio
async def test_unfinished_small_data_bodies_do_not_reserve_renewal_capacity(monkeypatch):
    response = frame(SecureSerializer.serialize_response({'renewed': True}), kind=0x21)
    h = rig(monkeypatch, response, request_kind=0x20)
    pending = []
    try:
        for _ in range(31):
            reader = asyncio.StreamReader()
            reader.feed_data(bytes([0x20]) + struct.pack('>Q', 1))
            pending.append(asyncio.create_task(h.supervisor._handle_connection(reader, Writer())))
        for _ in range(20):
            await asyncio.sleep(0)
        assert h.supervisor.request_budget.used > 0
        assert h.supervisor.control_budget.used == 0
        reader = asyncio.StreamReader()
        reader.feed_data(frame(renewal_body(), kind=0x21))
        reader.feed_eof()
        writer = Writer()
        await h.supervisor._handle_connection(reader, writer)
        assert writer.transport.delivered == response
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    assert_drained(h)
