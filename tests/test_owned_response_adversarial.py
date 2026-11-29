"""Independent CPU adversarial checks for the owned model-response boundary."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import struct
from unittest.mock import patch

import pytest
import torch

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire.owned_response import receive_model_body, request_owned_model
from djinn.wire.result_segments import ResultSegments
from djinn.wire.traffic_accounting import frame_payload_sha256


def test_oversized_noncontiguous_response_refuses_before_materialization():
    # Logical size exceeds 1 GiB, but the expanded source owns just four bytes.
    # A mistaken contiguous() call would try to allocate more than 1 GiB.
    source = torch.ones(1).expand(2**29)
    with patch('djinn.core.dtype_registry.tensor_byte_view',
               side_effect=AssertionError('layout materialization preceded admission')):
        with pytest.raises(ValueError, match='limit|bound|large'):
            Codec.serialize_execute_response_segments(source)


def test_aggregate_size_is_admitted_before_any_individual_layout_copy():
    source = torch.ones(1).expand(2**27)
    with patch('djinn.core.dtype_registry.tensor_byte_view',
               side_effect=AssertionError('layout copy preceded aggregate admission')):
        with pytest.raises(ValueError, match='limit|bound|large'):
            Codec.serialize_execute_response_segments((source, source, source))


def test_all_dtypes_are_admitted_before_any_individual_layout_copy():
    source = torch.ones(2, 3).t()
    unsupported = torch.ones(1, dtype=torch.complex64)
    with patch('djinn.core.dtype_registry.tensor_byte_view',
               side_effect=AssertionError('layout copy preceded dtype admission')):
        with pytest.raises(ValueError):
            Codec.serialize_execute_response_segments((source, unsupported))


def test_sender_and_receiver_share_dimension_limit_even_for_empty_results():
    source = torch.empty(0, 2**31)
    with patch('djinn.core.dtype_registry.tensor_byte_view',
               side_effect=AssertionError('inadmissible shape reached conversion')):
        with pytest.raises(ValueError):
            Codec.serialize_execute_response_segments(source)


def test_multidimensional_segment_is_refused_before_length_can_lie():
    source = memoryview(bytearray(6)).cast('B', (2, 3)).toreadonly()
    assert len(source) == 2 and source.nbytes == 6
    with pytest.raises((TypeError, ValueError)):
        ResultSegments((source,), (source,))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('shape', [(0, 3), (2, 0, 3)])
def test_empty_legacy_decoded_layout_reencodes_bit_exactly(dtype, shape):
    expected = Codec.serialize_execute_response(torch.empty(shape, dtype=dtype))
    decoded, _, _, _ = Codec.deserialize_execute_response(expected)
    segments = Codec.serialize_execute_response_segments(decoded)
    assert b''.join(segments.parts) == expected
    assert segments.frame_sha256() == frame_payload_sha256(expected)


def test_lazy_negative_view_exposes_values_not_unnegated_storage():
    source = torch.tensor([1., 2., 3.])
    negative = torch._neg_view(source)
    assert negative.is_neg()
    segments = Codec.serialize_execute_response_segments(negative)
    actual, _, _, _ = Codec.deserialize_execute_response(b''.join(segments.parts))
    assert torch.equal(actual, -source)
    assert torch.equal(source, torch.tensor([1., 2., 3.]))


@pytest.mark.parametrize('result', [42, {'x': None}, {'x': [torch.ones(1)]},
                                  (torch.ones(1), None), {7: torch.ones(1)},
                                  tuple(torch.empty(0) for _ in range(257))])
def test_unsupported_structures_refuse_before_tensor_conversion(result):
    with patch('djinn.core.dtype_registry.tensor_byte_view',
               side_effect=AssertionError('converted unsupported result')):
        with pytest.raises(ValueError):
            Codec.serialize_execute_response_segments(result)


@pytest.mark.parametrize('cut', [0, 1, 5, 6, 7, 35, -9, -3, -1])
@pytest.mark.asyncio
async def test_every_partial_frame_boundary_refuses_without_publication(cut):
    body = Codec.serialize_execute_response(torch.arange(6, dtype=torch.float64))
    source, destination = socket.socketpair()
    source.setblocking(False)
    destination.setblocking(False)
    try:
        await asyncio.get_running_loop().sock_sendall(source, body[:cut])
        source.close()
        with pytest.raises(EOFError):
            await asyncio.wait_for(
                receive_model_body(asyncio.get_running_loop(), destination, len(body)), .5
            )
    finally:
        source.close()
        destination.close()


@pytest.mark.parametrize('kind,metadata,tail', [
    (3, json.dumps({'status':'success','metrics':{},'result_structure':
                   {'length':257,'types':['Tensor']*257}}).encode(), struct.pack('>I',257)),
    (4, b'{"status":"success","status":"error","metrics":{},"result_structure":{"type":"NoneType"}}', b''),
    (4, b'{"status":"success","metrics":{"x":NaN},"result_structure":{"type":"NoneType"}}', b''),
    (4, b'{"status":"success","metrics":{},"result_structure":{"type":"int"}}', b''),
    (2, json.dumps({'status':'success','metrics':{},'result_structure':
                   {'keys':['a'],'types':['Tensor']}}).encode(), struct.pack('>II',1,1)+b'b'),
])
@pytest.mark.asyncio
async def test_metadata_and_count_admission_precede_tensor_allocation(kind,metadata,tail):
    body = struct.pack('>BIB',2,len(metadata),kind)+metadata+tail
    source, destination = socket.socketpair()
    source.setblocking(False)
    destination.setblocking(False)
    try:
        await asyncio.get_running_loop().sock_sendall(source,body)
        source.close()
        with patch('djinn.wire.owned_response.allocate_tensor_buffer',
                   side_effect=AssertionError('allocation preceded metadata admission')):
            with pytest.raises(ValueError):
                await asyncio.wait_for(
                    receive_model_body(asyncio.get_running_loop(),destination,len(body)), .5
                )
    finally:
        source.close()
        destination.close()


@contextlib.asynccontextmanager
async def result_peer(body, *, partial=False):
    finished = asyncio.Event()
    handlers = set()
    errors = []

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            header = await reader.readexactly(9)
            assert header[0] == 6
            await reader.readexactly(int.from_bytes(header[1:], 'big'))
            writer.write(struct.pack('>BQ', 6, len(body)))
            writer.write(body[:-1] if partial else body)
            await writer.drain()
            if partial:
                assert await reader.read() == b''
        except BaseException as error:
            errors.append(error)
        finally:
            writer.transport.abort()
            handlers.discard(task)
            finished.set()

    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    address = '127.0.0.1:' + str(server.sockets[0].getsockname()[1])
    try:
        yield address, finished
    finally:
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait_for(asyncio.gather(*tuple(handlers)), 1)
        assert not errors, errors


@pytest.mark.asyncio
async def test_repeated_cancellation_during_tensor_receive_closes_socket():
    from djinn.core.dtype_registry import allocate_tensor_buffer

    allocated = asyncio.Event()
    body = Codec.serialize_execute_response(torch.ones(8))

    def allocate(*args):
        result = allocate_tensor_buffer(*args)
        allocated.set()
        return result

    async with result_peer(body, partial=True) as (address, closed):
        with patch('djinn.wire.owned_response.allocate_tensor_buffer', side_effect=allocate):
            task = asyncio.create_task(request_owned_model(address, b'request', timeout=2))
            await asyncio.wait_for(allocated.wait(), .5)
            task.cancel()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, .5)
        await asyncio.wait_for(closed.wait(), .5)
        assert task.cancelled()


@pytest.mark.asyncio
async def test_receipts_toggle_preserves_exact_wire_digest_and_independent_outputs(monkeypatch):
    source = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    body = Codec.serialize_execute_response(source, {'native_metric': 2.5})
    request = b'opaque-request'
    records = []
    coordinator = object.__new__(DjinnCoordinator)

    with patch('djinn.wire.traffic_accounting.record_application_frame',
               side_effect=lambda **record: records.append(record)):
        monkeypatch.delenv('DJINN_TRAFFIC_RECEIPTS_PATH', raising=False)
        async with result_peer(body) as (address, _):
            kind, disabled = await coordinator._send_tcp_request(address, 6, request)
        assert kind == 6 and disabled.frame_sha256 is None and not records
        monkeypatch.setenv('DJINN_TRAFFIC_RECEIPTS_PATH', 'test-spy-no-file')
        async with result_peer(body) as (address, _):
            kind, enabled = await coordinator._send_tcp_request(address, 6, request)

    assert kind == 6 and torch.equal(disabled.result, enabled.result)
    assert enabled.result.dtype == source.dtype and enabled.metrics == disabled.metrics
    assert enabled.frame_sha256 == frame_payload_sha256(body)
    assert len(records) == 2
    assert records[0]['frame_sha256'] == frame_payload_sha256(request)
    assert records[1]['frame_sha256'] == frame_payload_sha256(body)
    assert records[1]['serialized_frame_bytes'] == 9 + len(body)
    disabled.result.zero_()
    source.fill_(-1)
    assert enabled.result.flatten().tolist() == list(range(12))


def test_default_executor_cpu_materialization_owns_nested_outputs():
    from djinn.server.hybrid_executor import HybridExecutor

    backing = torch.arange(12.).reshape(3, 4)
    output = {'logits': backing[:, 1:], 'other': (backing[0],)}
    frozen = HybridExecutor._materialize_to_cpu(object.__new__(HybridExecutor), output)
    backing.fill_(-1)
    assert frozen['logits'].tolist() == [[1., 2., 3.], [5., 6., 7.], [9., 10., 11.]]
    assert frozen['other'][0].tolist() == [0., 1., 2., 3.]
    assert frozen['logits'].untyped_storage().data_ptr() != backing.untyped_storage().data_ptr()
