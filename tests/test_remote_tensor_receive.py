"""Bounded fragmented receive preserves framing, deadline and no-replay contract."""
import socket
import struct
import pytest
from djinn.frontend.core import remote_tensor_rpc as rpc


class FragmentedSocket:
    def __init__(self, data, chunk=7):
        self.data = memoryview(data)
        self.chunk = chunk
        self.offset = 0
        self.closed = False
        self.read_sizes = []
        self.events = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def settimeout(self, value):
        assert value > 0

    def setsockopt(self, level, option, value):
        self.events.append(('setsockopt', level, option, value))

    def sendall(self, value):
        self.events.append(('sendall', bytes(value)))

    def recv_into(self, destination):
        self.read_sizes.append(len(destination))
        count = min(len(destination), self.chunk, len(self.data)-self.offset)
        destination[:count] = self.data[self.offset:self.offset+count]
        self.offset += count
        return count


def connect(monkeypatch, sock):
    calls = []
    def create(*args, **kwargs):
        calls.append(args)
        return sock
    monkeypatch.setattr(rpc, 'connect_with_deadline', create)
    return calls


def test_fragmented_frame_keeps_immutable_decoder_boundary(monkeypatch):
    body = b'owned payload' * 1000
    sock = FragmentedSocket(bytes([rpc.MessageType.REMOTE_TENSOR])+struct.pack('>Q',len(body))+body)
    calls = connect(monkeypatch, sock)
    def decode(data):
        assert type(data) is bytes and data == body
        return {'data': data}
    monkeypatch.setattr(rpc.SecureSerializer,'deserialize_response',decode)
    result, sent, received = rpc._exchange('127.0.0.1:1',b'request',10,max_response=len(body))
    assert result['data'] == body and sent == 16 and received == 9+len(body)
    assert sock.closed and len(calls)==1


@pytest.mark.parametrize('message_type', [rpc.MessageType.REMOTE_TENSOR,
                                         rpc.MessageType.REMOTE_TENSOR_RENEW])
def test_exchange_applies_only_common_latency_policy_before_first_send(monkeypatch, message_type):
    body = rpc.SecureSerializer.serialize_response({'status': 'success'})
    sock = FragmentedSocket(bytes([message_type])+struct.pack('>Q',len(body))+body)
    connect(monkeypatch, sock)
    result, _, _ = rpc._exchange('127.0.0.1:1', b'request', 10,
                                 message_type=message_type)
    assert result['status'] == 'success'
    assert sock.events == [
        ('setsockopt', socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        ('sendall', bytes([message_type])+struct.pack('>Q',len(b'request'))),
        ('sendall', b'request'),
    ]


@pytest.mark.parametrize('kind,size',[(255,4097),(0,1)])
def test_bad_header_never_reads_or_allocates_body(monkeypatch,kind,size):
    sock = FragmentedSocket(bytes([kind])+struct.pack('>Q',size))
    calls = connect(monkeypatch,sock)
    with pytest.raises(ValueError,match='frame'):
        rpc._exchange('127.0.0.1:1',b'',10,max_response=4096)
    assert sock.offset == 9 and max(sock.read_sizes)<=8
    assert sock.closed and len(calls)==1


def test_truncated_body_does_not_decode_or_retry(monkeypatch):
    sock = FragmentedSocket(bytes([rpc.MessageType.REMOTE_TENSOR])+struct.pack('>Q',100)+b'partial')
    calls = connect(monkeypatch,sock)
    monkeypatch.setattr(rpc.SecureSerializer,'deserialize_response',lambda _: pytest.fail('partial decode'))
    with pytest.raises(EOFError):
        rpc._exchange('127.0.0.1:1',b'',10)
    assert sock.closed and len(calls)==1


def test_fragmentation_does_not_extend_absolute_deadline(monkeypatch):
    sock = FragmentedSocket(bytes([rpc.MessageType.REMOTE_TENSOR])+struct.pack('>Q',100)+b'x'*100,chunk=1)
    calls = connect(monkeypatch,sock)
    clock = iter(i*.1 for i in range(100))
    monkeypatch.setattr(rpc.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(rpc.SecureSerializer,'deserialize_response',lambda _: pytest.fail('partial decode'))
    with pytest.raises(TimeoutError):
        rpc._exchange('127.0.0.1:1',b'',.7)
    assert sock.closed and len(calls)==1
