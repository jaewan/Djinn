"""The shared connector sends no bytes and does not multiply connect timeouts."""
import socket
import time

import pytest

from djinn.wire import tcp_options as tcp


class Clock:
    now = 0.0

    def advance(self, duration):
        self.now += duration

    def __call__(self):
        return self.now


class Candidate:
    def __init__(self, clock, *, duration=0, error=None):
        self.clock = clock
        self.duration = duration
        self.error = error
        self.timeout = None
        self.address = None
        self.closed = False

    def settimeout(self, value):
        self.timeout = value

    def connect(self, address):
        self.address = address
        self.clock.advance(self.duration)
        if self.error is not None:
            raise self.error

    def sendall(self, _value):
        pytest.fail("connector must not send application bytes")

    def setsockopt(self, *_args):
        pytest.fail("socket policy belongs to the caller")

    def close(self):
        self.closed = True


def resolved(*addresses):
    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (host, 123))
            for host in addresses]


def sockets(monkeypatch, clock, *candidates):
    created = []
    values = iter(candidates)

    def create(family, kind, protocol):
        result = next(values)
        created.append((family, kind, protocol, result))
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(tcp.time, "monotonic", clock)
    monkeypatch.setattr(tcp.socket, "socket", create)
    return created


@pytest.mark.parametrize("host,family,address", [
    ("127.0.0.1", socket.AF_INET, ("127.0.0.1", 123)),
    ("::1", socket.AF_INET6, ("::1", 123, 0, 0)),
])
def test_numeric_literals_bypass_resolver_and_keep_socket_policy_with_caller(
        monkeypatch, host, family, address):
    clock = Clock()
    candidate = Candidate(clock, duration=.1)
    created = sockets(monkeypatch, clock, candidate)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: pytest.fail("numeric DNS"))
    result = tcp.connect_with_deadline(host, 123, 1)
    assert result is candidate and candidate.address == address
    assert created == [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, candidate)]
    assert candidate.timeout == 1 and not candidate.closed


def test_numeric_ipv4_uses_a_real_loopback_socket_without_resolution(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(2)
        monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: pytest.fail("numeric DNS"))
        with tcp.connect_with_deadline("127.0.0.1", listener.getsockname()[1],
                                       time.monotonic() + 2) as connected:
            accepted, _address = listener.accept()
            with accepted:
                accepted.settimeout(.02)
                with pytest.raises(socket.timeout):
                    accepted.recv(1)
            assert connected.family == socket.AF_INET


def test_each_failed_address_consumes_the_shared_budget(monkeypatch):
    clock = Clock()
    first = Candidate(clock, duration=.6, error=ConnectionRefusedError("first"))
    second = Candidate(clock, duration=.1)
    created = sockets(monkeypatch, clock, first, second)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: resolved("192.0.2.1", "192.0.2.2"))
    assert tcp.connect_with_deadline("worker.example", 123, 1) is second
    assert first.timeout == 1 and second.timeout == pytest.approx(.4)
    assert first.closed and not second.closed and len(created) == 2


def test_exhausted_budget_never_creates_later_address_sockets(monkeypatch):
    clock = Clock()
    first = Candidate(clock, duration=1, error=TimeoutError("first"))
    created = sockets(monkeypatch, clock, first)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: resolved("192.0.2.1", "192.0.2.2"))
    with pytest.raises(TimeoutError, match="deadline"):
        tcp.connect_with_deadline("worker.example", 123, 1)
    assert first.closed and len(created) == 1


def test_expired_resolution_creates_no_socket_or_stream_bytes(monkeypatch):
    clock = Clock()
    created = sockets(monkeypatch, clock)

    def resolve(*_args):
        clock.advance(2)
        return resolved("192.0.2.1")

    monkeypatch.setattr(tcp.socket, "getaddrinfo", resolve)
    with pytest.raises(TimeoutError, match="deadline"):
        tcp.connect_with_deadline("worker.example", 123, 1)
    assert clock.now == 2 and not created


def test_already_expired_deadline_does_not_resolve(monkeypatch):
    clock = Clock()
    created = sockets(monkeypatch, clock)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: pytest.fail("expired DNS"))
    with pytest.raises(TimeoutError, match="deadline"):
        tcp.connect_with_deadline("worker.example", 123, 0)
    assert not created


@pytest.mark.parametrize("failure", [OSError("failed"), TimeoutError("timed out"),
                                    KeyboardInterrupt("interrupted")])
def test_failed_or_interrupted_socket_is_closed(monkeypatch, failure):
    clock = Clock()
    candidate = Candidate(clock, error=failure)
    sockets(monkeypatch, clock, candidate)
    with pytest.raises(type(failure)) as raised:
        tcp.connect_with_deadline("127.0.0.1", 123, 1)
    assert raised.value is failure and candidate.closed


def test_success_returning_after_deadline_is_closed(monkeypatch):
    clock = Clock()
    candidate = Candidate(clock, duration=2)
    sockets(monkeypatch, clock, candidate)
    with pytest.raises(TimeoutError, match="deadline"):
        tcp.connect_with_deadline("127.0.0.1", 123, 1)
    assert candidate.closed


def test_last_connect_error_is_preserved(monkeypatch):
    clock = Clock()
    last = ConnectionRefusedError("last address")
    first = Candidate(clock, error=OSError("first address"))
    second = Candidate(clock, error=last)
    sockets(monkeypatch, clock, first, second)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: resolved("192.0.2.1", "192.0.2.2"))
    with pytest.raises(ConnectionRefusedError) as raised:
        tcp.connect_with_deadline("worker.example", 123, 1)
    assert raised.value is last and first.closed and second.closed


@pytest.mark.parametrize("addresses", [[], [
    (socket.AF_UNIX, socket.SOCK_STREAM, 0, "", "/tmp/unused"),
    (socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP, "", ("192.0.2.1", 123)),
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_UDP, "", ("192.0.2.2", 123)),
]])
def test_empty_or_non_tcp_resolution_is_predictably_refused(monkeypatch, addresses):
    clock = Clock()
    created = sockets(monkeypatch, clock)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: addresses)
    with pytest.raises(OSError, match="no usable TCP addresses"):
        tcp.connect_with_deadline("worker.example", 123, 1)
    assert not created


def test_socket_creation_failure_advances_to_next_tcp_address(monkeypatch):
    clock = Clock()
    candidate = Candidate(clock)
    created = sockets(monkeypatch, clock, OSError("family unavailable"), candidate)
    monkeypatch.setattr(tcp.socket, "getaddrinfo", lambda *_args: resolved("192.0.2.1", "192.0.2.2"))
    assert tcp.connect_with_deadline("worker.example", 123, 1) is candidate
    assert len(created) == 2 and candidate.address == ("192.0.2.2", 123)


def test_resolver_error_is_preserved_without_sockets(monkeypatch):
    clock = Clock()
    created = sockets(monkeypatch, clock)
    failure = socket.gaierror(socket.EAI_NONAME, "no hostname")

    def resolve(*_args):
        raise failure

    monkeypatch.setattr(tcp.socket, "getaddrinfo", resolve)
    with pytest.raises(socket.gaierror) as raised:
        tcp.connect_with_deadline("worker.example", 123, 1)
    assert raised.value is failure and not created
