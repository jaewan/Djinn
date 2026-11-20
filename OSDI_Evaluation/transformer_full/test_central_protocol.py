import socket

import pytest

from .central_protocol import REQUEST, recv_frame, send_frame


def test_frame_round_trip_and_byte_count():
    left, right = socket.socketpair()
    try:
        sent = send_frame(left, REQUEST, {"op": "forward"}, b"payload")
        kind, metadata, payload, received = recv_frame(right)
    finally:
        left.close()
        right.close()
    assert kind == REQUEST
    assert metadata == {"op": "forward"}
    assert payload == b"payload"
    assert received == sent


def test_truncated_frame_fails_closed():
    left, right = socket.socketpair()
    try:
        left.sendall(b"short")
        left.close()
        with pytest.raises(EOFError):
            recv_frame(right)
    finally:
        right.close()
