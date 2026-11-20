"""Wire-identity controls for copy-free remote-tensor response assembly."""

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.result_segments import ResultSegments
from djinn.wire.traffic_accounting import frame_payload_sha256


@pytest.mark.parametrize('size', [1025, 4096, 128 * 1024])
def test_large_data_response_segments_are_wire_identical(size):
    payload = bytes((index % 251 for index in range(size)))
    response = {
        'status': 'success',
        'shape': [size // 4],
        'dtype': 'torch.float32',
        'data': payload,
        'placement': 'parked',
        'commit_state': 'committed',
    }

    expected = SecureSerializer.serialize_response(response)
    actual = SecureSerializer.serialize_response_segments(response)

    assert isinstance(actual, ResultSegments)
    assert actual.parts[1].obj is payload
    assert actual.parts[1].readonly
    assert b''.join(actual.parts) == expected
    assert actual.frame_sha256() == frame_payload_sha256(expected)
    assert SecureSerializer.deserialize_response(b''.join(actual.parts)) == response


@pytest.mark.parametrize('payload', [b'', b'x' * 1024])
def test_small_data_response_uses_canonical_bytes(payload):
    response = {'status': 'success', 'data': payload}
    actual = SecureSerializer.serialize_response_segments(response)
    assert type(actual) is bytes
    assert actual == SecureSerializer.serialize_response(response)


def test_additional_binary_field_uses_canonical_encoder():
    response = {'status': 'success', 'data': b'x' * 2048, 'proof': b'y' * 2048}
    actual = SecureSerializer.serialize_response_segments(response)
    assert type(actual) is bytes
    assert actual == SecureSerializer.serialize_response(response)


def test_borrowed_readonly_payload_is_wire_identical_and_retained():
    owner = bytearray(b'x' * 4096)
    payload = memoryview(owner).toreadonly()
    response = {'status': 'success', 'data': payload, 'shape': [1024]}
    expected_response = dict(response, data=bytes(payload))

    actual = SecureSerializer.serialize_response_segments(response)

    assert isinstance(actual, ResultSegments)
    assert actual.parts[1] is payload
    assert payload in actual.owners
    expected = SecureSerializer.serialize_response(expected_response)
    assert b''.join(actual.parts) == expected
    assert SecureSerializer.deserialize_response(b''.join(actual.parts)) == expected_response


def test_borrowed_writable_payload_is_refused():
    with pytest.raises(TypeError, match='read-only'):
        SecureSerializer.serialize_response_segments({
            'status': 'success', 'data': memoryview(bytearray(2048))
        })
