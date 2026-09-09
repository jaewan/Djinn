import struct

import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer


def test_nested_tensor_dictionary_round_trips_without_key_collision():
    request = {
        "left": {
            "shared": torch.tensor([1, 2], dtype=torch.int64),
            "half": torch.tensor([1.5, 2.5], dtype=torch.float16),
        },
        "right": {
            "shared": torch.tensor([3, 4], dtype=torch.int32),
        },
    }

    restored = SecureSerializer.deserialize_request(
        SecureSerializer.serialize_request(request)
    )

    assert set(restored) == {"left", "right"}
    for dictionary, expected in request.items():
        assert set(restored[dictionary]) == set(expected)
        for key, tensor in expected.items():
            assert restored[dictionary][key].dtype == tensor.dtype
            assert tuple(restored[dictionary][key].shape) == tuple(tensor.shape)
            assert torch.equal(restored[dictionary][key], tensor)


def test_nested_tensor_dictionary_missing_payload_fails_closed():
    blob = bytearray(
        SecureSerializer.serialize_request(
            {"payload": {"a": torch.tensor([1, 2], dtype=torch.int64)}}
        )
    )
    metadata_length = struct.unpack(">I", blob[1:5])[0]
    binary_count_offset = 5 + metadata_length
    assert struct.unpack(">I", blob[binary_count_offset : binary_count_offset + 4])[0] == 1
    del blob[binary_count_offset:]

    with pytest.raises(ValueError, match="Missing declared binary payloads"):
        SecureSerializer.deserialize_request(bytes(blob))


def test_nested_tensor_dictionary_preserves_integer_graph_ids():
    request = {
        "input_tensors": {
            3: torch.tensor([1.0, 2.0]),
            7: torch.tensor(4, dtype=torch.int64),
        }
    }

    restored = SecureSerializer.deserialize_request(
        SecureSerializer.serialize_request(request)
    )

    assert restored["input_tensors"].keys() == {3, 7}
    assert torch.equal(restored["input_tensors"][3], request["input_tensors"][3])
    assert torch.equal(restored["input_tensors"][7], request["input_tensors"][7])
