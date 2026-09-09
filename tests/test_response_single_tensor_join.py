"""Byte-contract regression tests for the prospective one-join tensor branch.

These also pass on the legacy producer. They independently construct/parse the
wire frame; they neither implement the optimization nor measure its speed.
"""
import json
import struct
import unittest
from unittest.mock import patch

import numpy as np
import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec


def raw_bits(tensor):
    # Independent of dtype_registry and every production serialization helper.
    return bytes(tensor.detach().reshape(-1).contiguous().view(torch.uint8).tolist())


def tensor_fields(tensor):
    shape = json.dumps(list(tensor.shape)).encode("utf-8")
    dtype = str(tensor.dtype).encode("utf-8")
    raw = raw_bits(tensor)
    return (struct.pack(">I", len(shape)), shape, struct.pack(">I", len(dtype)),
            dtype, struct.pack(">Q", len(raw)), raw)


def expected_frame(result, metrics=None, status="success", message=None):
    if torch.is_tensor(result):
        kind, structure, body = 1, None, tensor_fields(result)
    elif isinstance(result, dict):
        kind = 2
        structure = {"keys": list(result), "types": [type(v).__name__ for v in result.values()]}
        parts = [struct.pack(">I", len(result))]
        for key, value in result.items():
            key = key.encode("utf-8")
            parts.extend((struct.pack(">I", len(key)), key, *tensor_fields(value)))
        body = tuple(parts)
    elif isinstance(result, (tuple, list)):
        kind = 3
        structure = {"length": len(result), "types": [type(v).__name__ for v in result]}
        body = (struct.pack(">I", len(result)), *(part for value in result for part in tensor_fields(value)))
    else:
        kind, structure, body = 4, {"type": type(result).__name__}, ()
    metadata = {"status": status, "metrics": metrics or {}, "result_structure": structure}
    if message:
        metadata["message"] = message
    encoded = json.dumps(metadata).encode("utf-8")
    # Protocol version/result tags are deliberately literal, not imported.
    return b"".join((struct.pack(">BIB", 2, len(encoded), kind), encoded, *body))


def independently_parse_tensor(frame):
    version, metadata_length, kind = struct.unpack_from(">BIB", frame, 0)
    if version != 2 or kind != 1:
        raise ValueError("expected version2 single tensor frame")
    cursor = 6
    metadata = json.loads(frame[cursor:cursor + metadata_length])
    cursor += metadata_length
    shape_length, = struct.unpack_from(">I", frame, cursor)
    cursor += 4
    shape = json.loads(frame[cursor:cursor + shape_length])
    cursor += shape_length
    dtype_length, = struct.unpack_from(">I", frame, cursor)
    cursor += 4
    dtype = frame[cursor:cursor + dtype_length].decode("utf-8")
    cursor += dtype_length
    count, = struct.unpack_from(">Q", frame, cursor)
    cursor += 8
    if cursor + count != len(frame):
        raise ValueError("missing or extra raw tensor bytes")
    return metadata, shape, dtype, frame[cursor:]


class SingleTensorResponseTests(unittest.TestCase):
    def check_frame(self, tensor, metrics=None, status="success", message=None):
        before = raw_bits(tensor)
        frame = Codec.serialize_execute_response(tensor, metrics, status, message)
        self.assertIs(type(frame), bytes)
        self.assertEqual(frame, expected_frame(tensor, metrics, status, message))
        metadata, shape, dtype, raw = independently_parse_tensor(frame)
        self.assertEqual(shape, list(tensor.shape))
        self.assertEqual(dtype, str(tensor.dtype))
        self.assertEqual(raw, before)
        self.assertEqual(metadata["status"], status)
        self.assertEqual(metadata["metrics"], metrics or {})
        self.assertEqual(metadata.get("message"), message if message else None)
        decoded, observed_metrics, observed_status, observed_message = Codec.deserialize_execute_response(frame)
        self.assertEqual(raw_bits(decoded), before)
        self.assertEqual(decoded.shape, tensor.shape)
        self.assertEqual(decoded.dtype, tensor.dtype)
        self.assertEqual((observed_metrics, observed_status, observed_message),
                         (metrics or {}, status, message if message else None))
        self.assertEqual(raw_bits(tensor), before)
        return frame, decoded

    def test_fp32_fp16_bf16_exact_bits_including_signed_zero(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                tensor = torch.tensor([0., -0., 1.5, -2.25, float("inf"), -float("inf")], dtype=dtype).reshape(1, 2, 3)
                _, decoded = self.check_frame(tensor)
                self.assertTrue(torch.signbit(decoded.flatten()[1]))
                self.assertFalse(torch.signbit(decoded.flatten()[0]))

    def test_noncontiguous_and_nonleaf_gradient_inputs_unchanged(self):
        leaf = torch.arange(24, dtype=torch.float32, requires_grad=True)
        tensor = (leaf * 1.5).reshape(4, 6).t()
        self.assertFalse(tensor.is_contiguous())
        grad_fn, stride = tensor.grad_fn, tensor.stride()
        _, output = self.check_frame(tensor)
        self.assertTrue(tensor.requires_grad)
        self.assertIs(tensor.grad_fn, grad_fn)
        self.assertEqual(tensor.stride(), stride)
        self.assertIsNone(leaf.grad)
        self.assertFalse(output.requires_grad)
        self.assertTrue(output.is_contiguous())

    def test_empty_and_scalar_geometry(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for tensor in (torch.empty(2, 0, 3, dtype=dtype), torch.tensor(-0., dtype=dtype)):
                with self.subTest(dtype=dtype, shape=tuple(tensor.shape)):
                    self.check_frame(tensor)

    def test_integer_and_boolean_tensor_branch_unchanged(self):
        for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
            with self.subTest(dtype=dtype):
                self.check_frame(torch.tensor([0, 1, 1, 0], dtype=dtype))

    def test_status_metrics_message_and_unicode_exactly_preserved(self):
        metrics = {"session_id": "owner-\u03bb", "duration_ms": 1.25,
                   "nested": {"values": [1, True, None]}, "empty": ""}
        for status in ("success", "error", "queued"):
            for message in (None, "", "diagnostic \u03bb detail"):
                with self.subTest(status=status, message=message):
                    self.check_frame(torch.ones(1), metrics, status, message)

    def test_decoded_responses_are_independent_owning_arrays(self):
        source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        frame, first = self.check_frame(source)
        second, _, _, _ = Codec.deserialize_execute_response(frame)
        original = raw_bits(source)
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertNotEqual(first.data_ptr(), source.data_ptr())
        self.assertFalse(np.shares_memory(first.numpy(), np.frombuffer(frame, dtype=np.uint8)))
        first.fill_(-99)
        self.assertEqual(raw_bits(second), original)
        self.assertEqual(raw_bits(source), original)
        self.assertEqual(frame, expected_frame(source))
        third, _, _, _ = Codec.deserialize_execute_response(frame)
        self.assertEqual(raw_bits(third), original)

    def test_tensor_codec_called_exactly_once_without_bypassing_it(self):
        original = Codec._serialize_tensor
        calls = []
        def observed(tensor):
            calls.append(tensor)
            return original(tensor)
        tensor = torch.arange(8, dtype=torch.float16)
        with patch.object(Codec, "_serialize_tensor", staticmethod(observed)):
            frame = Codec.serialize_execute_response(tensor)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0], tensor)
        self.assertEqual(frame, expected_frame(tensor))

    def test_existing_tensor_container_and_custom_branches_unchanged(self):
        left = torch.tensor([0., -0., 2.], dtype=torch.float32)
        right = torch.arange(6, dtype=torch.float16).reshape(2, 3).t()
        for result in ({"left": left, "right-\u03bb": right}, (left, right), [left, right], {}, (), [], None):
            with self.subTest(type=type(result).__name__, empty=result is None):
                metrics = {"owner": "container", "flag": False}
                frame = Codec.serialize_execute_response(result, metrics, "success", "retained")
                self.assertEqual(frame, expected_frame(result, metrics, "success", "retained"))
                decoded, returned, status, message = Codec.deserialize_execute_response(frame)
                self.assertEqual((returned, status, message), (metrics, "success", "retained"))
                if isinstance(result, dict):
                    self.assertEqual(list(decoded), list(result))
                    for key in result: self.assertEqual(raw_bits(decoded[key]), raw_bits(result[key]))
                elif isinstance(result, (tuple, list)):
                    self.assertEqual(len(decoded), len(result))
                    for observed, original in zip(decoded, result): self.assertEqual(raw_bits(observed), raw_bits(original))
                else:
                    self.assertIsNone(decoded)


if __name__ == "__main__":
    unittest.main()
