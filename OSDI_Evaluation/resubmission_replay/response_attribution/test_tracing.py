"""CPU-only correctness/control tests; not a component timing campaign."""
import gc
import hashlib
import json
import unittest
from unittest.mock import patch
import weakref

import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire import traffic_accounting as traffic
from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import Recorder, component_tracing


ATTRIBUTES = ("serialize_execute_response", "_serialize_tensor",
              "deserialize_execute_response", "_deserialize_tensor")


def identities():
    return [vars(Codec)[name] for name in ATTRIBUTES] + [traffic.frame_payload_sha256]


class RecorderTests(unittest.TestCase):
    def test_scalar_nesting_completed_order_and_late_size(self):
        recorder = Recorder("worker")
        with recorder.span("outer", owner="one"):
            with recorder.span("inner") as span:
                span.set(bytes=7)
        inner, outer = recorder.events
        self.assertEqual([inner["id"], outer["id"]], [2, 1])
        self.assertEqual(inner["parent_id"], outer["id"])
        self.assertIsNone(outer["parent_id"])
        self.assertLessEqual(outer["start_ns"], inner["start_ns"])
        self.assertLessEqual(inner["end_ns"], outer["end_ns"])
        self.assertEqual(inner["bytes"], 7)
        self.assertEqual(recorder.active_spans, 0)
        json.dumps(recorder.events, allow_nan=False)
        with self.assertRaises(RuntimeError): span.set(bytes=8)

    def test_rejects_payload_fields_and_reserved_or_invalid_scalars(self):
        recorder = Recorder("client")
        for values in ({"payload": torch.ones(2)}, {"payload": b"bytes"}, {"x": {}},
                       {"id": 7}, {"bytes": True}, {"bytes": -1}, {"x": float("nan")},
                       {"x": "x" * 1025}):
            with self.subTest(values=list(values)):
                with self.assertRaises((ValueError, TypeError)):
                    with recorder.span("invalid", **values): pass
        self.assertEqual(recorder.events, [])

    def test_invalid_recorder_configuration(self):
        for role, count in (("", 1), (None, 1), ("x", 0), ("x", True), ("x", 1.5)):
            with self.subTest(role=role, count=count), self.assertRaises(ValueError):
                Recorder(role, count)

    def test_same_exception_propagates_without_stringifying_it(self):
        class Failure(Exception):
            def __str__(self): raise AssertionError("exception payload must not be inspected")
        failure, recorder = Failure(), Recorder("worker")
        try:
            with recorder.span("failing"):
                raise failure
        except Failure as observed:
            self.assertIs(observed, failure)
        self.assertTrue(recorder.events[0]["error"].endswith("Failure"))
        self.assertEqual(recorder.active_spans, 0)

    def test_bound_refuses_unrecorded_work(self):
        recorder, calls = Recorder("worker", max_events=1), []
        with self.assertRaisesRegex(RuntimeError, "event bound"):
            with recorder.span("outer"):
                with recorder.span("cannot-start"):
                    calls.append("unrecorded")
        self.assertEqual(calls, [])
        self.assertEqual(len(recorder.events), 1)
        self.assertIn("error", recorder.events[0])


class ComponentTests(unittest.TestCase):
    def test_full_response_hash_decode_identical_and_exact_descriptors_restored(self):
        tensor = torch.arange(42, dtype=torch.float32).reshape(1, 6, 7)
        metrics = {"session_id": "owner", "duration_ms": 1.25}
        plain = Codec.serialize_execute_response(tensor, metrics)
        original, recorder = identities(), Recorder("component")
        with component_tracing(recorder):
            self.assertTrue(all(a is not b for a, b in zip(original, identities())))
            with recorder.span("component_roundtrip", bytes=tensor.numel() * 4):
                payload = Codec.serialize_execute_response(tensor, metrics)
                result_hash = traffic.frame_payload_sha256(payload)
                output, observed_metrics, status, message = Codec.deserialize_execute_response(payload)
        self.assertTrue(all(a is b for a, b in zip(original, identities())))
        self.assertEqual(payload, plain)
        self.assertEqual(result_hash, hashlib.sha256(len(plain).to_bytes(8, "big") + plain).hexdigest())
        self.assertTrue(torch.equal(output, tensor))
        self.assertEqual((observed_metrics, status, message), (metrics, "success", None))
        rows = sorted(recorder.events, key=lambda row: row["id"])
        self.assertEqual([row["name"] for row in rows], ["component_roundtrip",
            "serialize_execute_response", "serialize_tensor", "frame_payload_sha256",
            "deserialize_execute_response", "deserialize_tensor"])
        self.assertEqual([row["parent_id"] for row in rows], [None, 1, 2, 1, 1, 5])
        self.assertEqual([row["bytes"] for row in rows], [168, len(plain), 168, len(plain), len(plain), 168])
        self.assertEqual(len(recorder.sources), 5)
        self.assertEqual(len(recorder.restoration), 5)
        for row in recorder.restoration:
            self.assertTrue(row["exact_original_restored"])
            self.assertFalse(row["foreign_change"])
            self.assertEqual(row["before_descriptor_id"], row["restored_descriptor_id"])
            self.assertEqual(row["before_callable_id"], row["restored_callable_id"])
        for row in recorder.sources:
            self.assertEqual(len(row["source_file_sha256"]), 64)
            self.assertGreater(row["first_line"], 0)
            self.assertNotEqual(row["before_callable_id"], row["installed_callable_id"])

    def test_original_return_object_is_not_replaced(self):
        output = b"fixed-original-object"
        def original(*args, **kwargs): return output
        with patch.object(Codec, "serialize_execute_response", staticmethod(original)):
            descriptor = vars(Codec)["serialize_execute_response"]
            recorder = Recorder("component")
            with component_tracing(recorder):
                self.assertIs(Codec.serialize_execute_response(object()), output)
            self.assertIs(vars(Codec)["serialize_execute_response"], descriptor)

    def test_no_extra_payload_hash_calls_or_value_inspection(self):
        tensor = torch.ones(2, 3)
        payload = Codec.serialize_execute_response(tensor)
        called = []
        original = traffic.frame_payload_sha256
        def counted(*chunks):
            called.append(tuple(map(len, chunks)))
            return original(*chunks)
        with patch.object(traffic, "frame_payload_sha256", counted):
            recorder = Recorder("component")
            with component_tracing(recorder):
                with patch.object(torch, "equal", side_effect=AssertionError("value scan")), \
                     patch.object(torch, "isfinite", side_effect=AssertionError("value scan")), \
                     patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA query")):
                    result = traffic.frame_payload_sha256(payload)
                    Codec.deserialize_execute_response(payload)
        self.assertEqual(called, [(len(payload),)])
        self.assertEqual(result, original(payload))

    def test_no_payload_or_tensor_lifetime_extension(self):
        recorder = Recorder("component")
        with component_tracing(recorder):
            tensor = torch.arange(12, dtype=torch.float32)
            tensor_ref = weakref.ref(tensor)
            payload = Codec.serialize_execute_response(tensor)
            output, _, _, _ = Codec.deserialize_execute_response(payload)
            output_ref = weakref.ref(output)
            del tensor, payload, output
            gc.collect()
            self.assertIsNone(tensor_ref())
            self.assertIsNone(output_ref())
        for row in recorder.events:
            self.assertTrue(all(value is None or type(value) in {str, int, float, bool} for value in row.values()))

    def test_nested_or_active_installation_refused_without_damage(self):
        original = identities()
        recorder = Recorder("component")
        with component_tracing(recorder):
            installed = identities()
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                with component_tracing(Recorder("second")): pass
            self.assertTrue(all(a is b for a, b in zip(installed, identities())))
        with recorder.span("root"):
            with self.assertRaisesRegex(RuntimeError, "quiescent"):
                with component_tracing(recorder): pass
        self.assertTrue(all(a is b for a, b in zip(original, identities())))

    def test_serializer_original_failure_recorded_and_identity_preserved(self):
        failure = ValueError("deliberate original serializer refusal")
        def original(*args, **kwargs): raise failure
        with patch.object(Codec, "_serialize_tensor", staticmethod(original)):
            before, recorder = identities(), Recorder("component")
            try:
                with component_tracing(recorder):
                    Codec.serialize_execute_response(torch.ones(1))
            except ValueError as observed:
                self.assertIs(observed, failure)
            else:
                self.fail("original refusal disappeared")
            self.assertTrue(all(a is b for a, b in zip(before, identities())))
        self.assertEqual(len(recorder.events), 2)
        self.assertTrue(all(row["error"] == "builtins.ValueError" for row in recorder.events))
        self.assertTrue(all(row["exact_original_restored"] for row in recorder.restoration))

    def test_decode_and_hash_failures_still_restore(self):
        for operation in (lambda: Codec.deserialize_execute_response(b"bad"),
                          lambda: traffic.frame_payload_sha256(bytearray(b"bad"))):
            with self.subTest(operation=operation):
                recorder, before = Recorder("component"), identities()
                with self.assertRaises((ValueError, TypeError)):
                    with component_tracing(recorder): operation()
                self.assertIn("error", recorder.events[-1])
                self.assertTrue(all(a is b for a, b in zip(before, identities())))

    def test_competing_mutation_refused_but_all_originals_restored(self):
        recorder, before = Recorder("component"), identities()
        with self.assertRaisesRegex(RuntimeError, "state changed"):
            with component_tracing(recorder):
                Codec._serialize_tensor = staticmethod(lambda value: b"foreign")
        self.assertTrue(all(a is b for a, b in zip(before, identities())))
        self.assertEqual(sum(row["foreign_change"] for row in recorder.restoration), 1)

    def test_competing_mutation_does_not_mask_original_exception(self):
        recorder, before, failure = Recorder("component"), identities(), RuntimeError("original")
        try:
            with component_tracing(recorder):
                traffic.frame_payload_sha256 = lambda *args: "foreign"
                raise failure
        except RuntimeError as observed:
            self.assertIs(observed, failure)
        self.assertTrue(all(a is b for a, b in zip(before, identities())))
        self.assertTrue(any(row["foreign_change"] for row in recorder.restoration))

    def test_bad_static_descriptor_rejected_before_partial_installation(self):
        with patch.object(Codec, "_serialize_tensor", lambda value: b"bad"):
            before = identities()
            with self.assertRaises(TypeError):
                with component_tracing(Recorder("component")): pass
            self.assertTrue(all(a is b for a, b in zip(before, identities())))

    def test_supported_tensor_dtypes_keep_bitwise_payload(self):
        for dtype in (torch.float16, torch.float32, torch.bfloat16, torch.int64, torch.bool):
            with self.subTest(dtype=dtype):
                tensor = torch.arange(12).reshape(3, 4).to(dtype).t()
                expected = Codec.serialize_execute_response(tensor)
                with component_tracing(Recorder("component")):
                    payload = Codec.serialize_execute_response(tensor)
                    output, _, _, _ = Codec.deserialize_execute_response(payload)
                self.assertEqual(payload, expected)
                self.assertTrue(torch.equal(output, tensor))
                self.assertEqual(output.dtype, tensor.dtype)


if __name__ == "__main__":
    unittest.main()
