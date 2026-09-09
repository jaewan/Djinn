"""CPU protocol, append-only observer and exact200 boundary discrimination."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger, pilot, protocol as scope, reduce
from OSDI_Evaluation.resubmission_replay.switching_compare import contract, public
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import plan_lru, audit_lru_history


def event(index=0):
    return {"role": "weight", "direction": "h2d", "bytes": 16 + index * 16,
        "operation": "Tensor.copy_", "source_device": "cpu", "target_device": "cuda:0",
        "start_ns": 10 + 10 * index, "end_ns": 11 + 10 * index, "completion": "enclosing fence"}


def observed(events):
    totals = dict.fromkeys(ledger.TOTAL_KEYS, 0)
    for item in events:
        totals[item["role"] + "_" + item["direction"] + "_bytes"] += item["bytes"]
    return {"worker_pid": 123, "worker_start_ticks": 456,
        "copy_count": len(events), "copy_events": list(events), "copy_totals": totals}


class LedgerTests(unittest.TestCase):
    def test_wire_suffix_only_prefix_views_and_saved_roundtrip(self):
        encode, decode = ledger.Encoder(), ledger.Decoder()
        original, received, sent = [], [], []
        for length in (0, 1, 1, 3, 3):
            original = [event(i) for i in range(length)]
            frame = encode.snapshot(observed(original))
            sent.append(len(frame["copy_events"]["suffix"]))
            received.append(decode.snapshot(frame))
        self.assertEqual(sent, [0, 1, 0, 2, 0])
        self.assertEqual(sum(sent), 3)
        self.assertEqual(encode.logical_history_events, 8)
        self.assertIs(received[1]["copy_events"].events, received[3]["copy_events"].events)
        with self.assertRaises(TypeError):
            received[1]["copy_events"][0]["bytes"] = 999
        self.assertEqual(received[3]["copy_events"][:1], received[1]["copy_events"])
        artifact = decode.artifact()
        normalized = ledger.normalize(received)
        self.assertLess(len(json.dumps(normalized)), len(json.dumps([observed([event(i) for i in range(n)]) for n in (0, 1, 1, 3, 3)])))
        restored = ledger.resolver(artifact)(normalized)
        self.assertEqual([list(r["copy_events"]) for r in restored], [list(r["copy_events"]) for r in received])
        self.assertEqual(restored[-1]["copy_totals"], artifact["totals"])

    def test_encoder_rejects_rewritten_truncated_or_foreign_history(self):
        for mutation in ("rewrite", "truncate", "foreign", "count", "extra_field"):
            with self.subTest(mutation=mutation):
                encoder = ledger.Encoder()
                encoder.snapshot(observed([event(0), event(1)]))
                snapshot = observed([event(0), event(1), event(2)])
                if mutation == "rewrite": snapshot["copy_events"][0]["bytes"] = 999
                elif mutation == "truncate": snapshot = observed([event(0)])
                elif mutation == "foreign": snapshot["worker_pid"] = 999
                elif mutation == "count": snapshot["copy_count"] = 0
                else: snapshot["copy_events"][0]["unobserved"] = True
                with self.assertRaises(ValueError):
                    encoder.snapshot(snapshot)

    def test_decoder_rejects_skipped_replayed_corrupt_or_foreign_prefix_without_advancing(self):
        for mutation in ("offset", "prefix", "suffix", "hash", "total", "foreign", "totals", "drop"):
            with self.subTest(mutation=mutation):
                encoder, decoder = ledger.Encoder(), ledger.Decoder()
                first = encoder.snapshot(observed([event(0)]))
                decoder.snapshot(first)
                second = encoder.snapshot(observed([event(0), event(1)]))
                if mutation == "offset": second["copy_events"]["offset"] = 0
                elif mutation == "prefix": second["copy_events"]["prefix_sha256"] = "0" * 64
                elif mutation == "suffix": second["copy_events"]["suffix"][0]["bytes"] += 1
                elif mutation == "hash": second["copy_events"]["sha256"] = "0" * 64
                elif mutation == "total": second["copy_events"]["total"] += 1
                elif mutation == "foreign": second["worker_start_ticks"] = 999
                elif mutation == "totals": second["copy_totals"]["weight_h2d_bytes"] = 0
                else: second["copy_events"]["suffix"] = []
                with self.assertRaises(ValueError):
                    decoder.snapshot(second)
                self.assertEqual(len(decoder.events), 1)
                with self.assertRaises(ValueError):
                    decoder.snapshot(first)

    def test_saved_prefix_and_ledger_cannot_mutate_or_skip_events(self):
        for mutation in ("event", "hash", "count", "prefix_hash", "filename", "sent_count"):
            with self.subTest(mutation=mutation):
                encoder, decoder = ledger.Encoder(), ledger.Decoder()
                obs = decoder.snapshot(encoder.snapshot(observed([event(0), event(1)])))
                stored, artifact = ledger.normalize(obs), copy.deepcopy(decoder.artifact())
                if mutation == "event": artifact["events"][0]["bytes"] = 1
                elif mutation == "hash": artifact["sha256"] = "0" * 64
                elif mutation == "count": stored["copy_events"]["count"] = 3
                elif mutation == "prefix_hash": stored["copy_events"]["sha256"] = "0" * 64
                elif mutation == "filename": stored["copy_events"]["ledger_file"] = "../foreign.json"
                else: artifact["transmitted_copy_events"] = 3
                with self.assertRaises(ValueError):
                    ledger.resolver(artifact)(stored)

    def test_transport_adapters_preserve_non_snapshot_messages(self):
        class Raw:
            def __init__(self): self.values = []
            def send(self, value): self.values.append(value)
            def recv(self): return self.values.pop(0)
            def close(self): pass
        raw, encoder, decoder = Raw(), ledger.Encoder(), ledger.Decoder()
        sender, receiver = ledger.SendingConnection(raw, encoder), ledger.ReceivingConnection(raw, decoder)
        ack = {"ok": True, "result": {"stopped": True}}
        sender.send(ack)
        self.assertEqual(receiver.recv(), ack)
        sender.send({"ok": True, "result": observed([event(0)])})
        self.assertEqual(list(receiver.recv()["result"]["copy_events"]), [event(0)])

    def test_encoder_validation_and_failed_send_do_not_commit(self):
        encoder = ledger.Encoder()
        invalid = observed([event(0), event(1)])
        invalid["copy_events"][1]["bytes"] = -1
        with self.assertRaises(ValueError): encoder.snapshot(invalid)
        self.assertEqual((encoder.signatures, encoder.frames, encoder.identity), ([], 0, None))
        raw = mock.Mock()
        raw.send.side_effect = OSError("terminal transport failure")
        with self.assertRaisesRegex(OSError, "terminal"):
            ledger.SendingConnection(raw, encoder).send({"ok": True, "result": observed([event(0)])})
        self.assertEqual((encoder.signatures, encoder.frames, encoder.delta_events), ([], 0, 0))

    def test_empty_frames_require_new_ordinal_and_exact_integer_counters(self):
        encoder, decoder = ledger.Encoder(), ledger.Decoder()
        first = encoder.snapshot(observed([]))
        decoder.snapshot(first)
        with self.assertRaises(ValueError): decoder.snapshot(first)
        decoder.snapshot(encoder.snapshot(observed([])))
        self.assertEqual(decoder.frames, 2)
        for key in ("frame", "offset", "total", "copy_count"):
            with self.subTest(counter=key):
                frame = ledger.Encoder().snapshot(observed([]))
                target = frame if key == "copy_count" else frame["copy_events"]
                target[key] = False
                with self.assertRaises(ValueError): ledger.Decoder().snapshot(frame)

    def test_decoder_owns_new_event_dictionaries(self):
        frame = ledger.Encoder().snapshot(observed([event(0)]))
        decoder = ledger.Decoder()
        result = decoder.snapshot(frame)
        frame["copy_events"]["suffix"][0]["bytes"] = 999
        self.assertEqual(result["copy_events"][0]["bytes"], event(0)["bytes"])
        self.assertEqual(decoder.artifact()["events"], [event(0)])


class ProtocolTests(unittest.TestCase):
    def test_frozen_trace_and_asymmetric_capable_policy(self):
        spec = scope.protocol()
        self.assertEqual(len(spec["trace"]), 200)
        self.assertEqual(spec["zipf"]["counts"], {"A": 125, "B": 44, "C": 31})
        self.assertEqual(spec, scope.protocol())
        hits = {}
        for name, placement in (("djinn", "contiguous"), ("baseline", "packed")):
            rows = plan_lru(spec["trace"], contract.footprints(name), contract.GPU_WEIGHT_BUDGET, placement)
            value = audit_lru_history(spec["trace"], contract.footprints(name), contract.GPU_WEIGHT_BUDGET, rows, placement)
            hits[name] = value["hits"]
        self.assertEqual(hits, {"djinn": 116, "baseline": 150})
        self.assertFalse(spec["publication_statistics"])

    def test_protocol_refuses_any_trace_or_budget_change(self):
        for key in ("trace", "gpu_weight_budget_bytes", "generated_tokens", "zipf"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                value = scope.protocol()
                value[key] = None
                path = Path(directory) / "protocol.json"
                pilot.write_json(path, value)
                with self.assertRaises(ValueError): scope.load_protocol(path)

    def test_native_reuse_does_not_require_rewriting_its_old_trace(self):
        native = contract.protocol()
        self.assertNotEqual(native["trace"], scope.protocol()["trace"])
        self.assertTrue(scope.native_compatible(native))
        for key in ("revision", "input_ids"):
            wrong = copy.deepcopy(native)
            wrong["models"]["A"][key] = None
            with self.assertRaises(ValueError): scope.native_compatible(wrong)

    def test_entrypoint_and_protocol_substitution_restore_on_acquisition_failure(self):
        original_file, original_loader, original_snapshot = public.__file__, public.load_protocol, public.snapshot
        def failure(*args):
            self.assertEqual(public.__file__, pilot.__file__)
            self.assertIs(public.load_protocol, scope.load_protocol)
            raise RuntimeError("injected")
        with mock.patch.object(public, "run", failure):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                pilot.run_public(Path("unused"), Path("unused.json"))
        self.assertEqual(public.__file__, original_file)
        self.assertIs(public.load_protocol, original_loader)
        self.assertIs(public.snapshot, original_snapshot)


class BoundaryTests(unittest.TestCase):
    def test_all200_actual_owners_required_not_just_count(self):
        trace = scope.protocol()["trace"]
        owners = scope.expected_owners()
        report = {"requests": [{"owner": owner} for owner in owners],
            "final": {"sessions": dict.fromkeys(owners), "forward_count": 200}}
        worker = {"forwards": [{"owner": owner, "success": True} for owner in owners]}
        self.assertEqual(reduce.owners_complete(report, worker, trace), 200)
        for mutation in ("missing", "extra", "duplicate_row", "wrong_final", "wrong_forward", "failed", "old12"):
            with self.subTest(mutation=mutation):
                r, w = copy.deepcopy(report), copy.deepcopy(worker)
                if mutation == "missing": r["requests"].pop()
                elif mutation == "extra": r["requests"].append({"owner": "other"})
                elif mutation == "duplicate_row": r["requests"][-1] = r["requests"][0]
                elif mutation == "wrong_final": r["final"]["sessions"].pop(owners[-1]); r["final"]["sessions"]["other"] = None
                elif mutation == "wrong_forward": w["forwards"][-1]["owner"] = owners[0]
                elif mutation == "failed": w["forwards"][-1]["success"] = False
                else: r["final"]["forward_count"] = 12
                with self.assertRaises(ValueError): reduce.owners_complete(r, w, trace)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            # This is malformed test evidence, created by the capture writer,
            # not an edit of any repository or previously captured artifact.
            with path.open("x") as stream:
                stream.write('{"owner":1,"owner":2}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                reduce.read(path)


if __name__ == "__main__":
    unittest.main()
