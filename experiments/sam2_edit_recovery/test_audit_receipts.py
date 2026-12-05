"""Mutate a copy of the qualified CPU trace and require the auditor to reject it."""
import json
from pathlib import Path

import pytest

from audit_receipts import Auditor

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "results" / "review_cpu"


@pytest.fixture
def evidence(tmp_path):
    source = EVIDENCE / "comparison"
    trial = "native-1"
    ready = json.loads((source / trial / "ready.json").read_text())
    oracle = json.loads((EVIDENCE / "oracle.json").read_text())
    protocol = json.loads((HERE / "protocol.json").read_text())
    offers = [json.loads(line) for line in (source / trial / "offers.jsonl").read_text().splitlines()]
    events = [json.loads(line) for line in (source / trial / "events.jsonl").read_text().splitlines()]
    (tmp_path / trial).mkdir()
    (tmp_path / "masks").symlink_to(source / "masks", target_is_directory=True)

    def audit():
        for i, event in enumerate(events, 1):
            event["sequence"] = i
        for name, rows in (("events", events), ("offers", offers)):
            (tmp_path / trial / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return Auditor(tmp_path, trial, oracle, protocol, ready).run()

    return offers, events, ready, oracle, audit


def find_offer(offers, label, session=None):
    return next(o for o in offers if o["label"] == label and
                (session is None or o["request"]["session_id"] == session))


def find_event(events, offer, kind):
    return next(e for e in events if e["event"] == kind and e["offer_id"] == offer["request"]["offer_id"])


def test_original_trace(evidence):
    *_, audit = evidence
    result = audit()
    assert result["passed"], result["failures"]


@pytest.mark.parametrize("change,failure", [
    ("deferred_commit", "incorrect event order"),
    ("second_commit", "commit count 2 != 1"),
    ("edit_on_replay", "decoder_call count"),
    ("missing_bob_edit", "upstream_edit count"),
    ("wrong_operation", "operation, attempt or base revision differs"),
    ("unmatched_arrival", "worker events and client offers reference different offer IDs"),
    ("wrong_close_revision", "revision 999"),
    ("wrong_fault", "expected execution_aborted"),
    ("wrong_arm", "wrong worker arm"),
])
def test_trace_rejects_false_passes(evidence, change, failure):
    offers, events, ready, _, audit = evidence
    dropped = find_offer(offers, "alice_correction_dropped")
    replay = find_offer(offers, "alice_replay")
    if change == "deferred_commit":
        commit = find_event(events, dropped, "commit")
        events.remove(commit)
        arrival = find_event(events, replay, "rpc_received")
        events.insert(events.index(arrival) + 1, commit)
    elif change == "second_commit":
        commit = find_event(events, dropped, "commit")
        events.insert(events.index(commit) + 1, dict(commit, revision=3))
    elif change == "edit_on_replay":
        find_event(events, dropped, "decoder_call")["offer_id"] = replay["request"]["offer_id"]
    elif change == "missing_bob_edit":
        events.remove(find_event(events, find_offer(offers, "bob_edit"), "upstream_edit"))
    elif change == "wrong_operation":
        req = find_offer(offers, "deliberate_second_edit")["request"]
        req.update(op="observe", payload={"start_frame": 0})
    elif change == "unmatched_arrival":
        find_event(events, dropped, "rpc_received")["offer_id"] = "unknown"
    elif change == "wrong_close_revision":
        find_offer(offers, "close", "lost-alice")["response"]["revision"] = 999
    elif change == "wrong_fault":
        find_offer(offers, "aborted_correction")["response"]["code"] = "internal_error"
    elif change == "wrong_arm":
        ready["arm"] = "djinn"
    result = audit()
    assert not result["passed"]
    assert any(failure in f for f in result["failures"]), result["failures"]


def synthetic_gpu_events(offers, events, ready, oracle):
    # Only exercise the evidence rules. All original predictor outputs are CPU outputs.
    ready["device"] = oracle["device"] = "cuda:0"
    for e in events:
        if e["event"] == "logits":
            h, w = e["shape"]
            e.update(logit_source_device="cuda:0", harness_logit_d2h_bytes=4 * h * w)
    for label in ("open", "bob_edit", "bob_track", "bob_track_replay"):
        offer = find_offer(offers, label, "lost-bob")
        req = offer["request"]
        group = [e for e in events if e["offer_id"] == req["offer_id"]]
        sample = {k: req[k] for k in ("session_id", "op", "attempt", "offer_id")}
        sample.update(event="bob_gpu_allocation", monotonic_ns=group[-1]["monotonic_ns"],
                      device="cuda:0", allocated_before_bytes=10, allocated_after_bytes=11,
                      peak_allocated_bytes=15, peak_reserved_bytes=20)
        events.insert(events.index(group[-1]) + 1, sample)


@pytest.mark.parametrize("change,failure", [
    ("valid", None),
    ("wrong_logit_device", "wrong logit source device"),
    ("wrong_gauge_device", "wrong GPU allocation device"),
    ("zero", "invalid GPU allocation peak"),
    ("replay_substituted", "missing or duplicate offer-scoped"),
    ("early_gauge", "allocation sample precedes completion"),
    ("no_bob_decoder", "decoder_call count"),
])
def test_gpu_evidence_gate(evidence, change, failure):
    offers, events, ready, oracle, audit = evidence
    synthetic_gpu_events(offers, events, ready, oracle)
    track = find_offer(offers, "bob_track")
    sample = find_event(events, track, "bob_gpu_allocation")
    if change == "wrong_logit_device":
        find_event(events, track, "logits")["logit_source_device"] = "cuda:77"
    elif change == "wrong_gauge_device":
        sample["device"] = "cuda:77"
    elif change == "zero":
        sample.update(allocated_before_bytes=0, allocated_after_bytes=0, peak_allocated_bytes=0, peak_reserved_bytes=0)
    elif change == "replay_substituted":
        events.remove(sample)
    elif change == "early_gauge":
        events.remove(sample)
        events.insert(events.index(find_event(events, track, "rpc_received")) + 1, sample)
    elif change == "no_bob_decoder":
        events.remove(find_event(events, track, "decoder_call"))
    result = audit()
    if failure is None:
        assert result["passed"], result["failures"]
    else:
        assert not result["passed"]
        assert any(failure in f for f in result["failures"]), result["failures"]
