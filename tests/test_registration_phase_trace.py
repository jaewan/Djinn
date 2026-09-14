"""The phase instrument must not change registration, and must not claim completeness it lacks."""
import json
import os

import pytest

from djinn.server import registration_phase_trace as trace


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(trace.TRACE_ENV, raising=False)


def test_disabled_by_default_and_records_nothing(tmp_path):
    assert trace.enabled() is False
    with trace.registration_trace("label") as recorder:
        with recorder.phase("digest"):
            pass
        recorder.note(anything=1)
    assert list(tmp_path.iterdir()) == []


def test_records_phases_and_a_residual_that_tiles_the_window(tmp_path, monkeypatch):
    sink = tmp_path / "trace.jsonl"
    monkeypatch.setenv(trace.TRACE_ENV, str(sink))
    with trace.registration_trace("m", fingerprint="fp") as recorder:
        with recorder.phase("digest") as span:
            span["bytes"] = 1234
        with recorder.phase("text_load"):
            pass
        recorder.note(registered=True)

    records, malformed = trace.read_records(sink)
    assert malformed == 0 and len(records) == 1
    record = records[0]
    assert record["label"] == "m" and record["fingerprint"] == "fp"
    assert record["registered"] is True and record["incomplete"] is False
    assert [p["phase"] for p in record["phases"]] == ["digest", "text_load"]
    assert record["phases"][0]["bytes"] == 1234
    # The decomposition must account for its own window: claimed + residual is
    # the total, and the residual is what no phase claimed.
    assert record["claimed_ns"] + record["residual_ns"] == record["total_ns"]
    assert record["residual_ns"] >= 0
    assert record["unterminated_phases"] == []


def test_a_failing_phase_is_recorded_and_its_exception_still_propagates(tmp_path, monkeypatch):
    sink = tmp_path / "trace.jsonl"
    monkeypatch.setenv(trace.TRACE_ENV, str(sink))
    with pytest.raises(RuntimeError, match="digest exploded"):
        with trace.registration_trace("m") as recorder:
            with recorder.phase("digest"):
                raise RuntimeError("digest exploded")

    record, _ = trace.read_records(sink)
    phase = record[0]["phases"][0]
    assert phase["phase"] == "digest" and "digest exploded" in phase["error"]
    # The scope still closed, so the record is readable rather than truncated.
    assert record[0]["incomplete"] is False


def test_an_unterminated_phase_is_named_rather_than_absorbed(tmp_path, monkeypatch):
    sink = tmp_path / "trace.jsonl"
    monkeypatch.setenv(trace.TRACE_ENV, str(sink))
    with trace.registration_trace("m") as recorder:
        opened = recorder.phase("ring_decision")
        opened.__enter__()          # entered and deliberately never exited

    record, _ = trace.read_records(sink)
    assert record[0]["unterminated_phases"] == ["ring_decision"]
    assert record[0]["phases"][0]["unterminated"] is True
    # It is counted, not silently dissolved into the unattributed residual.
    assert record[0]["claimed_ns"] + record[0]["residual_ns"] == record[0]["total_ns"]


def test_a_recorder_failure_never_reaches_the_registration(tmp_path, monkeypatch):
    monkeypatch.setenv(trace.TRACE_ENV, str(tmp_path / "no_such_dir" / "trace.jsonl"))
    performed = []
    with trace.registration_trace("m") as recorder:
        with recorder.phase("digest"):
            performed.append("digest ran")
    assert performed == ["digest ran"]          # unwritable sink did not raise


def test_unserializable_fields_do_not_lose_the_record(tmp_path, monkeypatch):
    sink = tmp_path / "trace.jsonl"
    monkeypatch.setenv(trace.TRACE_ENV, str(sink))
    with trace.registration_trace("m") as recorder:
        recorder.note(weird=object())
    records, malformed = trace.read_records(sink)
    assert malformed == 0 and len(records) == 1


def test_current_is_inert_outside_a_scope_and_bound_inside_one(tmp_path, monkeypatch):
    assert trace.current() is trace._INERT
    with trace.current().phase("free-standing"):
        pass                                    # usable with no scope open
    monkeypatch.setenv(trace.TRACE_ENV, str(tmp_path / "t.jsonl"))
    with trace.registration_trace("m") as recorder:
        assert trace.current() is recorder
    assert trace.current() is trace._INERT      # restored on exit
