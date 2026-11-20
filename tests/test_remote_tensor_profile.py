"""Failure and capacity controls for opt-in diagnostic evidence."""

import json
import os
from pathlib import Path
import threading
import time

import pytest

from djinn.core import remote_tensor_profile as profile


@pytest.fixture(autouse=True)
def isolated_sink(monkeypatch):
    assert profile.configure(None, timeout=1)["reconfigured"]
    monkeypatch.delenv(profile.ENV, raising=False)
    yield
    assert profile.configure(None, timeout=1)["reconfigured"]


def test_profile_disabled_has_no_side_effect(tmp_path):
    assert not profile.enabled()
    profile.emit("client", {"tag": "ignored"})
    assert not profile.status()["configured"]
    assert not profile.status()["writer_alive"]
    assert list(tmp_path.iterdir()) == []


def test_profile_event_is_bounded_process_owned_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv(profile.ENV, str(tmp_path))
    assert profile.enabled()
    event = {"tag": "measured", "duration_ms": 1.25}
    profile.emit("worker", event)
    event["tag"] = "changed after emission"
    result = profile.flush(1)
    assert result["complete"] and result["written_events"] == 1
    files = list(tmp_path.glob("worker-*.jsonl"))
    assert len(files) == 1
    recorded = json.loads(files[0].read_text())
    assert recorded == dict(component="worker", tag="measured", duration_ms=1.25,
                            pid=os.getpid())


def test_slow_sink_has_bounded_queue_and_never_blocks_emit_or_status(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def blocked(*args):
        entered.set()
        assert release.wait(3)
    monkeypatch.setattr(profile, "_write_event", blocked)
    profile.configure(str(tmp_path), max_events=2, max_bytes=1000)
    try:
        profile.emit("worker", {"tag": "first"})
        assert entered.wait(1)
        started = time.monotonic()
        for _ in range(100):
            profile.emit("worker", {"tag": "next"})
        state = profile.status()
        assert time.monotonic() - started < 1
        assert state["pending_events"] == state["accepted_events"] == 2
        assert state["dropped_events"] == 99
        assert state["pending_bytes"] <= 1000
        assert profile.flush(0)["flush_timed_out"]
        stopped = profile.shutdown(0)
        assert stopped["writer_alive"] and not stopped["complete"]
        for _ in range(4):
            assert not profile.configure(str(tmp_path / "new"), timeout=0)["reconfigured"]
        assert sum(t.name == "djinn-profile-writer" for t in threading.enumerate()) == 1
    finally:
        release.set()
        profile.shutdown(1)
    assert profile.status()["written_events"] == 2
    assert not profile.flush(0)["complete"]  # Drained does not hide dropped events.


def test_byte_bound_includes_inflight_event(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def blocked(*args):
        entered.set()
        assert release.wait(3)
    monkeypatch.setattr(profile, "_write_event", blocked)
    payload_size = len(profile._encode("worker", {"tag": "a"}, os.getpid()))
    profile.configure(str(tmp_path), max_events=100, max_bytes=payload_size)
    try:
        profile.emit("worker", {"tag": "a"})
        assert entered.wait(1)
        profile.emit("worker", {"tag": "a"})
        assert profile.status()["pending_bytes"] == payload_size
        assert profile.status()["dropped_events"] == 1
    finally:
        release.set()
        profile.shutdown(1)


def test_failed_sink_is_fail_open_and_evidence_incomplete(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("simulated disk full")
    monkeypatch.setattr(profile, "_write_event", fail)
    profile.configure(str(tmp_path))
    profile.emit("worker", {"duration_ms": 2})
    state = profile.flush(1)
    assert state["failed_events"] == 1 and state["error_type"] == "OSError"
    assert not state["complete"]
    profile.emit("worker", {"duration_ms": 3})
    assert profile.status()["dropped_events"] == 1


def test_bad_payloads_are_dropped_without_calling_user_code(tmp_path):
    class Dangerous:
        def __str__(self):
            raise AssertionError("must not stringify objects")
    profile.configure(str(tmp_path))
    for value in (Dangerous(), {"nested": "mapping"}, [1], float("inf"),
                  float("nan"), "a" * 1025, 1 << 65):
        profile.emit("worker", {"tag": value})
    profile.emit("../escape", {"tag": "a"})
    profile.emit("worker", {"token": "secret"})
    profile.emit("worker", {f"v{i}": "x" * 1024 for i in range(5)})
    state = profile.flush(1)
    assert state["invalid_events"] == state["dropped_events"] == 10
    assert state["accepted_events"] == 0 and not state["complete"]
    assert not list(tmp_path.glob("*.jsonl"))


def test_bad_directory_does_not_raise_to_emitter(tmp_path):
    destination = tmp_path / "file"
    destination.write_text("not a directory")
    profile.configure(str(destination / "child"))
    profile.emit("worker", {"tag": "a"})
    assert profile.flush(1)["failed_events"] == 1


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO")
def test_fifo_destination_never_blocks_writer(tmp_path):
    os.mkfifo(tmp_path / f"worker-{os.getpid()}.jsonl")
    profile.configure(str(tmp_path))
    profile.emit("worker", {"tag": "a"})
    state = profile.flush(1)
    assert not state["flush_timed_out"] and state["failed_events"] == 1


def test_environment_change_requires_explicit_reconfiguration(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    profile.configure(str(first))
    profile.emit("worker", {"tag": "first"})
    assert profile.flush(1)["complete"]
    monkeypatch.setenv(profile.ENV, str(second))
    profile.emit("worker", {"tag": "changed"})
    assert profile.status()["configuration_drops"] == 1
    changed = profile.configure(str(second), timeout=1)
    assert changed["reconfigured"]
    assert changed["previous"]["dropped_events"] == 1
    profile.emit("worker", {"tag": "second"})
    assert profile.flush(1)["complete"]
    assert len(list(first.glob("*.jsonl"))) == len(list(second.glob("*.jsonl"))) == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_fork_does_not_inherit_writer_queue_or_locks(tmp_path):
    profile.configure(str(tmp_path), max_events=3, max_bytes=7000)
    profile.emit("worker", {"tag": "parent"})
    assert profile.flush(1)["complete"]
    # Exercise the strongest case: the inherited configuration lock is held by
    # a vanished thread from the child's perspective. The fork hook resets it.
    inherited_lock = profile._configuration_lock
    inherited_lock.acquire()
    try:
        child = os.fork()
    finally:
        inherited_lock.release()
    if child == 0:
        try:
            profile.emit("worker", {"tag": "child"})
            outcome = profile.flush(1)
            code = 0 if (outcome["complete"] and outcome["written_events"] == 1
                         and outcome["max_events"] == 3 and outcome["max_bytes"] == 7000) else 2
        except BaseException:
            code = 3
        os._exit(code)
    _, code = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(code) == 0
    assert json.loads((tmp_path / f"worker-{child}.jsonl").read_text())["tag"] == "child"
    assert profile.status()["accepted_events"] == 1


def test_explicit_configuration_rejects_invalid_limits(tmp_path):
    for kwargs in ({"max_events": 0}, {"max_bytes": -1}, {"timeout": float("inf")}):
        with pytest.raises(ValueError):
            profile.configure(str(tmp_path), **kwargs)


@pytest.mark.parametrize('timeout', [10**400, -10**400, float('inf'), True])
def test_flush_rejects_invalid_timeout_without_overflow(timeout):
    with pytest.raises(ValueError):
        profile.flush(timeout)
