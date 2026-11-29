"""Arm A's protocol, and the failure that IS its result.

The interesting datum for a process-per-session baseline is where it stops
admitting sessions and what it says when it does. These controls pin that the
failure is surfaced verbatim rather than smoothed into a smaller N, that the
arm holds nothing back on dormancy (it has no mechanism to), and that A' cannot
be produced by accident without MPS actually running.

No GPU: a stub worker stands in for the real one, so the protocol is exercised
without loading a model.
"""

import json
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dormancy import arm_process
from dormancy.arms import ArmFailure
from dormancy.cell import build_arm
from dormancy.workload import Workload

WORK = Workload(sessions=4, turns=2, think_seconds=1.0, prompt_tokens=8,
                generated_tokens=2, suffix_tokens=1,
                model="stub/model", revision="0" * 40)


@pytest.fixture
def stub_dir(tmp_path):
    return tmp_path


def _stub(monkeypatch, body: str, where: Path):
    """Point the arm at a worker script that needs no GPU.

    Written under tmp_path, not next to the real worker: a stub left in the
    package would be collected, committed, or mistaken for part of the arm.
    """
    script = where / "stub_worker.py"
    script.write_text(textwrap.dedent(body))
    monkeypatch.setattr(arm_process, "WORKER", script)
    return script


HEALTHY = '''
    import json, sys
    spec = json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ready": True, "device_bytes": 16 << 30}) + "\\n")
    sys.stdout.flush()
    absorbed = []
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd.get("cmd") == "close":
            break
        prompt = cmd["prompt_ids"]
        reused = bool(absorbed and prompt[:len(absorbed)] == absorbed)
        gen = [900, 901][: cmd["max_new_tokens"]]
        absorbed = prompt + gen[:-1]
        sys.stdout.write(json.dumps({"generated_ids": gen, "reused": reused,
                                     "device_bytes": 16 << 30}) + "\\n")
        sys.stdout.flush()
'''

OOM_AFTER_TWO = '''
    import json, os, sys
    from pathlib import Path
    counter = Path(os.environ["STUB_COUNTER"])
    n = int(counter.read_text() or "0") + 1
    counter.write_text(str(n))
    json.loads(sys.stdin.readline())
    if n > 2:
        sys.stdout.write(json.dumps({"ready": False, "error":
            "OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB"}) + "\\n")
        sys.stdout.flush()
        raise SystemExit(1)
    sys.stdout.write(json.dumps({"ready": True, "device_bytes": 16 << 30}) + "\\n")
    sys.stdout.flush()
    for line in sys.stdin:
        if json.loads(line).get("cmd") == "close":
            break
'''


def test_the_arm_serves_turns_and_reports_state_it_actually_kept(monkeypatch, stub_dir):
    _stub(monkeypatch, HEALTHY, stub_dir)
    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    try:
        handle = arm.open_session(0)
        first = arm.turn(handle, 0, [1, 2, 3])
        assert first.generated_ids == [900, 901]
        assert first.reused_state is None, "turn 0 has no prior state to reuse"

        # The driver hands the whole conversation; a process that owns its
        # session recognises its own prefix.
        second = arm.turn(handle, 1, [1, 2, 3, 900, 5])
        assert second.reused_state is True, (
            "a dedicated process never evicts, so its state must be there")
    finally:
        notes = arm.teardown()
    assert notes["sessions_admitted"] == 1
    assert "admission_failure" not in notes


def test_running_out_of_device_is_reported_verbatim_not_smoothed(monkeypatch, tmp_path, stub_dir):
    """The pre-registered datum: where the parking lot fills, and what it said."""
    counter = tmp_path / "n"
    counter.write_text("0")
    monkeypatch.setenv("STUB_COUNTER", str(counter))
    _stub(monkeypatch, OOM_AFTER_TWO, stub_dir)

    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    try:
        arm.open_session(0)
        arm.open_session(1)
        with pytest.raises(ArmFailure) as caught:
            arm.open_session(2)
        assert "CUDA out of memory" in str(caught.value), (
            "the device's own words are the measurement; do not paraphrase them")
        assert "session 2" in str(caught.value)
    finally:
        notes = arm.teardown()

    assert notes["sessions_admitted"] == 2, "admitted count must not include the failure"
    assert notes["admission_failed_at_session"] == 2
    assert "CUDA out of memory" in notes["admission_failure"]


def test_going_idle_does_nothing_because_there_is_nothing_to_do(monkeypatch, stub_dir):
    """Arm A has no dormancy mechanism; that absence is what it measures."""
    _stub(monkeypatch, HEALTHY, stub_dir)
    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    try:
        handle = arm.open_session(0)
        before = arm.owned_pids()
        arm.go_idle(handle, 600.0)
        arm.wake(handle)
        assert arm.owned_pids() == before, (
            "a process-per-session baseline must still be holding the device "
            "while its session thinks -- releasing anything here would make it "
            "a different arm")
    finally:
        arm.teardown()


def test_teardown_actually_reaps_every_worker(monkeypatch, stub_dir):
    _stub(monkeypatch, HEALTHY, stub_dir)
    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    arm.open_session(0)
    arm.open_session(1)
    pids = [w.proc.pid for w in arm._workers.values()]
    arm.teardown()
    for pid in pids:
        assert not Path(f"/proc/{pid}").exists() or _is_zombie(pid), (
            f"worker {pid} outlived the cell and still holds the device")


def _is_zombie(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rfind(")") + 2:].split(" ")[0] == "Z"
    except OSError:
        return True


def test_a_prime_refuses_to_run_without_mps(monkeypatch):
    """An A' number measured without MPS would be an A number, mislabelled."""
    monkeypatch.setattr(arm_process, "mps_is_running", lambda: False)
    arm = build_arm({"arm": "process_per_session_mps"})
    with pytest.raises(ArmFailure) as caught:
        arm.setup(WORK)
    assert "MPS" in str(caught.value)

    monkeypatch.setattr(arm_process, "mps_is_running", lambda: True)
    arm = build_arm({"arm": "process_per_session_mps"})
    arm.setup(WORK)          # now permitted
    assert arm.name == "process_per_session_mps"


def test_the_arm_is_reachable_from_the_plan_dispatcher():
    plain = build_arm({"arm": "process_per_session"})
    assert type(plain).__name__ == "ProcessArm" and plain.mps is False


# --- the two defects found by reviewing this arm after it was written --------

HANGS_FOREVER = '''
    import json, sys, time
    json.loads(sys.stdin.readline())
    time.sleep(3600)          # never answers
'''

FLOODS_STDERR = '''
    import json, sys
    json.loads(sys.stdin.readline())
    sys.stderr.write("x" * (512 * 1024))    # far past a 64 KiB pipe buffer
    sys.stderr.flush()
    sys.stdout.write(json.dumps({"ready": True, "device_bytes": 1}) + "\\n")
    sys.stdout.flush()
    for line in sys.stdin:
        if json.loads(line).get("cmd") == "close":
            break
'''


def test_a_worker_that_never_answers_fails_within_its_timeout(monkeypatch, stub_dir):
    """The timeouts were decoration: `_recv` took one and called a blocking
    readline, so a hung worker hung the whole cell with no bound."""
    import time as _time

    _stub(monkeypatch, HANGS_FOREVER, stub_dir)
    monkeypatch.setattr(arm_process, "READY_TIMEOUT_S", 1.5)

    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    began = _time.perf_counter()
    with pytest.raises(ArmFailure) as caught:
        arm.open_session(0)
    waited = _time.perf_counter() - began
    arm.teardown()

    assert waited < 20, f"the arm waited {waited:.0f}s on a hung worker"
    assert "did not answer within" in str(caught.value)


def test_a_worker_writing_heavily_to_stderr_is_not_deadlocked(monkeypatch, stub_dir):
    """stderr was a pipe nobody drained until failure.

    transformers writes shard-loading progress there; once 64 KiB of it is
    buffered the worker blocks mid-write, which looks exactly like a slow model
    load and would be recorded as this arm's own failure.
    """
    _stub(monkeypatch, FLOODS_STDERR, stub_dir)
    monkeypatch.setattr(arm_process, "READY_TIMEOUT_S", 20.0)

    arm = arm_process.ProcessArm()
    arm.setup(WORK)
    try:
        handle = arm.open_session(0)      # would block forever on a full pipe
        assert handle == 0
    finally:
        arm.teardown()
