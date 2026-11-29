"""What the campaign measures, and what it must not quietly leave out.

Two measurement defects found by an independent review, both of which made
Djinn look better than it is:

  * the driver called `arm.wake()` -- where the declared arm signals COMPUTE and
    restores its parked KV -- BEFORE starting the clock, so the restore was
    excluded from every latency ever reported; and
  * latency ran from dispatch rather than from when a turn became due, so a
    turn held behind an overrunning batch recorded no queueing, which is the
    delay a capacity experiment exists to surface.

And one validity gap: saved cells omitted the generated tokens, so no
output-equivalence gate was possible -- which is how a continuation defect
returning plausible-length wrong output survived a whole campaign.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dormancy.workload import CellResult, TurnResult


def test_latency_is_response_time_from_when_the_turn_was_due():
    turn = TurnResult(session=0, turn=1, submitted_at=100.0,
                      dispatched_at=100.7, completed_at=102.0)
    assert turn.latency == 2.0, (
        "latency measured from dispatch hides the 0.7 s the turn spent waiting")


def test_a_cell_reports_the_queueing_it_used_to_hide():
    cell = CellResult(arm="a", workload_identity="w", sessions=1, think_seconds=1.0)
    cell.turns = [TurnResult(session=0, turn=0, submitted_at=0.0, dispatched_at=0.4,
                             completed_at=1.0, generated_ids=[1])]
    assert cell.to_json()["turns"][0]["queued_for"] == 0.4


def test_generated_tokens_survive_into_the_saved_cell():
    cell = CellResult(arm="a", workload_identity="w", sessions=1, think_seconds=1.0)
    cell.turns = [TurnResult(session=0, turn=0, submitted_at=0.0, completed_at=1.0,
                             generated_ids=[7, 8, 9])]
    assert cell.to_json()["turns"][0]["generated_ids"] == [7, 8, 9], (
        "a cell that records latency and survival but not output cannot tell "
        "anyone whether the arm computed the right answer")


def test_two_arms_agreeing_on_tokens_agree_on_the_digest():
    def cell(arm, latency, ids):
        c = CellResult(arm=arm, workload_identity="w", sessions=1, think_seconds=1.0)
        c.turns = [TurnResult(session=0, turn=0, submitted_at=0.0,
                              completed_at=latency, generated_ids=ids)]
        return c.to_json()["output_digest"]

    assert cell("djinn", 5.0, [1, 2, 3]) == cell("vllm", 1.0, [1, 2, 3]), (
        "the digest must compare outputs, not speed")
    assert cell("djinn", 1.0, [1, 2, 4]) != cell("vllm", 1.0, [1, 2, 3]), (
        "a different output must produce a different digest")


def test_an_errored_cell_has_no_output_digest():
    """Half a transcript is not an output to compare."""
    cell = CellResult(arm="a", workload_identity="w", sessions=1, think_seconds=1.0)
    cell.turns = [TurnResult(session=0, turn=0, submitted_at=0.0, completed_at=1.0,
                             generated_ids=[1], error="boom")]
    assert cell.to_json()["output_digest"] is None


def test_the_driver_starts_its_clock_before_the_wake():
    """Pin the ordering; the restore is the arm's work and must be timed."""
    import inspect

    from dormancy import driver

    source = inspect.getsource(driver.run_cell)
    dispatched = source.index("dispatched = clock.now()")
    wake = source.index('waker = getattr(arm, "wake", None)')
    assert dispatched < wake, (
        "the clock starts after the wake, so the declared arm's restore is "
        "excluded from its own latency")
    assert "submitted_at=item.at" in source, (
        "latency no longer runs from when the turn became due")


def test_the_dormancy_arm_and_the_v1_profile_are_mutually_exclusive():
    """Recorded as a fact, because it is a design decision and not an oversight.

    The review asks for the dormancy campaign to be demonstrated on the
    supported lifetime path. It currently cannot be: `_handle_signal_phase`
    refuses outright when DJINN_REQUEST_LIFETIME_V1 is set --
    "standalone phase protocols are outside the V1 profile" -- and IO_WAIT /
    COMPUTE signalling is the entire mechanism of arm C.

    So the two workstreams are exclusive by construction: declared dormancy
    runs on the legacy lifecycle route, and the V1 request/lease lifetime
    profile cannot host it without a design change that scoped phase protocols
    out on purpose. Anything claiming both at once is claiming something the
    server refuses to do.

    This test exists to fail loudly if that ever changes, so the claim can be
    revisited rather than silently inherited.
    """
    import inspect

    import djinn.server.server as server_module

    source = inspect.getsource(server_module.DjinnServer._handle_signal_phase)
    assert "request_lifetime_v1_enabled()" in source
    assert "outside the V1 profile" in source, (
        "signal_phase no longer refuses under V1 -- if phase protocols are now "
        "supported, the dormancy campaign can finally be run on the V1 path "
        "and this expectation needs rewriting rather than deleting")
