import pytest

from experiments.sam_llama_placement.phase_oracle import TimedPhase, optimum


def test_announced_request_can_make_a_bounded_wait_worthwhile():
    sam = TimedPhase("sam", 60, deadline_ns=200)
    decode = TimedPhase("decode", 20, ready_ns=10, deadline_ns=50)
    assert optimum([sam, decode]) == (2, ("decode", "sam"))


def test_phase_dependencies_and_client_verification_are_counted():
    edit = TimedPhase("edit", 5)
    track = TimedPhase("track", 4, prerequisites=(("edit", 2),), deadline_ns=12, delivery_ns=2)
    assert optimum([track, edit]) == (0, ("edit", "track"))
    with pytest.raises(ValueError, match="cycle"):
        optimum([TimedPhase("bad", 1, prerequisites=(("bad", 0),))])
