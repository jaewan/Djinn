import copy

import pytest

from grade import counts, verify_decision
from policy import Observation, admission
from study import ARMS, CAPS, PATTERNS, RULES, releases, schedule


@pytest.mark.parametrize("cap,live,ready,expected", [
    (860, True, False, "drain"), (860, True, True, "drain"),
    (1050, True, False, "hold"), (1050, True, True, "drain"),
    (860, False, False, "hold")])
def test_online_inputs(cap, live, ready, expected):
    observation = Observation(cap, live, ready)
    assert admission("online", observation) == expected
    assert admission("capacity", observation) == ("drain" if live and cap < 1000 else "hold")
    for rule in ("hold", "drain"):
        assert admission(rule, observation) == rule


def test_schedule_is_paired_and_counterbalanced():
    cases = schedule()
    first = [c[:-1] for c in cases if c[-1] == 1]
    second = [c[:-1] for c in cases if c[-1] == 2]
    assert second == first[::-1] and len(set(cases)) == 96
    for i in range(0, len(first), 2):
        assert first[i][:3] == first[i+1][:3]
        assert (first[i][3], first[i+1][3]) == ARMS
    assert len(first) == len(PATTERNS)*len(CAPS)*len(RULES)*len(ARMS)
    for block in (1, 2):
        assert releases("long_idle", block)["bob"] == releases("short_idle", block)["bob"] == 0


def test_deadline_denominator_includes_failed_tracks():
    cells = [dict(track_ms={"alice": 1500, "bob": None}, decision="hold", allocator_ooms=1,
                  process_peak_rss_mib=1),
             dict(track_ms={"alice": 1500.1, "bob": 1000}, decision="drain", allocator_ooms=0,
                  process_peak_rss_mib=2)]
    scores = counts(cells)
    assert scores["trials"] == 2 and scores["both_complete"] == 1
    assert scores["1500"] == dict(alice=1, bob=1, both=0)
    assert scores["2000"] == dict(alice=2, bob=1, both=1)


@pytest.mark.parametrize("change", ["future_hint", "changed_cap", "wrong_action", "late_decision", "wrong_prefix"])
def test_reject_impossible_decision(change):
    genuine = dict(rule="online", policy="hold", cap_mib=1050, releases_ms={"alice": 350, "bob": 0},
                   decision=dict(after_offers=0, at_ms=0.05, cap_mib=1050, alice_live=True,
                                 alice_ready=False, action="hold"),
                   offers=[dict(user="bob", operation="reload", start_ms=0.06, finish_ms=450.0)])
    verify_decision(genuine)
    data = copy.deepcopy(genuine)
    decision = data["decision"]
    if change == "future_hint":
        decision["alice_ready"] = True
    elif change == "changed_cap":
        decision["cap_mib"] = 860
    elif change == "wrong_action":
        data["policy"] = decision["action"] = "drain"
    elif change == "late_decision":
        decision["at_ms"] = 400
    else:
        decision["after_offers"] = 1
    with pytest.raises(AssertionError):
        verify_decision(data)
