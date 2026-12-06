from dataclasses import replace
from itertools import permutations

from experiments.sam_llama_placement.policy import Cut, Offer, choose, optimum, simulate


def test_joint_choice_and_notice_match_finite_exhaustive_oracle():
    cut = Cut(0, 6, True, 5, 5, 2, 2)
    edit = Offer("edit", 0, 9, 3, 3)
    track = Offer("track", 0, 12, 3, 3, requires=frozenset({"edit"}))
    decode = Offer("decode", 0, 4, 2, 9, growth=1)
    offers = (edit, decode, track)
    all_plans = [simulate(cut, order) for order in permutations(offers)]
    selected = choose(cut, offers, joint=True)
    assert selected.steps == ("release", "decode", "restore", "edit", "track")
    assert selected.on_time == optimum(cut, offers).on_time == max(plan.on_time for plan in all_plans)
    assert choose(cut, offers, joint=False).steps[:2] == ("release", "decode")

    future = replace(decode, ready_ns=4, deadline_ns=6)
    assert not choose(cut, (), joint=True, upcoming_decode=future).steps
    assert choose(cut, (), joint=True, notice=True, upcoming_decode=future).steps == ("release",)
    assert not choose(cut, (), joint=True, notice=True, upcoming_decode=replace(future, authorized=False)).steps
    assert not choose(replace(cut, reclaimable=0), (), joint=True, notice=True, upcoming_decode=future).steps
    assert not choose(replace(cut, release_authorized=False), (), joint=True,
                      notice=True, upcoming_decode=future).steps
    assert not choose(replace(cut, free=20), (), joint=True, notice=True, upcoming_decode=future).steps
    too_slow = replace(cut, release_ns=20)
    assert not choose(too_slow, (), joint=True, notice=True, upcoming_decode=future).steps
    assert choose(too_slow, (), joint=True, notice=True, upcoming_decode=future,
                  deadline_notice=False).steps == ("release",)
    late = choose(replace(cut, now_ns=5), (future,), joint=True, notice=True, upcoming_decode=future)
    assert late.steps == ("release", "decode") and late.on_time == 0


def test_early_sam_return_can_make_speculative_release_suboptimal():
    cut = Cut(0, 6, True, 5, 5, 2, 4)
    edit = Offer("edit", 2, 5, 2, 3)
    decode = Offer("decode", 7, 13, 2, 9)
    assert choose(cut, (), joint=True, notice=True, upcoming_decode=decode).steps == ("release",)
    absent = replace(cut, now_ns=2, resident=False, free=11)
    assert choose(absent, (edit,), joint=True).steps == ("restore", "edit")
    assert choose(absent, (edit,), joint=True).on_time == 0
    assert optimum(cut, (edit, decode), notice_ns=0).on_time == 2
    assert not choose(replace(absent, grants=7), (edit,), joint=True).steps


def test_expired_offers_are_late_and_oldest_feasible_gets_priority():
    cut = Cut(10, 20, True, 5, 5, 2, 2)
    old = Offer("edit", 0, 10, 8, 3)
    newer = Offer("decode", 9, 14, 1, 4)
    assert choose(cut, (old, newer), joint=True).steps == ("edit", "decode")
    assert choose(cut, (old, newer), joint=True).on_time == 0
    assert choose(cut, (replace(old, authorized=False), newer), joint=True).steps == ("decode",)
