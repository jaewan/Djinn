from dataclasses import replace
from itertools import permutations, product

import pytest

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


def test_reclaim_for_grants_matches_independent_capacity_enumeration():
    def fits(available, demand, growth, grants):
        return available >= demand and available - growth >= grants

    for free, demand, reclaim in product(range(1, 9), range(1, 9), (1, 3)):
        for grants, growth in product(range(free + 1), range(demand + 1)):
            cut = Cut(0, free, True, reclaim, reclaim, 2, 3, grants=grants)
            decode = Offer("decode", 0, 10, 3, demand, growth=growth)
            expected = ()
            if fits(free, demand, growth, grants):
                expected = ("decode",)
            elif fits(free + reclaim, demand, growth, grants):
                expected = ("release", "decode")
            assert choose(cut, [decode], joint=True).steps == expected
            assert optimum(cut, [decode]).on_time == int(bool(expected))


def test_protected_growth_on_idle_notice_and_release_authority():
    from experiments.sam_llama_placement.model_check import replay

    cut = Cut(0, 100, True, 30, 30, 2, 3, grants=90)
    decode = Offer("decode", 4, 7, 3, 90, growth=20)
    for joint in (False, True):
        upcoming = decode if joint else None
        assert choose(cut, [decode], joint=joint, notice=True,
                      upcoming_decode=upcoming).steps == ("release",)
        assert replay(cut, [decode], joint=joint, notice_ns=0) == 1
        assert replay(cut, [decode], joint=joint, notice_ns=None) == 0
        for blocked in (replace(cut, release_authorized=False), replace(cut, reclaimable=9)):
            assert not choose(blocked, [decode], joint=joint, notice=True,
                              upcoming_decode=upcoming).steps
            assert replay(blocked, [decode], joint=joint, notice_ns=0) == 0
    too_small = replace(cut, reclaimable=9)
    assert choose(too_small, [decode], joint=False, notice=True, deadline_notice=False).steps == ("release",)
    unavailable = replace(decode, authorized=False)
    assert not choose(cut, [unavailable], joint=False, notice=True).steps


def test_receipt_model_replays_initial_protected_bytes():
    from experiments.sam_llama_placement.model_check import compare

    mib = 1 << 20
    trial = dict(arm="djinn-joint", initial_memory={"driver_free": 100 * mib},
                 initial_grants_bytes=100 * mib, actions=[{"admission": {"margin_bytes": 0}}],
                 offer_duration_predictions={"edit": 3, "track": 3, "decode": 3, "release": 2, "restore": 3})
    config = dict(schema="sam-llama-placement/2", deadlines_ns={"edit": 3, "track": 3, "decode": 3},
                  release_bytes=30 * mib, execution_profile={"decode_workspace_bytes": 11 * mib})
    pattern = dict(llama_ns=0, sam_ns=0, notice_ns=None)
    protected = compare(trial, pattern, config)
    assert protected["online_on_time"] == protected["exhaustive_on_time"] == 0
    trial["initial_grants_bytes"] = 0
    roomy = compare(trial, pattern, config)
    assert roomy["online_on_time"] == roomy["exhaustive_on_time"] == 1
    del trial["initial_grants_bytes"]
    with pytest.raises(ValueError, match="initial grant"):
        compare(trial, pattern, config)


def test_spare_layout_replays_only_the_frozen_dispatch_prices():
    from experiments.sam_llama_placement.model_check import compare

    mib = 1 << 20
    config = dict(schema="sam-llama-placement/2", deadlines_ns=dict(edit=3, track=3, decode=3),
                  release_bytes=30 * mib, execution_profile=dict(decode_workspace_bytes=11 * mib,
                                                                llama_kv_layout="spare"))
    trial = dict(arm="native-joint", initial_memory=dict(driver_free=100 * mib), initial_grants_bytes=100 * mib,
                 actions=[dict(admission=dict(margin_bytes=0))], llama_kv_layout="spare",
                 offer_duration_predictions=dict(edit=3, track=3, decode=3, release=2, restore=3))
    pattern = dict(llama_ns=0, sam_ns=0, notice_ns=None)
    dense = 64 * mib + 128 * 1024
    for price, count in ((0, 1), (dense, 0)):
        score = compare(dict(trial, decode_kv_destination_bytes=price), pattern, config)
        assert score["online_on_time"] == score["exhaustive_on_time"] == count
    for invalid in (None, True, 0.0, 128 * 1024):
        with pytest.raises(ValueError, match="decode KV destination"):
            compare(dict(trial, decode_kv_destination_bytes=invalid), pattern, config)
    with pytest.raises(ValueError, match="layout"):
        compare(dict(trial, llama_kv_layout="dense"), pattern, config)
