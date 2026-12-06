from copy import deepcopy

import pytest

from experiments.sam_llama_placement.grade import check_actions, grade_trial


def publication(phase, attempt, revision):
    authority = {"incarnation": "one", "session": "llama" if phase == "decode" else "1",
                 "epoch": 1, "version": revision - 1,
                 "attempt": attempt}
    return [
        {"event": "dispatch", "phase": phase, "authority": authority},
        {"event": "publication", "phase": phase, "authority": authority, "version": revision},
        {"event": "settled", "phase": phase, "authority": authority, "launched": True, "released_bytes": 0,
         "memory": {"allocated": 5, "flush_ns": 0}},
    ]


def case():
    actions = []
    receipts = {}
    commits = []
    for name, revision, hashes in (("edit", 2, ["correct"]), ("track", 3, ["frame0", "frame1"]),
                                    ("decode", 2, ["next"])):
        actions.extend(publication(name if name == "decode" else f"sam_{name}", name, revision))
        receipt = receipts[name] = {
            "offer": name, "status": "ok", "revision": revision, "logits": hashes,
            "offered_ns": 0, "dispatched_ns": 1, "sent_ns": 2, "received_ns": 3,
        }
        if name == "decode":
            receipt["seq_length"] = 513
        else:
            receipt["masks"] = hashes.copy()
            commits.append({"attempt": name, "revision": revision})
    trial = dict(offers=receipts, commits=commits, actions=actions, initial_memory={"allocated": 5},
                 moves=[], staging_bytes=0, staging_cpu_ns=0, peak_allocated=5, peak_reserved=5, model_optimum=3)
    refs = {key: {"logit_sha256": value, "mask_sha256": value}
            for key, value in (("edit_2_preview", "correct"), ("tracked_frame_0", "frame0"),
                               ("tracked_frame_1", "frame1"))}
    pattern = {"llama_ns": 0, "sam_ns": 0}
    config = {"deadlines_ns": {name: 4 for name in receipts}}
    return trial, pattern, config, refs


def test_grader_counts_only_on_time_exact_offers():
    trial, pattern, config, refs = case()
    assert grade_trial(trial, pattern, config, refs, "next", 1)["joint"]
    for name, field, altered in (("decode", "logits", ["wrong"]),
                                  ("track", "masks", ["replacement", "frame1"]),
                                  ("edit", "received_ns", 5),
                                  ("decode", "status", "missing")):
        bad = deepcopy(trial)
        bad["offers"][name][field] = altered
        assert not grade_trial(bad, pattern, config, refs, "next", 1)["joint"]
    del trial["offers"]["track"]
    with pytest.raises(ValueError, match="missing or extra offered"):
        grade_trial(trial, pattern, config, refs, "next", 1)


def test_grader_rejects_duplicate_commits_and_early_release_credit():
    trial, pattern, config, refs = case()
    trial["commits"].append(trial["commits"][0])
    with pytest.raises(ValueError, match="duplicate"):
        grade_trial(trial, pattern, config, refs, "next", 1)
    events = publication("sam_release", "release", 2)
    del events[1]
    events[-1].update(released_bytes=3, placement="draining", error=None)
    events[-1]["memory"]["allocated"] = 2
    with pytest.raises(ValueError, match="premature"):
        check_actions(events, initial_allocated=5)
    events[-1]["placement"] = "host"
    assert not check_actions(events, initial_allocated=5)
    for event in events:
        event["phase"] = "sam_park_frames"
    with pytest.raises(ValueError, match="premature"):
        check_actions(events, initial_allocated=5, allow_frame_park=True)
    events[-1]["placement"] = "gpu:original"
    with pytest.raises(ValueError, match="premature"):
        check_actions(events, initial_allocated=5)
    assert not check_actions(events, initial_allocated=5, allow_frame_park=True)
    events[-1]["released_bytes"] = 4
    with pytest.raises(ValueError, match="premature"):
        check_actions(events, initial_allocated=5, allow_frame_park=True)
    repeated = publication("edit", "one", 2) * 2
    with pytest.raises(ValueError, match="duplicate"):
        check_actions(repeated)


def test_grader_rejects_a_self_consistent_publication_from_the_wrong_owner():
    trial, pattern, config, refs = case()
    for event in trial["actions"]:
        if event["phase"] == "sam_track":
            event["authority"].update(session="other-session", epoch=99, version=-7)
    with pytest.raises(ValueError, match="does not match the offer's authority"):
        grade_trial(trial, pattern, config, refs, "next", 1)


def test_host_publication_requires_final_fenced_device_phase():
    dispatch, publish, settled = publication("sam_track", "track", 3)
    publish["event"] = "host_publication"
    settled["error"] = None
    with pytest.raises(ValueError, match="without successful device settlement"):
        check_actions([dispatch, settled, publish], allow_host_publication=True)
    final = dict(settled, host_commit_ready=True)
    events = [dispatch, settled, dispatch, final, *publication("decode", "decode", 2), publish]
    assert len(check_actions(events, allow_host_publication=True)) == 2
    with pytest.raises(ValueError, match="without successful device settlement"):
        check_actions(events)
    with pytest.raises(ValueError, match="duplicate publication"):
        check_actions(events + [publish], allow_host_publication=True)
