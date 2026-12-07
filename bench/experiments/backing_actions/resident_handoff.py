"""Qualify exact resident rollback, local predictor retirement, and resumed SAM."""

from time import monotonic_ns

from djinn.backend.runtime.host_memory import HostMemoryRejected
from experiments.llama_phase_placement.qualify import GIB, MIB
from experiments.sam_llama_placement.campaign import Block, settle
from experiments.sam_llama_placement.qualify import ALICE_CORRECTION, check_sam_reply, configure


async def mutation(trial, name, attempt, revision, payload, *, replay=False):
    return await trial.sam.call(trial.sid, attempt, name, revision, payload, replay=replay,
                                yield_needed=lambda: False)


async def relocate(trial):
    sid, revision = trial.sid, trial.revision
    before = settle()
    started = monotonic_ns()
    await trial.sam.move(sid, revision, "release")
    released = settle()
    cold = trial.sam.worker.resident.current(sid)
    assert cold.version == revision and cold.tensors is None and cold.checkpoint is not None
    assert trial.sam.placement() == "host"
    released_at = monotonic_ns()
    await trial.sam.move(sid, revision, "restore")
    assert trial.sam.placement().startswith("gpu:")
    restored = trial.sam.worker.resident.current(sid)
    assert restored.version == revision and restored.tensors is not None
    if trial.sam.worker.resident_mode == "checkpoint":
        assert cold.checkpoint_lease is restored.checkpoint_lease
    else:
        assert restored.checkpoint is None
    result = {"version": revision, "cuda_backing_bytes": restored.cuda_bytes,
              "allocated_return": before["allocated"] - released["allocated"],
              "driver_return": released["driver_free"] - before["driver_free"],
              "release_ns": released_at - started, "restore_ns": monotonic_ns() - released_at}
    assert result["allocated_return"] >= restored.cuda_bytes and result["driver_return"] > 0
    return result


async def qualify(trial, *, move):
    from harness_support import InjectedFault

    expected = trial.block.sam_ref
    sid = trial.sid
    snapshot = trial.sam.worker.resident.current(sid)
    point = trial.hooks.point

    def abort(stage):
        if stage == "candidate":
            raise InjectedFault("injected failure after computing resident candidate")
        return point(stage)

    trial.hooks.point = abort
    try:
        refusal = await mutation(trial, "edit", "edit-qualified", 1, ALICE_CORRECTION)
    finally:
        trial.hooks.point = point
    assert refusal["code"] == "execution_aborted"
    assert trial.sam.worker.resident.current(sid) is snapshot
    del snapshot
    logit_start = len(trial.hooks.logits)
    edit = await mutation(trial, "edit", "edit-qualified", 1, ALICE_CORRECTION)
    check_sam_reply(edit, [expected["edit_2_preview"]])
    assert trial.hooks.logits[logit_start:] == [expected["edit_2_preview"]["logit_sha256"]]
    trial.revision = 2
    saved = dict(edit)
    edit["mask_b64"] = "caller mutation"
    assert (await mutation(trial, "edit", "edit-qualified", 1, ALICE_CORRECTION, replay=True)) == saved
    assert len(trial.hooks.logits) == logit_start + 1
    movement = []
    quota_refused = False
    if move:
        if trial.sam.worker.resident_mode == "resident":
            host = trial.block.host
            graph = trial.sam.worker.resident.current(sid)
            with host.reserve("qualification", "force_checkpoint_quota_refusal",
                              host.limit_bytes - host.snapshot()["reserved_bytes"]):
                try:
                    await trial.sam.move(sid, trial.revision, "release")
                except HostMemoryRejected:
                    quota_refused = True
            assert quota_refused and trial.sam.worker.resident.current(sid) is graph
            assert trial.sam.placement().startswith("gpu:")
            del graph
        movement.append(await relocate(trial))
    first = len(trial.hooks.logits)
    answer = await mutation(trial, "track", "track-qualified", 2, {"start_frame": 0})
    refs = [expected[f"tracked_frame_{frame}"] for frame in range(2)]
    check_sam_reply(answer, refs)
    logits = trial.hooks.logits[first:]
    assert logits == [ref["logit_sha256"] for ref in refs]
    trial.revision = 3
    final = trial.sam.worker.resident.current(sid)
    assert final.version == 3
    assert (final.checkpoint is not None) == (trial.sam.worker.resident_mode == "checkpoint")
    del final
    if move:
        movement.append(await relocate(trial))
    first = len(trial.hooks.logits)
    next_answer = await mutation(trial, "track", "track-after-second-cut", 3, {"start_frame": 0})
    assert next_answer["status"] == "ok" and next_answer["revision"] == 4
    next_logits = trial.hooks.logits[first:]
    assert len(next_logits) == 2
    trial.revision = 4
    return {"track": answer, "logits": logits, "next_track": next_answer, "next_logits": next_logits,
            "movement": movement, "quota_refused": quota_refused,
            "publications": trial.hooks.resident_publications, "failed_candidate": refusal["code"]}


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    results = {}
    for mode in ("resident", "checkpoint"):
        for move in (False, True):
            async with block.trial("djinn", llama=False, workspace=11 * MIB, compact_host_staging=True,
                                   phased_sam=True, yield_track=True, resident_cache=True,
                                   yield_frame_features=True, frame_references=True, feature_cache_mode="resident",
                                   resident_mode=mode, direct_dispatch=True, structured_replies=True) as trial:
                results[f"{mode}-{int(move)}"] = await qualify(trial, move=move)
        assert results[f"{mode}-0"]["track"] == results[f"{mode}-1"]["track"]
        assert results[f"{mode}-0"]["logits"] == results[f"{mode}-1"]["logits"]
        assert results[f"{mode}-0"]["next_track"] == results[f"{mode}-1"]["next_track"]
        assert results[f"{mode}-0"]["next_logits"] == results[f"{mode}-1"]["next_logits"]
    return results
