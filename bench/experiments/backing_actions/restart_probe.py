"""Measure exact recovery in two independent A40 worker processes."""

from hashlib import sha256
from time import monotonic_ns

from djinn.server.completion_safe_launch import completion_cleanup_allowed, release_completed_error_frames
from experiments.backing_actions.restart_checkpoint import _plain_json, export_checkpoint, import_checkpoint
from experiments.llama_phase_placement.qualify import GIB
from experiments.sam_llama_placement.campaign import Block
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority
from experiments.sam_llama_placement.qualify import ALICE_CORRECTION, check_sam_reply, configure


OPTIONS = dict(llama=False, compact_host_staging=True, phased_sam=True, yield_track=True, resident_cache=True,
               yield_frame_features=True, frame_references=True, feature_cache_mode="resident",
               resident_mode="resident", direct_dispatch=True, structured_replies=True)


async def submit(trial, operation, attempt, payload):
    offset = len(trial.hooks.logits)
    reply = await trial.sam.call(trial.sid, attempt, operation, trial.revision, payload, yield_needed=lambda: False)
    assert reply["status"] == "ok" and reply["revision"] == trial.revision + 1, reply
    trial.revision = reply["revision"]
    return reply, trial.hooks.logits[offset:]


async def at_cut(trial):
    edit, _ = await submit(trial, "edit", "correction", ALICE_CORRECTION)
    check_sam_reply(edit, [trial.block.sam_ref["edit_2_preview"]])
    return await submit(trial, "track", "first-track", {"start_frame": 0})


async def export(args, block):
    async with block.trial("djinn", **OPTIONS) as trial:
        expected_at_cut = await at_cut(trial)
        expected_after_cut = await submit(trial, "track", "after-restart", {"start_frame": 0})
    async with block.trial("djinn", **OPTIONS) as trial:
        at_cut_answer = await at_cut(trial)
        assert at_cut_answer == expected_at_cut
        before = monotonic_ns()
        saved = await export_checkpoint(trial.sam, trial.sid, trial.revision, args.checkpoint)
        elapsed = monotonic_ns() - before
        return {"checkpoint": saved, "export_ns": elapsed, "source": trial.incarnation, "epoch": trial.sam.epoch,
                "last_reply_sha256": sha256(_plain_json(at_cut_answer[0])).hexdigest(),
                "next_reply_sha256": sha256(_plain_json(expected_after_cut[0])).hexdigest(),
                "next_logits": expected_after_cut[1]}


async def _reject_stale(trial, imported):
    adapter = trial.sam
    sid = trial.sid
    authority = Authority(trial.incarnation, sid, adapter.epoch, imported["revision"], "restart-stale-check")
    rejections = []

    async def validate():
        await adapter._validate_session(sid, imported["revision"], adapter.scope(sid))

    async def execute():
        for incarnation, epoch in ((imported["source"], adapter.epoch), (trial.incarnation, adapter.epoch - 1)):
            request = {"op": "track", "attempt": "stale", "session_id": sid, "session_epoch": epoch,
                       "base_revision": imported["revision"], "worker_incarnation": incarnation,
                       "payload": {"start_frame": 0}}
            request["payload_digest"] = sha256(_plain_json(request["payload"])).hexdigest()
            reply = await adapter.worker.dispatch(request, replay_only=True)
            rejections.append(reply["code"])
        return ActionResult()

    await adapter.owner.run(Action("sam_restart_stale_check", authority, validate, execute, adapter.placement))
    assert rejections == ["stale_worker", "stale_owner"]
    return rejections


async def restore(args, block):
    async with block.trial("djinn", seed_sam=False, **OPTIONS) as trial:
        original = len(trial.trace)
        wrong = "0" * 64 if args.checkpoint_sha256 != "0" * 64 else "1" * 64
        try:
            await import_checkpoint(trial.sam, trial.sid, args.checkpoint, wrong)
        except ValueError as error:
            assert str(error) == "resident restart checkpoint digest mismatch"
        else:
            raise AssertionError("wrong restart digest was accepted")
        assert not trial.sam.worker.sessions and len(trial.trace) == original
        before = monotonic_ns()
        try:
            info = await import_checkpoint(trial.sam, trial.sid, args.checkpoint, args.checkpoint_sha256)
        except Exception as error:
            if not completion_cleanup_allowed(error):
                raise
            release_completed_error_frames(error)
            raise ValueError(f"restart import failed: {error}") from None
        elapsed = monotonic_ns() - before
        trial.revision = info["revision"]
        assert not trial.hooks.logits
        refused = await _reject_stale(trial, info)
        answer, logits = await submit(trial, "track", "after-restart", {"start_frame": 0})
        return {"import": info, "restore_ns": elapsed, "destination": trial.incarnation,
                "wrong_digest_rejected_before_dispatch": True, "stale_requests": refused,
                "next_reply_sha256": sha256(_plain_json(answer)).hexdigest(), "next_logits": logits}


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    return await (export(args, block) if args.restart_action == "export" else restore(args, block))
