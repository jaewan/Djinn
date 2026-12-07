"""Two real video sessions share a predictor and move their state independently."""

import json

from experiments.backing_actions.restart_probe import OPTIONS
from experiments.llama_phase_placement.qualify import GIB
from experiments.sam_llama_placement.campaign import Block, settle
from experiments.sam_llama_placement.qualify import ALICE_CORRECTION, BOB_INITIAL, check_sam_reply, configure


async def checked(trial, sid, attempt, op, revision, payload, reference):
    first = len(trial.hooks.logits)
    reply = await trial.sam.call(sid, attempt, op, revision, payload, yield_needed=lambda: False)
    assert reply["revision"] == revision + 1
    check_sam_reply(reply, reference)
    assert trial.hooks.logits[first:] == [row["logit_sha256"] for row in reference]
    return reply


async def witness(block, reference, *, park):
    async with block.trial("djinn", resident_session_limit=2, **OPTIONS) as trial:
        adapter = trial.sam
        alice = trial.sid
        bob = adapter.issue_session_id()
        assert (await adapter.call(bob, "bob-open", "open", 0, {"video": "bob"}))["status"] == "ok"
        try:
            await checked(trial, bob, "bob-edit", "edit", 0, BOB_INITIAL, [reference["bob"]["edit_1_preview"]])
            await checked(trial, alice, "alice-correction", "edit", 1, ALICE_CORRECTION,
                          [reference["alice"]["edit_2_preview"]])
            trial.revision = 2
            before = settle()
            scopes = [adapter.scope(sid) for sid in (alice, bob)]
            assert scopes[0] == scopes[1]
            try:
                await adapter.move(alice, 2, "release")
            except ValueError as error:
                assert str(error) == "shared predictor placement requires single-session mode"
            else:
                raise AssertionError("shared predictor placement was allowed with two live sessions")
            receipt = {}
            if park:
                await adapter.move_continuation(bob, 1, restore=False)
                parked = adapter.worker.resident.current(bob)
                assert parked.version == 1 and parked.tensors is None
                after = settle()
                receipt = {"cuda_backing_bytes": parked.cuda_bytes,
                           "allocated_return": before["allocated"] - after["allocated"],
                           "driver_return": after["driver_free"] - before["driver_free"]}
                assert receipt["allocated_return"] >= parked.cuda_bytes > 0
                assert adapter.placement().startswith("gpu:")
                assert (await adapter.call(bob, "parked-obs", "observe", 1, {}))["code"] == "continuation_parked"
            alice_answer = await checked(trial, alice, "alice-track", "track", 2, {"start_frame": 0},
                                         [reference["alice"][f"tracked_frame_{i}"] for i in range(2)])
            trial.revision = 3
            if park:
                await adapter.move_continuation(bob, 1, restore=True)
            bob_answer = await checked(trial, bob, "bob-track", "track", 1, {"start_frame": 0},
                                       [reference["bob"][f"tracked_frame_{i}"] for i in range(2)])
            assert adapter.worker.resident.current(alice).version == 3
            return {"alice": alice_answer, "bob": bob_answer, "scopes": scopes, "park": receipt}
        finally:
            if bob in adapter.worker.sessions:
                bob_revision = adapter.worker.resident.current(bob).version
                assert (await adapter.call(bob, "bob-close", "close", bob_revision, {}))["status"] == "ok"
            del adapter


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    reference = json.loads(args.sam_oracle.read_text())["old"]
    live = await witness(block, reference, park=False)
    restored = await witness(block, reference, park=True)
    assert live["alice"] == restored["alice"] and live["bob"] == restored["bob"]
    return {"predictor_shared": True, "both_exact": True,
            "scopes": restored["scopes"], "park": restored["park"],
            "video_shapes": {name: restored[name]["frames"][0]["shape"] for name in ("alice", "bob")}}
