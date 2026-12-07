"""Qualify physical contention using independently backed live Llama prefixes."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic_ns

import torch

from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.llama_phase_placement.qualify import GIB, MIB
from experiments.sam_llama_placement.campaign import Block, settle
from experiments.sam_llama_placement.device_owner import Authority, Phase, PhaseProgress
from experiments.sam_llama_placement.qualify import ALICE_CORRECTION, check_sam_reply, configure, memory
from backbone_cache import FEATURE_CACHE_MODES
from frame_references import FRAME_BYTES


async def hold_prefix_copies(trial, count):
    prefix = trial.llama.session.kv_cache
    source = prefix.to_legacy_cache()
    one_prefix = sum(tensor.nbytes for layer in source for tensor in layer)
    assert one_prefix == 64 * MIB and prefix.get_seq_length() == 512
    authority = Authority(trial.incarnation, "prefix-cohort", 1, 0, "retain")
    operation = trial.owner.operation(authority, "cuda:0")

    async def validate():
        if trial.llama.session.content_version != 1 or trial.llama.session.kv_cache is not prefix:
            raise RuntimeError("prefix source changed before copying")

    @torch.no_grad()
    def copy():
        copies = [tuple(tuple(tensor.clone() for tensor in layer) for layer in source) for _ in range(count)]
        return PhaseProgress(True, copies)

    before = memory()
    try:
        result = await operation.run(
            Phase("retain_prefixes", validate, lambda: "gpu", 0, growth=count * one_prefix), copy)
        retained = result.value
    finally:
        operation.close()
    after = memory()
    assert after["allocated"] - before["allocated"] == one_prefix * count
    return retained, before, after


async def resume_sam(block, trial, *, restore=True):
    if restore:
        await trial.move("restore")
    edit = await trial.sam.call(trial.sid, "edit", "edit", 1, ALICE_CORRECTION)
    if edit["status"] == "ok":
        trial.revision = edit["revision"]
    check_sam_reply(edit, [block.sam_ref["edit_2_preview"]])
    track = await trial.sam.call(trial.sid, "track", "track", 2, {"start_frame": 0})
    if track["status"] == "ok":
        trial.revision = track["revision"]
    track_refs = [block.sam_ref[f"tracked_frame_{i}"] for i in range(2)]
    check_sam_reply(track, track_refs)
    assert trial.hooks.logits[-3:] == [
        row["logit_sha256"] for row in (block.sam_ref["edit_2_preview"], *track_refs)]
    assert trial.llama.session.content_version == 2 and track["revision"] == 3
    assert torch.cuda.max_memory_reserved() <= block.cap
    assert await trial.sam.call(trial.sid, "track", "track", 2, {"start_frame": 0}, replay=True) == track


async def qualify_arm(block, arm, count, *, frame_references=False, feature_cache_mode="inline"):
    async with block.trial(arm, workspace=11 * MIB, compact_host_staging=True,
                           phased_sam=True, yield_track=True, frame_references=frame_references,
                           feature_cache_mode=feature_cache_mode) as trial:
        uses_frames = arm == "djinn" and frame_references
        retained, before, during = await hold_prefix_copies(trial, count)
        begin = monotonic_ns()
        authority = Authority(trial.incarnation, "llama", 1, 1, "decode")
        try:
            try:
                await trial.llama.decode(authority)
            except GpuReservationRejected as error:
                refusal = error.response()
            else:
                raise AssertionError("the resident control fit under the selected live pressure")

            first = trial.trace[-1]
            assert first["phase"] == "decode" and not first["launched"]
            released = await trial.move("release")
            assert released > 0 and trial.sam.placement() == "host"
            parked_frames = trial.sam.worker.frames.parked_bytes(trial.sid) if uses_frames else 0
            if uses_frames:
                assert parked_frames == FRAME_BYTES
            decoded = (await trial.llama.decode(authority)).reply
            second = trial.trace[-1]
            assert second["launched"] and first["authority"] == second["authority"]
            a, b = first["admission"], second["admission"]
            assert a["demand_bytes"] == b["demand_bytes"] and a["current_workspace_bytes"] == 11 * MIB
            assert a["destination_bytes"] == b["destination_bytes"] == 64 * MIB + 128 * 1024
            assert decoded["logit_sha256"] == block.llama_ref and decoded["seq_length"] == 513
            assert len(retained) == count
        finally:
            retained.clear()
            settled_departure = settle()
        await resume_sam(block, trial)
        if uses_frames:
            assert trial.sam.worker.frames.parked_bytes(trial.sid) == 0
        return dict(arm=arm, count=count, before=before, during=during, refusal=refusal,
                    refusal_admission=a, released_bytes=released, admitted=b, decoded=decoded,
                    after_departure=settled_departure, exact_sam=True, parked_frame_bytes=parked_frames,
                    wall_ns=monotonic_ns() - begin, actions=trial.trace.copy())


async def time_pressure_arm(block, arm, count, *, advance, frame_references=False, feature_cache_mode="inline"):
    async with block.trial(arm, workspace=11 * MIB, compact_host_staging=True,
                           phased_sam=True, yield_track=True, frame_references=frame_references,
                           feature_cache_mode=feature_cache_mode) as trial:
        retained, _, _ = await hold_prefix_copies(trial, count)
        authority = Authority(trial.incarnation, "llama", 1, 1, "decode")
        offer_at = monotonic_ns() + 343_000_000
        try:
            if advance:
                assert await trial.move("release") > 0
            await asyncio.sleep(max(0, offer_at - monotonic_ns()) / 1e9)
            if not advance:
                assert await trial.move("release") > 0
            decoded = (await trial.llama.decode(authority)).reply
            assert decoded["logit_sha256"] == block.llama_ref and decoded["seq_length"] == 513
            latency = monotonic_ns() - offer_at
            assert len(retained) == count
        finally:
            retained.clear()
            settle()
        await resume_sam(block, trial)
        return dict(arm=arm, advance=advance, notice_lead_ns=343_000_000, decode_deadline_ns=78_000_000,
                    decode_verified_latency_ns=latency, decode_on_time=latency <= 78_000_000,
                    exact_sam=True, actions=trial.trace.copy())


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    if args.compare_release_timing:
        cases = []
        for arm, advances in (("native", (False, True)), ("djinn", (True, False))):
            for advance in advances:
                cases.append(await time_pressure_arm(
                    block, arm, args.prefixes, advance=advance, frame_references=args.frame_references,
                    feature_cache_mode=args.feature_cache_mode))
        return {"cap_gib": args.cap, "prefixes": args.prefixes, "frame_references": args.frame_references, "cases": cases}
    return {"cap_gib": args.cap, "workspace_bytes": 11 * MIB,
            "frame_references": args.frame_references, "cases": [
                await qualify_arm(block, arm, args.prefixes, frame_references=args.frame_references,
                                  feature_cache_mode=args.feature_cache_mode)
                for arm in ("native", "djinn")]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, default=16.5)
    parser.add_argument("--prefixes", type=int, default=11)
    parser.add_argument("--compare-release-timing", action="store_true")
    parser.add_argument("--frame-references", action="store_true")
    parser.add_argument("--feature-cache-mode", choices=FEATURE_CACHE_MODES, default="inline")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--sam-oracle", type=Path, required=True)
    parser.add_argument("--llama-oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prefixes <= 0:
        parser.error("at least one independently backed prefix is required")
    with args.output.open("x") as output:
        json.dump(asyncio.run(run(args)), output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
