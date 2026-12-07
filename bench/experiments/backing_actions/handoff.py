"""Resubmit exactly the same refused decode after a real gallery move."""

import asyncio
import json

from djinn.server.completion_safe_launch import completion_cleanup_allowed
from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.backing_actions.contract import Placement
from experiments.backing_actions.gallery import Gallery, gallery_inputs, load_encoder
from experiments.backing_actions.study import PrefixCohort, QUERIES, build_prefixes, cohort_tokens, parse_args
from experiments.llama_phase_placement.qualify import GIB, MIB
from experiments.sam_llama_placement.campaign import Block, settle
from experiments.sam_llama_placement.device_owner import Authority
from experiments.sam_llama_placement.qualify import configure, memory


class RetainedDecodeFits(AssertionError):
    def __init__(self, adapter, destination, before, margin):
        super().__init__("retained-state decode admitted at the tight cut")
        self.adapter = adapter
        self.destination = destination
        self.before = before
        self.margin = margin


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    config = json.loads(args.manifest.read_text())
    inputs, _ = gallery_inputs(args.gallery, config["gallery_frames"])
    encoder = load_encoder(args.weights)
    block = Block(args)
    prefixes = build_prefixes(block.model, cohort_tokens(args), config["prefix_tokens"])
    settle()
    result = {}
    for adapter in ("djinn", "native"):
        for destination in ("cpu", "absent"):
            async with block.trial(adapter, workspace=11 * MIB, compact_host_staging=True, phased_sam=True,
                                   yield_track=True, resident_cache=True, yield_frame_features=True,
                                   frame_references=True, feature_cache_mode="resident") as trial:
                costs = {k: v * 1_000_000 for k, v in config["gallery_move_ms"].items()}
                gallery = Gallery(encoder, inputs, trial.owner, block.host, costs, native=adapter == "native")
                cohort = PrefixCohort(trial, prefixes)
                try:
                    await gallery.seed()
                    await cohort.fill(len(prefixes))
                    for name, session, region, exemplar in QUERIES[:2]:
                        await gallery.offer(session, 0, name, region, exemplar)
                    before = memory()
                    authority = Authority(trial.incarnation, "llama", 1, 1, "decode")
                    offset = len(trial.trace)
                    try:
                        await trial.llama.decode(authority)
                    except GpuReservationRejected as error:
                        refused = {field: getattr(error, field) for field in
                                   ("phase", "reason", "free_bytes", "safety_margin_bytes", "required_bytes")}
                    else:
                        raise RetainedDecodeFits(adapter, destination, before,
                                                 trial.owner.controller.safety_margin_bytes)
                    attempt = trial.trace[offset:]
                    assert refused["phase"] == "decode" and not any(row["event"] == "dispatch" for row in attempt)
                    placement = Placement(memory, lambda: block.host.limit_bytes - block.host.snapshot()["reserved_bytes"])
                    placement.enroll(gallery)
                    move = next(move for move in gallery.moves() if move.destination == destination)
                    receipt = await placement.apply(move)
                    assert receipt["driver_delta"] > 0 and receipt["allocated_delta"] == gallery.bytes
                    admitted = (await trial.llama.decode(authority)).reply
                    assert (admitted["logit_sha256"], admitted["seq_length"], admitted["revision"]) == (block.llama_ref, 513, 2)
                    await cohort.depart()
                    await placement.apply(next(move for move in gallery.moves() if move.destination == "gpu"))
                    name, session, region, exemplar = QUERIES[2]
                    feedback = await gallery.offer(session, 0, name, region, exemplar)
                    assert {key: feedback[key] for key in ("sha256", "top")} == config["gallery_oracle"][name]
                    assert [row["version"] for row in trial.trace[offset:] if row["event"] == "publication"
                            and row["authority"]["attempt"] == "decode"] == [2]
                    result[adapter + "-" + destination] = dict(
                        before=before, refused=refused, move=receipt, admitted=admitted, feedback=feedback,
                        trace=trial.trace[offset:])
                finally:
                    if completion_cleanup_allowed():
                        await cohort.depart()
                        gallery.close()
    return result


if __name__ == "__main__":
    args = parse_args()
    with args.output.open("x") as stream:
        json.dump(asyncio.run(run(args)), stream, indent=2)
        stream.write("\n")
