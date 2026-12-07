"""Measure a resident SAM and an exact 512→513 Llama turn in one fresh process."""

import argparse
import asyncio
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

import torch

from djinn.server.completion_safe_launch import quarantine_if_completion_unknown
from djinn.server.gpu_reservation import GpuReservationRejected
from djinn.server.multi_tenant.kv_session_manager import kv_seq_length
from experiments.llama_phase_placement.qualify import GIB
from experiments.sam_llama_placement.campaign import Block, settle
from experiments.sam_llama_placement.device_owner import Authority
from experiments.sam_llama_placement.kv_layout import dense_bytes
from experiments.sam_llama_placement.pressure import hold_prefix_copies, resume_sam
from experiments.sam_llama_placement.qualify import configure, memory


def backings(cache):
    # Keep numeric identities only. Pinning the old tensors would change the release being measured.
    result = {}
    for tensor in cache.key_cache + cache.value_cache:
        storage = tensor.untyped_storage()
        result[storage._cdata] = storage.nbytes()
    return result


async def measure_resident(trial, expected_digest, deadline_ns, layout):
    trial.resident_decode_only = True
    authority = asdict(Authority(trial.incarnation, "llama", 1, 1, "decode"))
    placement = trial.sam.placement()
    if not placement.startswith("gpu:") or trial.revision != 1:
        raise ValueError("resident probe requires the original live SAM revision")
    session = trial.llama.session
    if session.content_version != 1 or kv_seq_length(session.kv_cache) != 512:
        raise ValueError("resident probe requires the exact Llama prefix")
    destination = trial.llama.next_bytes
    if destination != (dense_bytes() if layout == "dense" else 0):
        raise ValueError("prepared KV layout did not yield the requested launch reservation")
    before = backings(session.kv_cache)
    initial = memory()
    trace_start = len(trial.trace)
    torch.cuda.reset_peak_memory_stats()
    origin = monotonic_ns()
    await trial.submit("decode", origin, 0)
    reply = (await trial.receipts())["decode"]
    final = memory()
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    after = backings(session.kv_cache)
    actions = trial.trace[trace_start:]
    if not actions or any(e["phase"] != "decode" or e["authority"] != authority for e in actions):
        raise ValueError("resident probe moved placement or dispatched different work")
    dispatches = [e for e in actions if e["event"] == "dispatch"]
    settles = [e for e in actions if e["event"] == "settled"]
    publishes = [e for e in actions if e["event"] == "publication"]
    if len(settles) != 1 or trial.sam.placement() != placement or trial.revision != 1:
        raise ValueError("resident probe lost its original SAM placement or unique decode settlement")
    settled = settles[0]
    admitted = settled["admission"]
    if admitted["destination_bytes"] != destination or admitted["current_workspace_bytes"] != trial.llama.workspace:
        raise ValueError("dispatch differs from the quoted decode demand")
    successful = reply["status"] == "ok"
    if successful:
        if (not settled["launched"] or settled["error"] is not None or len(dispatches) != 1
                or len(publishes) != 1 or publishes[0]["version"] != 2
                or not origin <= dispatches[0]["ns"] <= publishes[0]["ns"] <= settled["ns"] <= origin + reply["sent_ns"]
                or reply["revision"] != 2
                or reply["seq_length"] != 513 or reply["logits"] != [expected_digest] or session.content_version != 2):
            raise ValueError("resident decode lacks an exact published and verified result")
    else:
        refusal = reply.get("metrics", {})
        if (reply.get("code") != "RESOURCE_EXHAUSTED" or reply.get("reason") != "physical_hbm_reservation"
                or refusal.get("phase") != "decode" or settled["error"] != "GpuReservationRejected"
                or refusal["free_bytes"] >= refusal["required_bytes"] + refusal["safety_margin_bytes"]
                or settled["launched"] or dispatches or publishes or session.content_version != 1 or before != after):
            raise ValueError("unexpected failure during the resident decode")
    if not (0 <= reply["dispatched_ns"] <= reply["sent_ns"] <= reply["verification_enqueued_ns"]
            <= reply["verification_started_ns"] <= reply["verification_finished_ns"] == reply["received_ns"]):
        raise ValueError("invalid client timing in the resident probe")
    new_bytes = sum(nbytes for key, nbytes in after.items() if key not in before)
    if successful and new_bytes != destination:
        raise ValueError("observed KV backing allocation disagrees with the reservation")
    peak_growth = peak_allocated - initial["allocated"]
    peak_quote = destination + trial.llama.workspace
    return dict(clock_origin_ns=origin, deadline_ns=deadline_ns, receipt=reply, actions=actions,
                measured_peak_growth_bytes=peak_growth, quoted_peak_growth_bytes=peak_quote,
                within_decode_quote=peak_growth <= peak_quote,
                admitted=successful, on_time=successful and reply["received_ns"] <= deadline_ns,
                placement=placement, prefill_kv_bytes=sum(before.values()), published_kv_bytes=sum(after.values()),
                new_kv_backing_bytes=new_bytes, destination_bytes=destination, initial_memory=initial,
                settled_memory=final, peak_allocated=peak_allocated, peak_reserved=peak_reserved)


async def run(args):
    raw = args.manifest.read_bytes()
    config = json.loads(raw)
    if (args.cap not in config["caps"]
            or sha256(args.sam_oracle.read_bytes()).hexdigest() != config["baseline"]["sam_oracle_sha256"]
            or json.loads(args.llama_oracle.read_bytes())["oracle_sha256"] != config["baseline"]["llama_oracle_sha256"]
            or json.loads((args.inputs / "input_manifest.json").read_bytes()) != config["baseline"]["sam_assets"]):
        raise ValueError("resident probe differs from the frozen cap, inputs or isolated oracles")
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    profile = config["execution_profile"]
    workspace = profile["decode_workspace_bytes"]
    if type(workspace) is not int or workspace <= 0:
        raise ValueError("resident probe needs a calibrated workspace")
    options = {key: profile[key] for key in (
        "compact_host_staging", "phased_sam", "yield_track", "resident_cache", "yield_frame_features",
        "frame_references", "feature_cache_mode", "resident_mode", "direct_dispatch", "structured_replies")
        if key in profile}
    record = dict(arm=args.arm, kv_layout=args.kv_layout, cap_gib=args.cap, block=args.block,
                  prewarmed=args.prewarm, live_prefixes=args.prefixes, workspace_bytes=workspace,
                  manifest_sha256=sha256(raw).hexdigest())
    if args.prewarm:
        async with block.trial(args.arm, sam=False, workspace=workspace, kv_layout=args.kv_layout) as warm:
            auth = Authority(warm.incarnation, "llama", 1, 1, "decode")
            reply = (await warm.llama.decode(auth)).reply
            if reply["logit_sha256"] != block.llama_ref or reply["seq_length"] != 513:
                raise ValueError("isolated prewarming failed its decode oracle")
    stage = "setup"
    try:
        async with block.trial(args.arm, workspace=workspace, kv_layout=args.kv_layout, **options) as trial:
            trial.inline_decode_verification = profile.get("inline_decode_verification", False)
            stage = "retaining prefixes"
            retained, before, after = await hold_prefix_copies(trial, args.prefixes)
            stage = "resident decode"
            try:
                sample = await measure_resident(trial, block.llama_ref, config["deadlines_ns"]["decode"], args.kv_layout)
                if sample["peak_reserved"] > block.cap:
                    raise ValueError("resident decode exceeded the experiment cap")
                record.update(sample=sample, before_cohort=before, with_cohort=after)
            finally:
                if not quarantine_if_completion_unknown(retained):
                    retained.clear()
                    settle()
            stage = "recovery"
            if not sample["admitted"]:
                auth = Authority(trial.incarnation, "llama", 1, 1, "decode")
                reply = (await trial.llama.decode(auth)).reply
                if reply["logit_sha256"] != block.llama_ref or reply["seq_length"] != 513:
                    raise ValueError("recovery after a resident refusal failed its oracle")
            await resume_sam(block, trial, restore=False)
    except GpuReservationRejected as error:
        if stage not in ("setup", "retaining prefixes"):
            raise
        return dict(record, status="setup_refused", stage=stage, refusal=error.response())
    return dict(record, status="complete", exact_sam_resume=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--arm", choices=("djinn", "native"), required=True)
    parser.add_argument("--kv-layout", choices=("dense", "spare"), required=True)
    parser.add_argument("--prewarm", action="store_true")
    parser.add_argument("--prefixes", type=int, default=11)
    for flag in ("manifest", "inputs", "sam-oracle", "llama-oracle", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.prefixes <= 0 or args.block < 0:
        parser.error("the prefix count must be positive and the block index nonnegative")
    if args.output.exists():
        parser.error("output already exists")
    result = asyncio.run(run(args))
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
