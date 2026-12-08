"""Run three model adapters under the backing-action queue on the calibrated GPU."""

import argparse
import asyncio
import base64
from contextlib import AsyncExitStack, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch
from transformers import AutoTokenizer, DynamicCache

from djinn.server.completion_safe_launch import completion_cleanup_allowed
from djinn.server.gpu_reservation import GpuReservationRejected

from experiments.backing_actions.contract import Backing, Move, Placement, StaleBacking
from experiments.backing_actions.gallery import BATCH, Gallery, digest, gallery_inputs, load_encoder
from experiments.backing_actions.queue import Offer, Queue
from experiments.llama_phase_placement.qualify import GIB, MIB, SNAPSHOT
from experiments.sam_llama_placement.campaign import ARMS, ORDERS, Block, settle
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority
from experiments.sam_llama_placement.qualify import ALICE_CORRECTION, SAM_RESTORE_HOST, SAM_WORKSPACE, configure, memory

UTILITY_ARMS = ("djinn-utility", "native-joint", "djinn-joint", "native-utility")


class SamBacking:
    key = "sam.predictor"

    def __init__(self, trial):
        self.trial = trial

    def backing(self):
        trial = self.trial
        scope = trial.sam.scope(trial.sid)
        placement = trial.sam.placement()
        return Backing(self.key, (trial.incarnation, scope, trial.revision),
                       "gpu" if placement.startswith("gpu:") else placement, 286 * MIB, 1)

    def moves(self):
        source = self.backing()
        if source.placement == "gpu":
            return (Move(source, "host", 155_000_000, 737_000_000, 0, SAM_RESTORE_HOST,
                         lambda: self.move(source, "release")),)
        if source.placement in ("host", "partial-snapshot"):
            return (Move(source, "gpu", 737_000_000, 0, self.trial.sam.restore_demand(), 0,
                         lambda: self.move(source, "restore")),)
        return ()

    async def move(self, source, action):
        if source != self.backing():
            raise StaleBacking("SAM version changed before the placement action")
        await self.trial.sam.move(self.trial.sid, self.trial.revision, action)


class PrefixCohort:
    """Independently backed copies of exact model-produced KV."""

    def __init__(self, trial, prefixes):
        self.trial, self.prefixes = trial, prefixes
        self.caches = []

    async def fill(self, count):
        for index, prefix in enumerate(self.prefixes[:count]):
            size = sum(tensor.nbytes for layer in prefix for tensor in layer)
            authority = Authority(self.trial.incarnation, f"background-{index}", 1, 0, "prefill")

            async def validate():
                if len(self.caches) != index:
                    raise RuntimeError("background prefix changed")

            @torch.inference_mode()
            def launch():
                return tuple(tuple(tensor.cuda() for tensor in layer) for layer in prefix)

            async def execute():
                value = await self.trial.owner.fence(launch, torch.device("cuda:0"))
                self.caches.append(value)
                return ActionResult()

            await self.trial.owner.run(Action("background_prefill", authority, validate, execute, lambda: "gpu",
                                              growth=size))

    async def depart(self):
        self.caches.clear()
        settle()


def cohort_tokens(args):
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    words = args.corpus.read_text().split()
    return [tokenizer(" ".join(words[start:start+850]), return_tensors="pt",
                      truncation=True, max_length=512)["input_ids"] for start in range(0, 1320, 90)]


@torch.inference_mode()
def build_prefixes(model, tokens, lengths):
    result = []
    for token, length in zip(tokens, lengths):
        cache = model.model(input_ids=token[:, :length].cuda(), past_key_values=DynamicCache(),
                            use_cache=True, return_dict=True).past_key_values
        assert cache.get_seq_length() == length
        exact = tuple(tuple(tensor.cpu() for tensor in layer) for layer in cache.to_legacy_cache())
        assert sum(tensor.nbytes for layer in exact for tensor in layer) == length * 128 * 1024
        result.append(exact)
    return result


QUERIES = (
    ("gallery-a", "reader-a", (7, 12, 31), None),
    ("gallery-b", "reader-b", (13, 10, 26), None),
    ("gallery-feedback", "reader-a", (8, 15, 23), 5),
    ("gallery-refined", "reader-a", (3, 10, 33), None),
)


@torch.inference_mode()
def gallery_oracle(encoder, inputs):
    """Compute reference outputs in isolation using ordinary eager tensors."""
    center = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    scale = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    reference = torch.cat([encoder((batch.to(device="cuda", dtype=torch.float32).div(255) - center) / scale)
                           for batch in inputs.split(BATCH)])
    prior, result = {}, {}
    for key, sid, (y, x, width), exemplar in QUERIES:
        pooled = reference[:, :, y:y+width, x:x+width].mean((-1, -2))
        preference = prior.setdefault(sid, torch.zeros(128, device="cuda"))
        if exemplar is not None:
            preference = preference + pooled[exemplar]
            prior[sid] = preference
        rank = ((pooled - (preference + pooled[0])) ** 2).mean(dim=1)
        result[key] = (digest(rank), rank.argsort(stable=True)[:5].cpu().tolist())
    return result


def make_offers(trial, gallery, frame, config, pattern, *, coalesce=False, track_workspace=SAM_WORKSPACE):
    async def sam_edit():
        offset = len(trial.hooks.logits)
        result = await trial.sam.call(trial.sid, "edit", "edit", trial.revision, ALICE_CORRECTION)
        if result["status"] == "ok":
            trial.revision = result["revision"]
        return dict(result, logit_hashes=trial.hooks.logits[offset:])

    async def sam_track():
        offset = len(trial.hooks.logits)
        result = await trial.sam.call(trial.sid, "track", "track", trial.revision, {"start_frame": 0},
                                      yield_needed=(lambda: False) if coalesce else None)
        if result["status"] == "ok":
            trial.revision = result["revision"]
        return dict(result, logit_hashes=trial.hooks.logits[offset:])

    async def llama():
        authority = Authority(trial.incarnation, "llama", 1, 1, "decode")
        return (await trial.llama.decode(authority)).reply

    def offer(name, demand, needs, after, run):
        ready = pattern["arrivals_ms"][name] * 1_000_000
        notice = pattern.get("notices_ms", {}).get(name)
        if name == "decode":
            notice = pattern.get("decode_notice_ms", notice)
        return Offer(name, ready, ready + config["deadline_ms"][name] * 1_000_000,
                     config["estimate_ms"][name] * 1_000_000, demand, frozenset(needs), run,
                     frozenset(after), notice * 1_000_000 if notice is not None else None,
                     yieldable=name == "track")

    def sam_demand(workspace):
        if getattr(trial.sam.worker, "resident", None) is None:
            return workspace
        return lambda: (workspace + trial.sam.worker.resident.current(trial.sid).cuda_bytes
                        + trial.sam._frame_growth(trial.sid))

    values = [
        offer("edit", sam_demand(SAM_WORKSPACE), (frame.key,), (), sam_edit),
        offer("track", sam_demand(track_workspace), (frame.key,), ("edit",), sam_track),
        offer("decode", trial.llama.workspace + trial.llama.next_bytes, (), (), llama),
    ]
    for name, sid, region, exemplar in QUERIES:
        version = int(name == "gallery-refined")
        dependencies = {"gallery-feedback": ("gallery-a",), "gallery-refined": ("gallery-feedback",)}.get(name, ())

        async def run(sid=sid, version=version, name=name, region=region, exemplar=exemplar):
            return await gallery.offer(sid, version, name, region, exemplar)

        values.append(offer(name, 8 * MIB, (gallery.name,), dependencies, run))
    return values


def proof(name, reply):
    if name in ("edit", "track"):
        masks = reply["frames"] if name == "track" else [reply]
        return {
            "logits": reply["logit_hashes"],
            "shapes": [mask["shape"] for mask in masks],
            "masks": [sha256(base64.b64decode(mask["mask_b64"], validate=True)).hexdigest() for mask in masks],
        }
    if name == "decode":
        return {key: reply[key] for key in ("logit_sha256", "seq_length")}
    return {key: reply[key] for key in ("sha256", "top")}


async def test_pattern(block, encoder, inputs, prefixes, config, pattern, arm, *,
                       options=None, timed=nullcontext):
    adapter, mode = arm.split("-")
    options = options or {}
    context = block.trial(adapter, workspace=11 * MIB, compact_host_staging=True, phased_sam=True,
                          yield_track=True, resident_cache=True, yield_frame_features=True,
                          frame_references=True, feature_cache_mode="resident",
                          resident_mode=options.get("resident_mode"), direct_dispatch=options.get("direct", False),
                          structured_replies=options.get("structured", False))
    async with AsyncExitStack() as scope:
        try:
            trial = await scope.enter_async_context(context)
        except GpuReservationRejected as error:
            if (not options.get("record_setup_refusals") or error.reason != "physical_hbm_reservation"
                    or not completion_cleanup_allowed()):
                raise
            return dict(setup_refusal=error.response(), setup_stage="adapter", prefixes=pattern["prefixes"],
                        filled_prefixes=0, actions=[], offered=0)
        if options.get("private_snapshot"):
            trial.sam.worker.private_resident_snapshot = True
        phase_workspaces = options.get("phase_workspaces", ())
        if phase_workspaces:
            trial.sam.track_phase_workspaces = phase_workspaces
        if options.get("phase_handoff_ms"):
            trial.sam.phase_handoff_seconds = options["phase_handoff_ms"] / 1_000
        frame = SamBacking(trial)
        gallery = Gallery(encoder, inputs, trial.owner, block.host,
                          {key: value * 1_000_000 for key, value in config["gallery_move_ms"].items()},
                          native=adapter == "native")
        cohort = PrefixCohort(trial, prefixes)
        assert not trial.owner.controller.guaranteed("llama")
        try:
            try:
                await gallery.seed()
                await cohort.fill(pattern["prefixes"])
            except GpuReservationRejected as error:
                if (not options.get("record_setup_refusals") or error.reason != "physical_hbm_reservation"
                    or not completion_cleanup_allowed()):
                    raise
                return dict(setup_refusal=error.response(), setup_stage="gallery_or_cohort", prefixes=pattern["prefixes"],
                            filled_prefixes=len(cohort.caches), actions=list(trial.trace), offered=0)
            initial = settle()
            controller = trial.owner.controller
            placement = Placement(memory, lambda: block.host.limit_bytes - block.host.snapshot()["reserved_bytes"])
            placement.enroll(frame)
            placement.enroll(gallery)
            queue = Queue(placement, mode=mode, margin=controller.safety_margin_bytes,
                          trim_cache=trial.owner.trim_cache if options.get("trim") else None,
                          interleave=options.get("interleave", False))
            offers = make_offers(trial, gallery, frame, config, pattern, coalesce=options.get("coalesce", False),
                                 track_workspace=phase_workspaces[0] if phase_workspaces else SAM_WORKSPACE)
            torch.cuda.reset_peak_memory_stats()
            first = len(trial.trace)
            first_resident = len(trial.hooks.resident_publications)
            departures = []

            async def depart_cohort():
                before = memory()
                await cohort.depart()
                departures.append({"ns": monotonic_ns(), "before": before, "after": memory()})

            depart = ((pattern["departure_ms"] * 1_000_000, depart_cohort),) if pattern.get("departure_ms") else ()
            with timed():
                results = await queue.run(offers, depart)
            delivered = {}
            for offer in offers:
                value = results.get(offer.key, {"status": "missing"})
                delivered[offer.key] = {field: value[field] for field in
                                        ("status", "code", "revision", "dispatch_ns", "delivered_ns")
                                        if field in value}
                delivered[offer.key].update(offered_ns=offer.ready_ns, deadline_ns=offer.deadline_ns)
                if value["status"] == "ok":
                    delivered[offer.key]["proof"] = proof(offer.key, value)
            return dict(initial=initial, origin_ns=queue.origin, peak_allocated=torch.cuda.max_memory_allocated(),
                        peak_reserved=torch.cuda.max_memory_reserved(), outcomes=delivered, departures=departures,
                        decisions=queue.events, placement=placement.receipts, actions=trial.trace[first:],
                        gallery_bytes=gallery.bytes, prefixes=pattern["prefixes"],
                        acknowledgement=options.get("resident_mode") or
                        ("native_resident" if adapter == "native" else "portable"),
                        resident_publications=trial.hooks.resident_publications[first_resident:],
                        private_snapshot_bytes=trial.sam.worker.private_snapshot_bytes
                        if options.get("private_snapshot") else 0)
        finally:
            if completion_cleanup_allowed():
                await cohort.depart()
                gallery.close()


async def run(args, *, variants=None, timed=None, instrument=None):
    config = json.loads(args.manifest.read_text())
    for field, path in (("sam_oracle_sha256", args.sam_oracle), ("llama_oracle_sha256", args.llama_oracle)):
        if field in config and sha256(path.read_bytes()).hexdigest() != config[field]:
            raise ValueError(f"{path} differs from the reference frozen in the manifest")
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    if instrument:
        instrument()
    if "corpus_sha256" in config:
        assert sha256(args.corpus.read_bytes()).hexdigest() == config["corpus_sha256"]
    raw, names = gallery_inputs(args.gallery, config["gallery_frames"])
    assert sha256(raw.numpy().tobytes()).hexdigest() == config["gallery_sha256"]
    assert sha256(args.weights.read_bytes()).hexdigest() == config["weights_sha256"]
    tokenizer = cohort_tokens(args)
    assert all(token.shape == (1, 512) for token in tokenizer)
    encoder = load_encoder(args.weights)
    expected = {key: {"sha256": value[0], "top": value[1]} for key, value in gallery_oracle(encoder, raw).items()}
    if "gallery_oracle" in config:
        assert expected == config["gallery_oracle"]
    settle()
    block = Block(args)
    selected = {name: pattern for name, pattern in config["patterns"].items()
                if not args.pattern or args.pattern == name}
    count = max(pattern["prefixes"] for pattern in selected.values())
    assert len(tokenizer) >= count and len(config["prefix_tokens"]) >= count
    prefixes = build_prefixes(block.model, tokenizer, config["prefix_tokens"][:count])
    settle()
    async with block.trial("native", sam=False, workspace=11 * MIB) as warm:
        identity = Authority(warm.incarnation, "llama", 1, 1, "decode")
        assert (await warm.llama.decode(identity)).reply["logit_sha256"] == block.llama_ref
    if variants:
        arms = tuple(variants)
    elif args.arm:
        arms = (args.arm,)
    elif args.utility:
        arms = tuple(UTILITY_ARMS[(args.block + pos) % len(UTILITY_ARMS)] for pos in (0, 1, 3, 2))
    else:
        arms = ORDERS[args.block % len(ORDERS)]
    results = {}
    for label in arms:
        results[label] = {}
        arm, options = variants[label] if variants else (label, None)
        for name, pattern in selected.items():
            result = await test_pattern(block, encoder, raw, prefixes, config, pattern, arm,
                                        options=options, timed=(lambda: timed(label, name)) if timed else nullcontext)
            results[label][name] = result
            with args.output.with_suffix(".jsonl").open("a") as stream:
                stream.write(json.dumps({"arm": label, "pattern": name, "result": result}) + "\n")
    return {"cap": args.cap, "block": args.block, "arms": arms, "gallery_frames": names, "gallery_oracle": expected,
            "gpu": torch.cuda.get_device_name(), "software": {"torch": torch.__version__, "cuda": torch.version.cuda,
            "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
            "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(), "results": results}


def parse_args(parser=None):
    parser = parser or argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "gallery", "weights", "corpus", "inputs", "sam-oracle", "llama-oracle", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--utility", action="store_true", help="compare deadline utility with joint scheduling")
    parser.add_argument("--arm", choices=sorted(set(ARMS) | set(UTILITY_ARMS)))
    parser.add_argument("--pattern")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with args.output.open("x") as stream:
        json.dump(asyncio.run(run(args)), stream, indent=2)
        stream.write("\n")
