"""Counterfactuals and scoped CUDA/host instrumentation for the mixed SAM gap."""

import argparse
import asyncio
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
from threading import get_native_id
from time import monotonic_ns, thread_time_ns

import torch

from experiments.backing_actions import study
from experiments.backing_actions.grade import inspect, references
from experiments.llama_phase_placement.qualify import MIB


PHASE_CLAIMS = tuple(value * MIB for value in (160, 352, 144, 72))
VARIANTS = {
    "native": ("native-joint", {}),
    "current": ("djinn-joint", {}),
    "trim": ("djinn-joint", {"trim": True}),
    "coalesce": ("djinn-joint", {"coalesce": True}),
    "combined": ("djinn-joint", {"trim": True, "coalesce": True}),
    "native-trim": ("native-joint", {"trim": True}),
    "native-urgent": ("native-joint", {"trim": True, "interleave": True}),
    "phased-urgent": ("djinn-joint", {"trim": True, "interleave": True}),
    "coalesced-urgent": ("djinn-joint", {"trim": True, "coalesce": True, "interleave": True}),
    "native-private": ("native-joint", {"private_snapshot": True}),
    "phased-budget": ("djinn-joint", {"trim": True, "interleave": True, "phase_workspaces": PHASE_CLAIMS}),
    "portable-framed": ("djinn-joint", {"trim": True, "coalesce": True}),
    "portable-direct": ("djinn-joint", {"trim": True, "coalesce": True, "direct": True}),
    "resident-framed": ("djinn-joint", {"trim": True, "coalesce": True, "resident_mode": "resident"}),
    "resident-direct": ("djinn-joint", {"trim": True, "coalesce": True, "resident_mode": "resident", "direct": True}),
    "checkpoint-direct": ("djinn-joint", {"trim": True, "coalesce": True, "resident_mode": "checkpoint",
                                          "direct": True}),
    "portable-budget-direct": ("djinn-joint", {"trim": True, "interleave": True, "phase_workspaces": PHASE_CLAIMS,
                                               "direct": True}),
    "resident-budget-direct": ("djinn-joint", {"trim": True, "interleave": True, "phase_workspaces": PHASE_CLAIMS,
                                               "resident_mode": "resident", "direct": True}),
    "resident-budget-grace": ("djinn-joint", {"trim": True, "interleave": True, "phase_workspaces": PHASE_CLAIMS,
                                              "resident_mode": "resident", "direct": True, "phase_handoff_ms": 2}),
    "resident-structured": ("djinn-joint", {"trim": True, "coalesce": True, "resident_mode": "resident",
                                            "direct": True, "structured": True}),
    "checkpoint-structured": ("djinn-joint", {"trim": True, "coalesce": True, "resident_mode": "checkpoint",
                                              "direct": True, "structured": True}),
    "resident-budget-structured": ("djinn-joint", {"trim": True, "interleave": True, "phase_workspaces": PHASE_CLAIMS,
                                                   "resident_mode": "resident", "direct": True, "structured": True}),
}
SUITES = {
    "gap": ("native", "current", "trim", "coalesce", "combined", "native-trim"),
    "urgency": ("native-urgent", "phased-urgent", "coalesced-urgent"),
    "residency": ("native", "native-private", "combined"),
    "budget": ("native-urgent", "phased-urgent", "coalesced-urgent", "phased-budget"),
    "transaction": ("native-trim", "portable-framed", "portable-direct", "resident-framed", "resident-direct",
                    "checkpoint-direct"),
    "transaction-urgency": ("native-urgent", "portable-budget-direct", "resident-budget-direct", "resident-direct"),
    "phase-grace": ("native-urgent", "portable-budget-direct", "resident-budget-direct", "resident-budget-grace"),
    "reply-tail": ("native-trim", "resident-direct", "resident-structured",
                   "checkpoint-direct", "checkpoint-structured"),
    "reply-urgency": ("native-urgent", "resident-budget-direct", "resident-budget-structured", "resident-structured"),
}


class Profile:
    def __init__(self, cuda, phase_memory):
        self.cuda = cuda
        self.phase_memory = phase_memory
        self.active = None
        self.rows = []
        self.memory_rows = []

    @contextmanager
    def timed(self, label, pattern):
        self.active = (label, pattern)
        try:
            with (torch.cuda.profiler.profile() if self.cuda else nullcontext()):
                with torch.cuda.nvtx.range(f"mixed:{label}:{pattern}"):
                    yield
        finally:
            self.active = None

    def wrap(self, owner, name, label):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            active = self.active
            if active is None:
                return original(*args, **kwargs)
            start, cpu = monotonic_ns(), thread_time_ns()
            try:
                with torch.cuda.nvtx.range(label):
                    return original(*args, **kwargs)
            finally:
                self.rows.append(dict(label=label, trial=active, start_ns=start, end_ns=monotonic_ns(),
                                      cpu_ns=thread_time_ns() - cpu, thread=get_native_id()))

        descriptor = vars(owner).get(name)
        setattr(owner, name, staticmethod(measured) if isinstance(descriptor, staticmethod) else measured)

    def install(self):
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.server import registered_transition as registered
        from djinn.server.persistent_state_store import PersistentStateStore
        from djinn.server.resident_transition import ResidentContinuations
        from experiments.sam_llama_placement.campaign import Capture
        from experiments.sam_llama_placement.device_owner import DeviceOwner
        from experiments.sam_llama_placement.native_adapter import NativeStudyWorker
        import djinn_worker
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        for owner, name, label in (
            (registered, "_join_continuation", "continuation validate"),
            (registered, "_rebuild", "continuation upload and rebuild"),
            (registered, "_stage_continuation", "continuation gather and download"),
            (registered, "_build_with_header", "continuation manifest and digest"),
            (PersistentStateStore, "compare_and_swap_many", "continuation CAS"),
            (djinn_worker, "_mask", "Djinn reply construction"),
            (djinn_worker, "canonical", "SAM JSON encoding"),
            (djinn_worker, "_response_dict", "SAM response reconstruction"),
            (NativeStudyWorker, "_mask", "native reply construction"),
            (NativeStudyWorker, "_stage", "native snapshot staging"),
            (NativeStudyWorker, "_execute_mutation", "native mutation"),
            (SAM2VideoPredictor, "_get_image_feature", "SAM backbone"),
            (SAM2VideoPredictor, "_run_single_frame_inference", "SAM frame inference"),
            (Capture, "capture", "full logits receipt"),
            (djinn_worker.DjinnWorker, "_resident_private", "resident private clone"),
            (djinn_worker.DjinnWorker, "_resident_checkpoint", "resident host checkpoint"),
            (ResidentContinuations, "publish", "resident atomic publication"),
            (SecureSerializer, "serialize_response", "reply frame serialization"),
            (SecureSerializer, "deserialize_response", "reply frame deserialization"),
        ):
            self.wrap(owner, name, label)

        if self.phase_memory:
            original = DeviceOwner.run

            @wraps(original)
            async def sample(owner, action):
                if self.active is None:
                    return await original(owner, action)
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
                try:
                    return await original(owner, action)
                finally:
                    self.memory_rows.append(dict(
                        phase=action.phase, attempt=action.authority.attempt, workspace=action.workspace,
                        before=before, peak=torch.cuda.max_memory_allocated(), after=torch.cuda.memory_allocated(),
                        before_reserved=reserved, peak_reserved=torch.cuda.max_memory_reserved()))

            DeviceOwner.run = sample


def chosen(args):
    if args.variant:
        return {args.variant: VARIANTS[args.variant]}
    keys = SUITES[args.suite]
    offset = args.block % len(keys)
    positions = (0, 1, 5, 2, 4, 3) if args.suite == "gap" else range(len(keys))
    return {keys[(offset + i) % len(keys)]: VARIANTS[keys[(offset + i) % len(keys)]] for i in positions}


async def run(args):
    profile = Profile(args.cuda_profile, args.phase_memory) if args.profile or args.cuda_profile or args.phase_memory else None
    result = await study.run(args, variants=chosen(args), timed=profile.timed if profile else None,
                             instrument=profile.install if profile else None)
    if profile:
        result["profile"] = profile.rows
        if args.phase_memory:
            result["phase_memory"] = profile.memory_rows
    manifest = json.loads(args.manifest.read_text())
    expected = references(manifest, args.sam_oracle, args.llama_oracle)
    for cases in result["results"].values():
        for name, data in cases.items():
            inspect(data, manifest, manifest["patterns"][name], expected)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--suite", choices=SUITES, default="gap")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--cuda-profile", action="store_true")
    parser.add_argument("--phase-memory", action="store_true", help="reset allocator peaks per serial device action")
    parser.add_argument("--resident-handoff", action="store_true", help="qualify resident local placement and replay")
    parser.add_argument("--restart-action", choices=("export", "restore"))
    parser.add_argument("--checkpoint", type=study.Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--multi-sam", action="store_true", help="qualify two resident SAM sessions on one predictor")
    args = study.parse_args(parser)
    if args.cuda_profile and (not args.variant or not args.pattern):
        parser.error("capture one variant and one pattern at a time")
    if args.phase_memory and (not args.variant or not args.pattern or args.suite != "gap"
                              or VARIANTS[args.variant][1].get("interleave")):
        parser.error("phase memory measurement requires one serial variant and pattern")
    if args.restart_action:
        if args.checkpoint is None or (args.restart_action == "restore" and not args.checkpoint_sha256):
            parser.error("restart needs --checkpoint, and restore also needs --checkpoint-sha256")
        from experiments.backing_actions.restart_probe import run as run_handoff
    elif args.resident_handoff:
        from experiments.backing_actions.resident_handoff import run as run_handoff
    elif args.multi_sam:
        from experiments.backing_actions.multi_sam import run as run_handoff
    else:
        run_handoff = run
    with args.output.open("x") as stream:
        json.dump(asyncio.run(run_handoff(args)), stream, indent=2)
        stream.write("\n")
