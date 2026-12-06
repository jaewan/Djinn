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
}
SUITES = {
    "gap": ("native", "current", "trim", "coalesce", "combined", "native-trim"),
    "urgency": ("native-urgent", "phased-urgent", "coalesced-urgent"),
    "residency": ("native", "native-private", "combined"),
    "budget": ("native-urgent", "phased-urgent", "coalesced-urgent", "phased-budget"),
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

        setattr(owner, name, measured)

    def install(self):
        from djinn.server import registered_transition as registered
        from djinn.server.persistent_state_store import PersistentStateStore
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
            (NativeStudyWorker, "_mask", "native reply construction"),
            (NativeStudyWorker, "_stage", "native snapshot staging"),
            (NativeStudyWorker, "_execute_mutation", "native mutation"),
            (SAM2VideoPredictor, "_get_image_feature", "SAM backbone"),
            (SAM2VideoPredictor, "_run_single_frame_inference", "SAM frame inference"),
            (Capture, "capture", "full logits receipt"),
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
    args = study.parse_args(parser)
    if args.cuda_profile and (not args.variant or not args.pattern):
        parser.error("capture one variant and one pattern at a time")
    if args.phase_memory and (not args.variant or not args.pattern or args.suite != "gap"
                              or VARIANTS[args.variant][1].get("interleave")):
        parser.error("phase memory measurement requires one serial variant and pattern")
    with args.output.open("x") as stream:
        json.dump(asyncio.run(run(args)), stream, indent=2)
        stream.write("\n")
