"""Fixed-arrival exact-output comparison using the deployed and two native serving paths."""
import argparse
from pathlib import Path

import torch

from h2.open_arrivals import FixedArrivalRunner, FixedArrivals
from h2.paths import RUNTIME
from runners.ndif_style.runner import NdifStyleRunner
from workload.models import resolve_snapshot


GIB = 1 << 30


class LocalPatchRunner(FixedArrivals, NdifStyleRunner):
    """Single-thread FIFO B2/B3. Retained clean rows have one bounded store."""

    def setup(self):
        self.header = dict(self.header, models={k: str(resolve_snapshot(v)) for k, v in self.header["models"].items()})
        self.stored_bytes = self.peak_stored_bytes = 0
        super().setup()

    def patching_step(self, unit, model, vocab, prefix, new):
        if unit.line["capture"] == "clean":
            if unit.tid in self.client_activations:
                raise ValueError("fixed trace offered two clean images for one session")
            size = len(new) * model.config.hidden_size * len(model.model.layers) * model.dtype.itemsize
            if self.stored_bytes + size > self.config["capture_bytes"]:
                self.complete(unit, "refused", self.clock(), detail="clean capture host limit")
                return
        return super().patching_step(unit, model, vocab, prefix, new)

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        if status == "ok" and unit.line["capture"] == "clean":
            rows = self.client_activations[unit.tid]
            self.stored_bytes += sum(t.numel() * t.element_size() for t in rows.values())
            self.peak_stored_bytes = max(self.peak_stored_bytes, self.stored_bytes)
            if self.stored_bytes > self.config["capture_bytes"]:
                raise RuntimeError("clean capture size exceeded admission")
        super().complete(unit, status, end, first, tokens_out, detail)

    def record(self, unit, status, end, detail=""):
        row = super().record(unit, status, end, detail)
        if status == "ok":
            row["visible"] = unit.visible
        return row

    def memory_stats(self):
        return dict(super().memory_stats(), capture_peak_bytes=self.peak_stored_bytes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("djinn", "native", "b2", "b3"))
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--duration", default=150, type=float)
    args = p.parse_args()
    torch.set_num_threads(2)
    common = dict(source=str(RUNTIME), duration_s=args.duration, budget_bytes=79 * GIB,
                  arrival_clock="fixed_per_tenant")
    if args.arm in ("b2", "b3"):
        cfg = dict(common, device="cuda", prefix_cache="host", prefix_cache_bytes=57 * GIB,
                   prefix_read="pipelined" if args.arm == "b3" else "restore", patch_mode="server",
                   host_pool_bytes=120 * GIB, capture_bytes=20 * GIB, exact_patch_outputs=True)
        runner = LocalPatchRunner(args.trace, args.out, cfg)
        runner.system = args.arm
    else:
        cfg = dict(common, mode="auto", host_pool_gb=120., persistent_host_gb=20.,
                   probe=True, text_cap_gb=15.05, hbm_margin_gb=1., patch_mode="stored",
                   capture_return_max_bytes=256 << 20, idle_placement="auto", launch_thread=False)
        if args.arm == "native":
            cfg.update(mode="native-layer", native_prepare_slots=4, native_ready_read_priority=True,
                       native_direct_reads=True, native_device_prefix_bytes=57 * GIB)
        runner = FixedArrivalRunner(args.trace, args.out, cfg)
    runner.run()


if __name__ == "__main__":
    main()
