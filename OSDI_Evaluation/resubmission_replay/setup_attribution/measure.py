"""Decompose the E1 setup-cost gap into the work each arm actually performs.

E1 full200 records one wall-clock setup window per arm -- 54.357 s native,
96.668 s public -- and nothing inside it, so the 24.03 % gap is unattributable
from its own evidence. This runs both arms' setup work against the same three
checkpoints E1 switches over and reports where the public arm's time goes.

One process per (model, arm) so nothing carries over: no warmed allocator, no
resident Text Segment, no page-cache advantage granted to one arm only. Both
arms start from an identically loaded fp16 CPU model and are timed from there,
because loading is common to both and is outside the gap.

  python measure.py <out_dir> <model_key> <arm>      # one unpressured cell
  python measure.py <out_dir> sequence               # E1's ordered sequence, one cache
  python measure.py <out_dir>                        # drive all six cells
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# The exact revisions E1 full200 pinned (acquisition_v3/full200pilot/reuse_image.json).
MODELS = {
    "llama7b":   ("meta-llama/Llama-2-7b-hf",     "01c7f73d771dfac7d292323805ebc428287df4f9"),
    "mistral7b": ("mistralai/Mistral-7B-v0.1",    "27d67f1b5f57dc0953326b2601d68371d40ea8da"),
    "phi2":      ("microsoft/phi-2",              "810d367871c1d460086d9f82db8696f2e0a0fcd0"),
}
ARMS = ("native", "public")


def _load(model_id, revision, torch):
    """The loaded fp16 CPU model both arms start from."""
    import transformers
    began = time.monotonic_ns()
    # Same loader contract as the harness baseline (switching_compare/baseline.py):
    # eager attention, local files only, and the revision verified after load so a
    # different checkpoint cannot be silently measured.
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16,
        attn_implementation="eager", local_files_only=True).eval()
    if getattr(model.config, "_commit_hash", None) != revision:
        raise AssertionError("loaded a different checkpoint revision than pinned")
    return model, time.monotonic_ns() - began


def _payload_bytes(model, torch):
    return sum(v.numel() * v.element_size()
               for v in model.state_dict().values() if torch.is_tensor(v))


def _rss_peak_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


def _assert_runtime_under_test():
    import djinn
    origin = Path(djinn.__file__).resolve().parent
    expected = (ROOT / "djinn").resolve()
    if origin != expected:
        raise SystemExit(f"REFUSING: imported djinn from {origin}, not the tree under test {expected}")
    return str(origin)


def cell(out: Path, key: str, arm: str):
    import torch
    model_id, revision = MODELS[key]
    record = dict(schema="djinn-setup-attribution/1", model=key, model_id=model_id,
                  revision=revision, arm=arm, dtype="float16",
                  digest_mode=os.environ.get("DJINN_TEXT_SEGMENT_DIGEST", "full"),
                  mapped_pageout=os.environ.get("DJINN_HASH_MAPPED_PAGEOUT", "0"),
                  gpu=torch.cuda.get_device_name(0),
                  djinn_origin=_assert_runtime_under_test(),
                  page_cache="warmed for every checkpoint before the first cell")

    model, load_ns = _load(model_id, revision, torch)
    record.update(load_ns=load_ns, payload_bytes=_payload_bytes(model, torch))

    if arm == "native":
        # What the retained baseline does: move the weights and fence.
        began = time.monotonic_ns()
        model.to("cuda:0")
        torch.cuda.synchronize()
        record["setup_ns"] = time.monotonic_ns() - began
        record["phases"] = [{"phase": "to_cuda_and_fence", "elapsed_ns": record["setup_ns"]}]
    else:
        # What the public arm does: content-addressed registration, which
        # verifies every registered byte before it may be shared.
        from djinn.backend.runtime.unified_vmu import get_vmu
        from djinn.server.model_cache_v23 import ModelCacheV23
        from djinn.server import registration_phase_trace as trace
        sink = out / f"{key}_{arm}.phases.jsonl"
        os.environ[trace.TRACE_ENV] = str(sink)
        vmu = get_vmu(0)
        cache = ModelCacheV23(vmu=vmu)
        began = time.monotonic_ns()
        ok = cache.register_model(f"e1-{key}", model, model_id=key)
        torch.cuda.synchronize()
        record.update(setup_ns=time.monotonic_ns() - began, registered=bool(ok))
        records, malformed = trace.read_records(sink)
        record.update(phase_records=records, malformed_phase_lines=malformed)
        if len(records) == 1:
            record["phases"] = records[0]["phases"]
            record["phase_total_ns"] = records[0]["total_ns"]
            record["phase_residual_ns"] = records[0]["residual_ns"]
            record["unterminated_phases"] = records[0]["unterminated_phases"]

    record.update(host_peak_rss_bytes=_rss_peak_bytes(),
                  gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                  gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    (out / f"{key}_{arm}.json").write_text(json.dumps(record, indent=2, default=repr))
    print(f"{key:>10} {arm:>7}  setup {record['setup_ns']/1e9:8.3f} s  "
          f"payload {record['payload_bytes']/1e9:6.2f} GB  load {load_ns/1e9:6.2f} s")


def warm_page_cache():
    """Read every checkpoint once so no arm pays another arm's disk reads.

    Without this the first arm to touch a snapshot faults 13 GB in from storage
    during its own timed window and the comparison reports I/O, not placement.
    """
    import glob
    for model_id, revision in MODELS.values():
        stem = "models--" + model_id.replace("/", "--")
        snapshot = Path.home() / ".cache/huggingface/hub" / stem / "snapshots" / revision
        for pattern in ("*.safetensors", "*.bin"):
            for path in glob.glob(str(snapshot / pattern)):
                with open(path, "rb", buffering=0) as handle:
                    while handle.read(64 << 20):
                        pass
    print("page cache warmed for all checkpoints")


def sequence(out: Path):
    """Register all three models into ONE cache, in E1's order, under E1's budgets.

    The independent cells above measure an unpressured registration. E1 does not
    do that: it registers llama7b, then mistral7b, then phi2 into a Text Segment
    capped below their combined size, so by the third model the segment is full.
    E1's own timeline shows phi2 -- the SMALLEST payload -- carrying the largest
    share of the setup gap, which no per-byte cost can explain. This reproduces
    the sequence so the phase trace can say what that third registration pays.
    """
    import torch
    # Use the process VMU singleton, not a private instance: the ring
    # attachment path fetches the singleton, so a second VMU would be sized
    # against whatever the first already reserved and its Text segment comes
    # out roughly half as large -- which is why an explicit ring request could
    # not be satisfied.
    from djinn.backend.runtime.unified_vmu import get_vmu
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server import registration_phase_trace as trace

    origin = _assert_runtime_under_test()
    warm_page_cache()
    sink = out / "sequence.phases.jsonl"
    os.environ[trace.TRACE_ENV] = str(sink)
    record = dict(schema="djinn-setup-attribution-sequence/1", djinn_origin=origin,
                  order=list(MODELS), dtype="float16", gpu=torch.cuda.get_device_name(0),
                  text_cap_gb=os.environ.get("GENIE_VMU_TEXT_CAP_GB"),
                  digest_mode=os.environ.get("DJINN_TEXT_SEGMENT_DIGEST", "full"),
                  mapped_pageout=os.environ.get("DJINN_HASH_MAPPED_PAGEOUT", "0"), steps=[])
    vmu = get_vmu(0)
    cache = ModelCacheV23(vmu=vmu)
    for key, (model_id, revision) in MODELS.items():
        model, load_ns = _load(model_id, revision, torch)
        began = time.monotonic_ns()
        ok = cache.register_model(f"e1-{key}", model, model_id=key)
        torch.cuda.synchronize()
        elapsed = time.monotonic_ns() - began
        step = dict(model=key, load_ns=load_ns, register_ns=elapsed, registered=bool(ok),
                    payload_bytes=_payload_bytes(model, torch),
                    gpu_allocated_after=torch.cuda.memory_allocated(0),
                    gpu_reserved_after=torch.cuda.memory_reserved(0),
                    host_peak_rss_bytes=_rss_peak_bytes())
        record["steps"].append(step)
        print(f"{key:>10}  register {elapsed/1e9:8.3f} s  ok={bool(ok)}  "
              f"payload {step['payload_bytes']/1e9:5.2f} GB  gpu_alloc {step['gpu_allocated_after']/1e9:6.2f} GB")
    records, malformed = trace.read_records(sink)
    record.update(phase_records=records, malformed_phase_lines=malformed)
    (out / "sequence.json").write_text(json.dumps(record, indent=2, default=repr))
    return 0


def drive(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    warm_page_cache()
    for key in MODELS:
        for arm in ARMS:
            env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(out), key, arm],
                                    cwd=str(ROOT), env=env)
            if result.returncode != 0:
                print(f"CELL FAILED: {key}/{arm} rc={result.returncode}", file=sys.stderr)
                return 1
    return 0


def main(argv):
    if len(argv) == 2:
        return drive(Path(argv[1]).resolve())
    if len(argv) == 3 and argv[2] == "sequence":
        out = Path(argv[1]).resolve()
        out.mkdir(parents=True, exist_ok=True)
        return sequence(out)
    if len(argv) == 4:
        out = Path(argv[1]).resolve()
        out.mkdir(parents=True, exist_ok=True)
        cell(out, argv[2], argv[3])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
