"""Generate the development and five-seed arrival schedules for the H2 comparison."""
import argparse
import json
from pathlib import Path
import tempfile

from workload.generate import generate, write
from workload.models import PINNED_LLAMA3, resolve_snapshot
from workload.trace import sha256


def schedule(tenants, seed):
    params = {"duration_s": 420.0, "warmup_s": 60.0, "tensor_fraction": 1.0,
              "tensor": {"stateful_fraction": 1.0, "patching": {"span": 1},
                         "think": {"median_s": 30.0}, "prefix_tokens": {"llama3-8b": 7168}}}
    rows = generate("A", tenants, seed, params)
    rows[0]["models"]["llama3-8b"] = str(resolve_snapshot(PINNED_LLAMA3))
    return rows


def prepare(output):
    if output.exists():
        raise FileExistsError(f"choose a new trace directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        traces = Path(staging) / "traces"
        for tenants, seed in ((12, 4), (24, 3), (32, 3)):
            write(schedule(tenants, seed), traces / f"n{tenants}_s{seed}.jsonl")
        qual = [row for row in schedule(2, 3) if row.get("step", 0) < 3]
        qual[0].update(duration_s=17, warmup_s=0)
        for row in qual:
            if row.get("step", 0) > 0:
                row["think_before_s"] = 1
        write(qual, traces / "n2_qual.jsonl")
        for tenants, name in ((24, "held-out-n24-manifest.json"), (32, "held-out-manifest.json")):
            manifest = {}
            for seed in range(6, 11):
                path = traces / f"n{tenants}_s{seed}.jsonl"
                write(schedule(tenants, seed), path)
                manifest[path.name] = sha256(path)
            (traces / name).write_text(json.dumps(manifest, indent=2) + "\n")
        traces.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
