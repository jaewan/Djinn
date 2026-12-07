"""Reproduce the frozen SAM 2 recovery experiment and independent audit.

By default the run writes a new temporary result directory, leaving the checked
in evidence untouched. Pass --out to choose an empty destination. An A40 owner
may choose a CUDA device and explicit placement flags after CPU qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
from prepare_inputs import DEFAULT_ASSETS



def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_identity():
    files = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")] + [
        REPO / path for path in ("djinn/server/server.py", "djinn/server/session_manager.py",
                                 "djinn/server/registered_transition.py", "djinn/server/persistent_state_store.py")
    ]
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "source_sha256": {str(p.relative_to(REPO)): sha(p) for p in sorted(files)},
    }


def run(command, env, *, check=True):
    print("+ " + shlex.join(str(part) for part in command), flush=True)
    result = subprocess.run(command, cwd=REPO, env=env, check=False)
    if check and result.returncode:
        raise RuntimeError(f"command exited {result.returncode}; raw artifacts were preserved")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new or empty result directory (default: new temporary directory)")
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--cv-python", type=Path, default=Path(os.environ.get("SAM2_CV_PYTHON", sys.executable)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--require-device", help="require this substring in CUDA device name")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--offload-video-to-cpu", action="store_true")
    parser.add_argument("--offload-state-to-cpu", action="store_true")
    parser.add_argument("--frozen-probe", type=Path, required=True, help="original cpu_results.json")
    parser.add_argument("--frozen-oracle", type=Path, help="original oracle_cpu.json for the CPU comparison")
    args = parser.parse_args()
    if args.device == "cpu" and not (args.offload_video_to_cpu or args.offload_state_to_cpu or args.frozen_oracle):
        parser.error("the CPU comparison requires --frozen-oracle")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.out is None:
        out = Path(tempfile.mkdtemp(prefix="djinn-sam2-recovery-"))
    else:
        out = args.out.resolve()
        if out.exists() and any(out.iterdir()):
            parser.error(f"refusing to overwrite nonempty directory {out}")
        out.mkdir(parents=True, exist_ok=True)
    assets = args.assets.resolve()
    source = source_identity()
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "0"})
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"Evidence directory: {out}", flush=True)

    # First preserve and compare the exact original probe's stdout, before
    # input preparation, oracle generation or either serving implementation.
    probe = subprocess.run([sys.executable, "-B", str(HERE / "cpu_probe.py"), str(assets)], cwd=REPO,
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    (out / "baseline_actual.json").write_bytes(probe.stdout)
    (out / "baseline_stderr.txt").write_bytes(probe.stderr)
    frozen = args.frozen_probe
    baseline_equal = probe.returncode == 0 and probe.stdout == frozen.read_bytes()
    (out / "baseline_receipt.json").write_text(json.dumps({
        "exit_code": probe.returncode, "byte_identical": baseline_equal,
        "actual_sha256": hashlib.sha256(probe.stdout).hexdigest(),
        "frozen_sha256": sha(frozen), "source": str(frozen),
    }, indent=2) + "\n")
    if not baseline_equal:
        raise SystemExit("Original CPU probe did not reproduce byte-for-byte; evidence retained")
    print("Original CPU probe reproduced byte-for-byte.", flush=True)

    if args.require_device:
        if not args.device.startswith("cuda"):
            parser.error("--require-device needs a CUDA device")
        code = ("import sys,torch; d=sys.argv[1]; name=torch.cuda.get_device_name(torch.device(d)); "
                "print(name); sys.exit(0 if sys.argv[2] in name else 1)")
        result = subprocess.run([sys.executable, "-c", code, args.device, args.require_device],
                                cwd=REPO, env=env, text=True, capture_output=True, check=False)
        (out / "device_check.json").write_text(json.dumps({"device": args.device,
            "required_substring": args.require_device, "name": result.stdout.strip(),
            "stderr": result.stderr, "exit_code": result.returncode}, indent=2) + "\n")
        if result.returncode:
            raise SystemExit("Required accelerator is unavailable; device check retained")

    inputs = out / "inputs"
    run([sys.executable, "-B", str(HERE / "prepare_inputs.py"), "--assets", str(assets),
         "--cv-python", str(args.cv_python), "--out", str(inputs)], env)
    placement = []
    if args.offload_video_to_cpu:
        placement.append("--offload-video-to-cpu")
    if args.offload_state_to_cpu:
        placement.append("--offload-state-to-cpu")
    oracle = out / "oracle.json"
    run([sys.executable, "-B", str(HERE / "oracle.py"), "--assets", str(assets),
         "--inputs", str(inputs), "--device", args.device, "--out", str(oracle), *placement], env)
    if args.device == "cpu" and not placement:
        frozen_oracle = args.frozen_oracle
        if oracle.read_bytes() != frozen_oracle.read_bytes():
            raise SystemExit(f"CPU oracle differs from {frozen_oracle}; evidence retained in {out}")
        print("Independent CPU oracle reproduced byte-for-byte.", flush=True)
    results = out / "comparison"
    compare_status = run([sys.executable, "-B", str(HERE / "run_comparison.py"), "--assets", str(assets),
                          "--inputs", str(inputs), "--out", str(results), "--device", args.device,
                          "--repeat", str(args.repeat), *placement], env, check=False)
    audit = out / "audit.json"
    audit_status = run([sys.executable, "-B", str(HERE / "audit_receipts.py"), "--results", str(results),
                        "--oracle", str(oracle), "--out", str(audit), "--repeat", str(args.repeat)],
                       env, check=False)
    if source["source_sha256"] != source_identity()["source_sha256"]:
        raise RuntimeError("experiment source changed during qualification")
    metadata = {**source, "device": args.device, "repeat": args.repeat, "placement_flags": placement,
                "baseline_byte_identical": baseline_equal, "protocol_sha256": sha(HERE / "protocol.json"),
                "oracle_sha256": sha(oracle), "comparison_exit_code": compare_status,
                "audit_exit_code": audit_status, "evidence_directory": str(out)}
    (out / "run_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    if compare_status or audit_status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
