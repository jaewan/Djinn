"""Freeze and acquire the declared sequential application comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=("plan", "observe", "cached"), default="plan")
    parser.add_argument("--region-telemetry", choices=("0", "1"), default="1")
    args = parser.parse_args()
    root = Path.cwd()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = (root / "artifacts/framework_application_20260921/capture_v1/fixture.pt").resolve()
    paths = set()
    for directory in ("djinn", "OSDI_Evaluation/framework_application", "OSDI_Evaluation/shared_tensor"):
        paths.update(p for p in (root / directory).rglob("*") if p.suffix in (".py", ".md") and "__pycache__" not in p.parts)
    manifest = {}
    for path in sorted(paths):
        name = str(path.relative_to(root))
        data = path.read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    (output / "manifest.json").write_text(json.dumps(dict(
        source=manifest, fixture=str(fixture), fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        variant=args.variant, region_telemetry=args.region_telemetry, python=sys.executable, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2) + "\n")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NVIDIA_TF32_OVERRIDE": "0"}
    env.pop("DJINN_REMOTE_TENSOR_PROFILE_DIR", None)
    env.pop("DJINN_REMOTE_TENSOR_PROFILE_TAG", None)
    env["DJINN_REMOTE_REGION_PLAN_CACHE"] = "1" if args.variant == "cached" else "0"
    env["DJINN_REGION_TELEMETRY_BATCH"] = args.region_telemetry
    acquisitions = []
    for name in ("native1", "group1", "plan1", "plan2", "group2", "native2", "group_profile", "plan_profile"):
        assert all(hashlib.sha256((root / p).read_bytes()).hexdigest() == h for p, h in manifest.items()), "source drift"
        if name.startswith("native"):
            command = [sys.executable, "-m", "OSDI_Evaluation.framework_application.native_slice", "--fixture", str(fixture),
                       "--output", str(output / name / "result.json"), "--repeats", "12", "--warmup", "2"]
        else:
            command = [sys.executable, "-m", "OSDI_Evaluation.framework_application.remote_slice", "--fixture", str(fixture),
                       "--execution", args.variant if name.startswith("plan") else "group", "--output", str(output / name),
                       "--iterations", "4" if "profile" in name else "12", "--warmup", "2", "--timeout", "45"]
            if "profile" in name:
                command.append("--profile")
        print("START", name, flush=True)
        started = time.time()
        with (output / (name + ".log")).open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        acquisitions.append(dict(name=name, command=command, started_utc_epoch=started,
                                 elapsed_seconds=time.time()-started, returncode=result.returncode))
        (output / "acquisitions.json").write_text(json.dumps(acquisitions, indent=2) + "\n")
        print("END", name, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
