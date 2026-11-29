"""Acquire one new merged-source small gate under the existing bounded monitor."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
REPO = FLEET.parents[1]
sys.path[:0] = [str(REPO), str(FLEET), str(FLEET / "quick_pilot")]
from fleet_common import capture, digest, seal, verify, write_json
from monitor import run, Config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "native", "oracle"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    out, native, oracle = (x.resolve() for x in (a.out, a.native, a.oracle))
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("parent must hide CUDA; monitor grants only owned children GPU access")
    for root in (native, oracle):
        verify(root)
    from transformers import __file__ as transformers_file
    extra = list(FLEET.rglob("*.py")) + list(HERE.glob("*.md"))
    extra += [REPO / "OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/owned_capture.py",
        Path(transformers_file).parent / "models/qwen2/modeling_qwen2.py"]
    capture(out, extra=extra)
    source = json.loads((out / "source_manifest.json").read_text())
    scope = dict(schema="merged-fleet-small/1", stage="small", performance_comparison=False,
        native=str(native), oracle=str(oracle),
        native_manifest_sha256=digest(native / "manifest.json"),
        oracle_manifest_sha256=digest(oracle / "manifest.json"),
        observer_schema="merged-fleet-owned-decoded/1", receive_hashing=True,
        timeout_s=1500, host_rss_gib=96, min_available_gib=8)
    write_json(out / "scope.json", scope)
    command = [sys.executable, "-B", str(HERE / "small.py"), "run", "--out", str(out / "acquisition"),
        "--reference", str(native), "--oracle", str(oracle)]
    write_json(out / "command.json", command)
    failure = None
    status = None
    try:
        status = run(command, out / "worker.log", config=Config(timeout=1500, host_rss_gib=96,
            min_available_gib=8), extra_env={"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    except BaseException as exc:
        failure = repr(exc)
    finally:
        changed = [r["original"] for r in source["files"] if digest(r["original"]) != r["sha256"]]
        write_json(out / "result.json", dict(schema="merged-fleet-small-acquisition/1",
            acquisition_completed=status is not None and status["valid_capture"] and not failure and not changed,
            failure=failure, source_changed=changed, qualified=False))
        seal(out)
    return 0 if status is not None and status["valid_capture"] and not failure and not changed else 2


if __name__ == "__main__":
    raise SystemExit(main())
