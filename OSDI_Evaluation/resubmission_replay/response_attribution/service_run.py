"""Explicitly instrumented normal-service cut39 diagnostic, not an R9-AG pilot."""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import protocol as ag_protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run import preflight
from .tracing import Recorder, component_tracing

MODULE = "OSDI_Evaluation.resubmission_replay.response_attribution.service_run"


def validate(spec):
    if set(spec) != {"schema", "variant", "ag_spec", "selected_cuts", "warmup_cuts",
                    "qualification_capture", "qualification_manifest_sha256",
                    "reference_capture", "reference_manifest_sha256"}:
        raise ValueError("explicit service diagnostic fields differ")
    if (spec["schema"] != "r9ah-service/1" or spec["variant"] not in {"legacy", "single_join"}
            or spec["selected_cuts"] != [39] or spec["warmup_cuts"] != [39]):
        raise ValueError("one full-size cut39 warmup and case required")
    base = ag_protocol.validate(spec["ag_spec"])
    if base["mode"] != "pilot" or base["base_scope"]["profile"] != "actual13b":
        raise ValueError("qualified actual13B resources/input/precision required")
    return spec


def admission(spec):
    """Original functional qualification; this new traced run is not a clean pilot."""
    validate(spec)
    root = Path(spec["qualification_capture"]).resolve(strict=True)
    if ag_protocol.digest(root / "manifest.json") != spec["qualification_manifest_sha256"]:
        raise ValueError("functional qualification seal differs")
    old = support.read_json(root / "report.json")
    if (old.get("completed") is not True or old.get("arm") != "djinn" or old["spec"]["mode"] != "qualify"
            or old["spec"]["base_scope"] != spec["ag_spec"]["base_scope"]):
        raise ValueError("functional qualification model/input/resources differ")
    source = support.read_json(root / "source_manifest.json")
    runtime = [r for r in source["files"] if r["file"].startswith("executed_source/djinn/")]
    if len(runtime) != 287:
        raise ValueError("qualified complete runtime inventory differs")
    allowed = {str(support.REPO / "djinn/core/model_execution_serializer.py")} if spec["variant"] == "single_join" else set()
    differences = [r["original"] for r in runtime if ag_protocol.digest(r["original"]) != r["sha256"]]
    if set(differences) != allowed:
        raise ValueError("runtime changes exceed the selected single codec intervention: " + repr(differences))
    reference = Path(spec["reference_capture"]).resolve(strict=True)
    if ag_protocol.digest(reference / "manifest.json") != spec["reference_manifest_sha256"]:
        raise ValueError("independent native reference seal differs")
    return {"schema": "r9ah-diagnostic-admission/1", "variant": spec["variant"],
            "qualified_runtime_files": len(runtime), "runtime_changed_files": differences,
            "clean_R9AG_pilot_admission": False, "independent_full_output_reduction_required": True}


class Calls:
    def __init__(self, endpoint, recorder):
        self.endpoint, self.recorder, self.counts = endpoint, recorder, {}

    def __getattr__(self, name):
        return getattr(self.endpoint, name)

    async def execute(self, owner, **kwargs):
        ordinal = self.counts.get(owner, 0)
        if ordinal >= len(ag_protocol.STAGES):
            raise RuntimeError("unexpected execute beyond the five selected outputs")
        self.counts[owner] = ordinal + 1
        with self.recorder.span("application_execute", owner=owner,
                               stage=ag_protocol.STAGES[ordinal], ordinal=ordinal):
            return await self.endpoint.execute(owner, **kwargs)


async def client(spec, out, receipt, recorder):
    import torch
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.client import episode
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.djinn_arm import connect
    ag = spec["ag_spec"]
    support.validate_child(ag, receipt)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("normal application client must remain GPU-free")
    torch.set_num_threads(1)
    report = {"schema": "r9ag-client-report/1", "diagnostic_schema": "r9ah-service-report/1",
        "diagnostic_spec": spec, "diagnostic_instrumented": True,
        "scope_sha256": support.fingerprint(ag), "spec": ag, "arm": "djinn",
        "setup": {}, "qualification": {"controls": []}, "episodes": [], "final": {}, "completed": False}
    endpoint = None
    try:
        endpoint, report["setup"] = await connect(ag, out, receipt, arm="djinn")
        report["setup"]["mode"] = endpoint.diagnostic({"op": "mode", "mode": "pilot"})
        traced = Calls(endpoint, recorder)
        for warmup, cut in [(True, 39), (False, 39)]:
            report["episodes"].append(await episode(ag, traced, out, cut, warmup))
        report["final"].update(client_before_disconnect=support.check_resources(ag, support.resource_row(), client=True),
            worker_resources=endpoint.diagnostic({"op": "resources"}),
            closed_state=endpoint.diagnostic({"op": "stats", "owner": "no-owner", "stage": "final"}),
            events=endpoint.diagnostic({"op": "events", "start": 0}))
        report["completed"] = True
    except BaseException as exc:
        report["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        if endpoint is not None:
            try:
                report["final"]["stop"] = endpoint.diagnostic({"op": "stop"})
            except Exception as exc:
                report["completed"] = False
                report["final"]["stop_error"] = repr(exc)
            endpoint.disconnect()
        report["final"]["client_after_disconnect"] = support.resource_row()
        try:
            support.check_resources(ag, report["final"]["client_after_disconnect"], client=True)
        except Exception as exc:
            report["completed"] = False
            report["final"]["resource_error"] = repr(exc)
        support.write_json(out / "report.json", report)
    return 0 if report["completed"] else 2


async def child(spec, out, receipt, role):
    support.validate_child(spec["ag_spec"], receipt)
    if role == "worker":
        for name, value in spec["ag_spec"]["base_scope"]["launch"]["worker_env"].items():
            if os.environ.get(name) != value:
                raise RuntimeError("VMU policy must precede tracer/runtime imports: " + name)
    from .service_tracing import service_tracing
    recorder = Recorder(role, max_events=4096)
    complete = False
    try:
        with service_tracing(recorder, role=role), component_tracing(recorder):
            if role == "client":
                status = await client(spec, out, receipt, recorder)
            else:
                from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.djinn_arm import worker
                await worker(spec["ag_spec"], out, receipt, arm="djinn")
                status = 0
        complete = status == 0
        return status
    finally:
        support.write_json(out / (role + "_trace.json"), {"schema": "r9ah-service-trace/1",
            "role": role, "events": recorder.events, "sources": recorder.sources,
            "restoration": recorder.restoration, "completed": complete})


def acquire(spec, out):
    accepted = admission(spec)
    ag = spec["ag_spec"]
    preflight(ag)
    package = Path(__file__).parent
    import asyncio.selector_events
    source_extra = [*[package / name for name in ("service_run.py", "service_tracing.py",
        "tracing.py", "test_service_tracing.py", "WORK_ORDER.md")],
        Path(asyncio.streams.__file__), Path(asyncio.selector_events.__file__)]
    support.snapshot(out, extra=source_extra)
    out = Path(out).resolve()
    support.write_json(out / "diagnostic_spec.json", spec)
    support.write_json(out / "scope.json", ag)
    support.write_json(out / "admission.json", accepted)
    summary = {"schema": "r9ah-service-acquisition/1", "variant": spec["variant"],
        "diagnostic_instrumented": True, "completed": False, "failure": None,
        "independent_reduction_required": True}
    worker = client_process = None
    try:
        receipt_path, receipt = support.issue_receipt(ag, out)
        env = dict(os.environ, R9AG_RECEIPT_PATH=str(receipt_path), R9AG_RECEIPT_SHA256=support.fingerprint(receipt),
            R9AH_SPEC_SHA256=support.fingerprint(spec), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_API_KEY"):
            env.pop(key, None)
        env.update(ag["base_scope"]["launch"]["worker_env"])
        resources = ag["base_scope"]["resources"]
        env["DJINN_PERSISTENT_HOST_CAPACITY_GB"] = str(resources["host_state_capacity_bytes"] / 1024**3)
        env["DJINN_SESSION_LEASE_TIMEOUT_SECONDS"] = str(ag["launch"]["deadline_s"] + 300)
        env["DJINN_MODEL_REGISTRATION_TIMEOUT_S"] = str(ag["launch"]["deadline_s"])
        ports = ag["base_scope"]["launch"]["ports"]
        env.update(GENIE_CONTROL_PORT=str(ports["control"]), GENIE_DATA_PORT=str(ports["data"]))
        args = [sys.executable, "-B", "-m", MODULE, "--spec", str(out / "diagnostic_spec.json"),
                "--out", str(out), "--receipt", str(receipt_path)]
        with (out / "worker.log").open("x") as log:
            worker = subprocess.Popen(args + ["--role", "worker"], cwd=support.REPO,
                env=env, stdout=log, stderr=subprocess.STDOUT)
            start = time.monotonic()
            while not (out / "ready.json").is_file():
                if worker.poll() is not None:
                    raise RuntimeError("traced worker exited before readiness; inspect worker.log")
                if time.monotonic() - start > ag["launch"]["deadline_s"]:
                    raise TimeoutError("worker readiness deadline")
                time.sleep(.05)
            ready = support.read_json(out / "ready.json")
            if ready["scope_sha256"] != support.fingerprint(ag) or ready["receipt_sha256"] != support.fingerprint(receipt):
                raise ValueError("normal worker receipt binding differs")
            with (out / "client.log").open("x") as log:
                client_process = subprocess.Popen(args + ["--role", "client"], cwd=support.REPO,
                    env=dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(ports["control"]+10),
                             GENIE_DATA_PORT=str(ports["data"]+10)), stdout=log, stderr=subprocess.STDOUT)
                client_process.wait(timeout=ag["launch"]["deadline_s"])
            worker.wait(timeout=70)
        summary.update(client_returncode=client_process.returncode, worker_returncode=worker.returncode)
        if worker.returncode or client_process.returncode or support.read_json(out / "report.json")["completed"] is not True:
            raise RuntimeError("traced normal-service history incomplete; inspect complete logs")
        summary["completed"] = True
    except BaseException as exc:
        summary["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        for process in (client_process, worker):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        boundary = support.source_boundary(out)
        support.write_json(out / "source_boundary.json", boundary)
        checkpoint = {"unchanged": False}
        try:
            support.full_checkpoint_check(ag)
            checkpoint["unchanged"] = True
        except Exception as exc:
            checkpoint["error"] = repr(exc)
        support.write_json(out / "checkpoint_boundary.json", checkpoint)
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        within = size <= ag["base_scope"]["resources"]["evidence_limit_bytes"]
        support.write_json(out / "capture_bytes.json", {"observed_before_manifest_bytes": size,
            "within_limit": within, "limit_bytes": ag["base_scope"]["resources"]["evidence_limit_bytes"]})
        summary.update(source_unchanged=boundary["unchanged"], checkpoint_unchanged=checkpoint["unchanged"],
            acquisition_completed=summary["completed"] and boundary["unchanged"] and checkpoint["unchanged"] and within)
        support.write_json(out / "summary.json", summary)
        evidence.seal(out)
    print(summary, flush=True)
    return 0 if summary["acquisition_completed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["acquire", "worker", "client"], default="acquire")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args()
    spec = validate(support.read_json(args.spec))
    if args.role == "acquire":
        if not args.i_have_gpu_approval:
            parser.error("main-owned exclusive GPU guard required")
        return acquire(spec, args.out)
    if args.receipt is None or os.environ.get("R9AH_SPEC_SHA256") != support.fingerprint(spec):
        parser.error("child must inherit exact diagnostic specification and receipt")
    return asyncio.run(child(spec, args.out, args.receipt, args.role))


if __name__ == "__main__":
    raise SystemExit(main())
