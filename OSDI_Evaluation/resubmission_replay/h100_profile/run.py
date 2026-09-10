"""Bounded instrumented three-arm complete-logit profiling; not clean pilot timing."""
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
from .tracing import Recorder, profile_tracing

MODULE = "OSDI_Evaluation.resubmission_replay.h100_profile.run"


def validate(spec):
    fields = {"schema", "arm", "ag_spec", "selected_cuts", "warmup_cuts",
              "qualification_capture", "qualification_manifest_sha256", "qualification_audit",
              "qualification_audit_manifest_sha256", "reference_capture", "reference_manifest_sha256",
              "diagnostic_mode"}
    if set(spec) != fields or spec["schema"] != "h100-comparative-profile/1":
        raise ValueError("explicit comparative profile specification required")
    if (spec["arm"] not in ag_protocol.ARMS or spec["diagnostic_mode"] not in {"spans", "kineto"}
            or spec["selected_cuts"] != [1,39] or spec["warmup_cuts"] != [10]):
        raise ValueError("selected bounded span profile differs")
    ag = ag_protocol.validate(spec["ag_spec"])
    if ag["mode"] != "pilot" or ag["base_scope"]["profile"] != "actual13b":
        raise ValueError("qualified actual13B pilot input/resources required")
    return spec


def admission(spec):
    validate(spec)
    root = Path(spec["qualification_capture"]).resolve(strict=True)
    audit = Path(spec["qualification_audit"]).resolve(strict=True)
    reference = Path(spec["reference_capture"]).resolve(strict=True)
    for path, key in ((root,"qualification_manifest_sha256"), (audit,"qualification_audit_manifest_sha256"),
                      (reference,"reference_manifest_sha256")):
        if ag_protocol.digest(path/"manifest.json") != spec[key]:
            raise ValueError("sealed qualification/reference identity changed")
        evidence.verify(path)
    done = support.read_json(audit/"completion.json")
    old = support.read_json(root/"report.json")
    if (not done.get("accepted") or done.get("arm") != spec["arm"] or done.get("mode") != "qualify"
            or done.get("capture") != str(root) or not old.get("completed")
            or old["spec"]["base_scope"] != spec["ag_spec"]["base_scope"]):
        raise ValueError("independent qualification does not bind selected arm and model")
    source = support.read_json(root/"source_manifest.json")
    differences = [r["original"] for r in source["files"] if ag_protocol.digest(r["original"]) != r["sha256"]]
    if differences:
        raise ValueError("qualified execution source changed before profiling: " + repr(differences))
    return {"schema":"h100-profile-admission/1", "arm":spec["arm"],
            "qualified_source_files":len(source["files"]), "changed_execution_files":differences,
            "clean_pilot":False, "independent_full_output_reduction_required":True}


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
    if spec["arm"] == "djinn":
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.djinn_arm import connect
    else:
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.retained import connect
    ag = spec["ag_spec"]
    support.validate_child(ag, receipt)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("normal application client must remain GPU-free")
    torch.set_num_threads(1)
    report = {"schema": "r9ag-client-report/1", "diagnostic_schema": "h100-profile-report/1",
        "diagnostic_spec": spec, "diagnostic_instrumented": True,
        "scope_sha256": support.fingerprint(ag), "spec": ag, "arm": spec["arm"],
        "setup": {}, "qualification": {"controls": []}, "episodes": [], "final": {}, "completed": False}
    endpoint = None
    try:
        endpoint, report["setup"] = await connect(ag, out, receipt, arm=spec["arm"])
        report["setup"]["mode"] = endpoint.diagnostic({"op": "mode", "mode": "pilot"})
        traced = Calls(endpoint, recorder)
        for warmup, cut in ([(True,c) for c in spec["warmup_cuts"]] + [(False,c) for c in spec["selected_cuts"]]):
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
    recorder = Recorder(role, max_events=16384,
        kernel_owner="r9ag-pilot-case-cut-39" if role == "worker" and spec["diagnostic_mode"] == "kineto" else None)
    complete = False
    try:
        with profile_tracing(recorder, role=role, arm=spec["arm"]):
            if role == "client":
                status = await client(spec, out, receipt, recorder)
            else:
                if spec["arm"] == "djinn":
                    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.djinn_arm import worker
                    await worker(spec["ag_spec"], out, receipt, arm="djinn")
                else:
                    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.retained import worker
                    worker(spec["ag_spec"], out, receipt, arm=spec["arm"])
                status = 0
        if role == "worker" and spec["diagnostic_mode"] == "kineto":
            recorder.export_kernel_profile(out)
        complete = status == 0
        return status
    finally:
        support.write_json(out / (role + "_trace.json"), {"schema": "h100-profile-trace/1", "arm": spec["arm"],
            "role": role, "events": recorder.events, "sources": recorder.sources,
            "restoration": recorder.restoration, "completed": complete})


def acquire(spec, out):
    accepted = admission(spec)
    ag = spec["ag_spec"]
    preflight(ag)
    package = Path(__file__).parent
    import asyncio.selector_events
    source_extra = [*package.glob("*.py"), package/"WORK_ORDER.md",
        Path(sys.argv[sys.argv.index("--spec")+1]).resolve(),
        Path(asyncio.streams.__file__), Path(asyncio.selector_events.__file__)]
    previous = package.parent/"response_attribution"
    source_extra += [previous/name for name in ("tracing.py", "service_tracing.py", "service_reduce.py", "reduce.py")]
    support.snapshot(out, extra=source_extra)
    out = Path(out).resolve()
    support.write_json(out / "diagnostic_spec.json", spec)
    support.write_json(out / "scope.json", ag)
    support.write_json(out / "admission.json", accepted)
    summary = {"schema": "h100-profile-acquisition/1", "arm": spec["arm"],
        "diagnostic_instrumented": True, "completed": False, "failure": None,
        "independent_reduction_required": True}
    worker = client_process = None
    try:
        receipt_path, receipt = support.issue_receipt(ag, out)
        env = dict(os.environ, R9AG_RECEIPT_PATH=str(receipt_path), R9AG_RECEIPT_SHA256=support.fingerprint(receipt),
            H100_PROFILE_SPEC_SHA256=support.fingerprint(spec), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_API_KEY"):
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
    if args.receipt is None or os.environ.get("H100_PROFILE_SPEC_SHA256") != support.fingerprint(spec):
        parser.error("child must inherit exact diagnostic specification and receipt")
    return asyncio.run(child(spec, args.out, args.receipt, args.role))


if __name__ == "__main__":
    raise SystemExit(main())
