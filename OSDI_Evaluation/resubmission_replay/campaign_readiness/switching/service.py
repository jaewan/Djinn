"""Guard-owned actual switching driver; reuse qualified G50 and turnover loops."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.actual_roster import service as inherited
from . import protocol as p

REPO = Path(__file__).resolve().parents[4]
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.service"
GPU_ROLES = ("reference", "baseline", "public")
_write = inherited._write
_inherited_sources = inherited.source_files


def source_files(root=REPO):
    root = Path(root).resolve()
    files = set(_inherited_sources(root))
    lane = root / "OSDI_Evaluation/resubmission_replay/campaign_readiness/switching"
    # The independent reader and other lane can continue CPU work while the
    # producer closure is frozen. They do not execute in any acquisition role.
    files.update(lane / name for name in ("protocol.py", "service.py", "test_protocol.py", "test_service.py", "HANDOFF.md")
                 if (lane / name).is_file())
    for path in (lane / "__init__.py", lane.parent / "__init__.py", lane.parent / "guard.py"):
        if path.is_file():
            files.add(path)
    return sorted(files)


@contextmanager
def configured(spec):
    """All profile mutations are process-local and registered before use."""
    p.validate_scope(spec)
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    # Canonical JSON makes every helper load return fresh mutable metadata.
    import json
    frozen = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    identity = p.fingerprint(spec)
    def loader(path):
        if p.fingerprint(p.read(path)) != identity:
            raise ValueError("switching scope changed inside acquisition")
        return json.loads(frozen)
    originals, boundary = [], {"restored": False}
    try:
        with ExitStack() as stack:
            for obj, name, value in ((public, "PORTS", spec["ports"]),
                (public, "load_protocol", loader), (pilot.scope, "load_protocol", loader),
                (pilot.scope, "protocol", lambda: json.loads(frozen)), (pilot.scope, "SCHEMA", p.SCHEMA)):
                originals.append((obj, name, getattr(obj, name)))
                stack.enter_context(patch.object(obj, name, value))
            yield boundary
    finally:
        boundary.update(restored=all(getattr(obj, name) is original for obj, name, original in originals),
                        checked_bindings=len(originals))


@contextmanager
def runtime_restoration(role):
    """Also restore inherited wrappers if startup/serialization itself raises.

    The inherited worker installs copy hooks before server startup, and the
    client writes its result before restoring its coordinator. This outer
    boundary covers those failure exits without modifying the old helpers.
    """
    saved, originals, boundary = [], [], {"restored": False}
    stack = ExitStack()
    try:
        if role == "worker":
            import torch
            from djinn.server.server import DjinnServer
            from djinn.server.hybrid_executor import HybridExecutor
            from djinn.server.model_cache_v23 import ModelCacheV23
            for obj, name in ((torch.Tensor, "copy_"), (torch.Tensor, "to"),
                    (DjinnServer, "_load_registration_model_sync"),
                    (HybridExecutor, "execute_with_lazy_outputs"),
                    (ModelCacheV23, "retire_ring_model"), (ModelCacheV23, "reactivate_ring_model")):
                original = getattr(obj, name)
                originals.append((obj, name, original))
                stack.enter_context(patch.object(obj, name, original))
        elif role == "client":
            from djinn.core import enhanced_model_manager as managers
            original = managers.get_model_manager
            def observed_manager(*args, **kwargs):
                manager = original(*args, **kwargs)
                coordinator = manager.coordinator
                if coordinator is not None and not any(value[0] is coordinator for value in saved):
                    saved.append((coordinator, coordinator._send_tcp_request))
                return manager
            originals.append((managers, "get_model_manager", original))
            stack.enter_context(patch.object(managers, "get_model_manager", observed_manager))
        else:
            raise ValueError("internal worker or client role required")
        yield boundary
    finally:
        for coordinator, method in saved:
            coordinator._send_tcp_request = method
        stack.close()
        boundary.update(restored=all(getattr(obj, name) is original for obj, name, original in originals)
                        and all(coordinator._send_tcp_request is method for coordinator, method in saved),
                        checked_bindings=len(originals) + len(saved))


@contextmanager
def baseline_lifecycle(out):
    """Observe native image lifecycle, including all final releases."""
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    rows = []
    activate, retire = baseline.HostImage.activate, baseline.HostImage.retire
    def wrapper(method, action):
        def call(image, *args, **kwargs):
            cfg = image.model.config
            row = {"action": action, "name": cfg._name_or_path, "revision": cfg._commit_hash,
                "start_ns": time.monotonic_ns(), "resident_before": image.resident,
                "weight_bytes": image.weight_bytes, "buffer_bytes": image.buffer_bytes,
                "success": False}
            rows.append(row)
            try:
                value = method(image, *args, **kwargs)
                row.update(success=True, result=value)
                return value
            except BaseException as exc:
                row["error"] = repr(exc)
                raise
            finally:
                row.update(end_ns=time.monotonic_ns(), resident_after=image.resident)
        return call
    try:
        with patch.object(baseline.HostImage, "activate", wrapper(activate, "activate")), \
             patch.object(baseline.HostImage, "retire", wrapper(retire, "retire")):
            yield
    finally:
        _write(Path(out) / "baseline_lifecycle.json", {"schema": "r9aj-native-image-lifecycle/1", "events": rows,
            "adapters_restored": baseline.HostImage.activate is activate and baseline.HostImage.retire is retire,
            "scope": "immutable-host image activation/retirement APIs, including terminal releases"})


async def child(role, out):
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    out = Path(out)
    spec = p.load_scope(out / "protocol.json", verify_payloads=False)
    inherited.assert_guard(spec)
    failure, configured_boundary, runtime_boundary = None, None, None
    try:
        with configured(spec) as configured_boundary, runtime_restoration(role) as runtime_boundary:
            code = await pilot.client(out) if role == "client" else await pilot.worker(out)
        if role == "client":
            tail = p.read(out / "client_tail.json")
            used = tail["memory"]["peak_rss_bytes"]
            if type(used) is not int or not 0 < used <= spec["client_host_limit_bytes"]:
                raise RuntimeError("switching client serialization exceeds or lacks its 4GiB cap observation")
        return 0 if code is None else code
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        _write(out / f"adapter_boundary_{role}.json", {"schema": "r9aj-adapter-boundary/1",
            "role": role, "restored": bool(configured_boundary and runtime_boundary
                and configured_boundary["restored"] and runtime_boundary["restored"]),
            "profile_bindings": configured_boundary, "runtime_bindings": runtime_boundary,
            "failure": failure, "end_ns": time.monotonic_ns()})


def public_children(spec, out, *, mode="g50"):
    if mode != "g50":
        raise ValueError("switching is G50 only")
    for port in spec["ports"].values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    env = dict(os.environ, **spec["worker_environment"], PYTHONDONTWRITEBYTECODE="1",
        GENIE_CONTROL_PORT=str(spec["ports"]["control"]), GENIE_DATA_PORT=str(spec["ports"]["data"]),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = {"schema": "r9aj-switching-child-lifecycle/1", "completed": False,
        "start_ns": time.monotonic_ns(), "budgets": {key: spec[key] for key in
            ("registration_timeout_s", "worker_startup_timeout_s", "public_client_timeout_s", "worker_exit_timeout_s")}}
    worker = None
    try:
        with (out / "worker.log").open("x") as log:
            report["worker_start_ns"] = time.monotonic_ns()
            worker = subprocess.Popen([sys.executable, "-B", "-m", MODULE, "worker", "--out", str(out)],
                env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
            report["worker_pid"] = worker.pid
            deadline = time.monotonic() + spec["worker_startup_timeout_s"]
            while not (out / "ready.json").is_file():
                if worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("switching worker startup failed or timed out")
                time.sleep(.1)
            report["worker_ready_ns"] = time.monotonic_ns()
            with (out / "client.log").open("x") as client_log:
                client_env = dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(spec["ports"]["client_control"]),
                                  GENIE_DATA_PORT=str(spec["ports"]["client_data"]))
                report["client_start_ns"] = time.monotonic_ns()
                acquired = subprocess.run([sys.executable, "-B", "-m", MODULE, "client", "--out", str(out)],
                    env=client_env, stdout=client_log, stderr=subprocess.STDOUT, cwd=REPO,
                    timeout=spec["public_client_timeout_s"])
                report.update(client_end_ns=time.monotonic_ns(), client_returncode=acquired.returncode)
            worker.wait(timeout=spec["worker_exit_timeout_s"])
            report.update(worker_end_ns=time.monotonic_ns(), worker_returncode=worker.returncode)
            if acquired.returncode or worker.returncode:
                raise RuntimeError("switching child failed; complete logs retained")
            report["completed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)
        report["end_ns"] = time.monotonic_ns()
        _write(out / "child_lifecycle.json", report)


def run(role, out, scope_path):
    if role not in GPU_ROLES:
        raise ValueError("unknown switching acquisition role")
    spec = p.load_scope(scope_path)
    inherited.assert_guard(spec)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("fresh switching capture required")
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < spec["output_disk_free_required_bytes"]:
        raise RuntimeError("switching output disk below declared free-space requirement")
    with ExitStack() as stack:
        original_capture = inherited.capture_sources
        def captured(destination, path):
            entries = original_capture(destination, path)
            _write(Path(destination) / "driver_preflight.json", {"schema": "r9aj-switching-preflight/1",
                "scope_sha256": p.fingerprint(spec), "out": str(out), "disk_free_bytes": free,
                "required_disk_free_bytes": spec["output_disk_free_required_bytes"],
                "monotonic_ns": time.monotonic_ns(), "scope": "free space observed before capture; not a reservation"})
            return entries
        for name, value in (("p", p), ("MODULE", MODULE), ("source_files", source_files),
                            ("_public_children", public_children), ("capture_sources", captured)):
            stack.enter_context(patch.object(inherited, name, value))
        # run() supplies the immutable-source/checkpoint before/after boundary,
        # failure status, and complete seal. No decode loop is reproduced here.
        if role == "baseline":
            # Lifecycle sidecar must be written before inherited run seals it.
            from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
            original_run = baseline.run_baseline
            def observed(specification, destination):
                with baseline_lifecycle(destination):
                    return original_run(specification, destination)
            stack.enter_context(patch.object(baseline, "run_baseline", observed))
        return inherited.run(role, out, scope_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=GPU_ROLES + ("worker", "client", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        import json
        if args.scope is None:
            raise ValueError("dry-run requires --scope")
        spec = p.load_scope(args.scope, verify_payloads=False)
        print(json.dumps({"gpu_executed": False, "scope_sha256": p.fingerprint(spec), "stage": spec["stage"],
            "requests": spec["pilot_requests"], "budgets": {key: spec[key] for key in
                ("deadline_s", "public_client_timeout_s", "output_disk_free_required_bytes")},
            "predictions": p.predictions(spec), "requires_main_guard": True}))
        return 0
    if args.role in {"worker", "client"}:
        return asyncio.run(child(args.role, args.out))
    if args.scope is None or not args.i_have_gpu_approval:
        raise RuntimeError("explicit scope, main GPU approval and guard required")
    return run(args.role, args.out, args.scope)


if __name__ == "__main__":
    raise SystemExit(main())
