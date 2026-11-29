"""Bounded A40 operator-boundary qualification, not a throughput benchmark.

Run under the repository GPU/host resource locks. Starts an owned production
server process group and two independent CPU-only application processes.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback


def client(address, number, ready, first_closed, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
        from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error

        torch.set_num_threads(1)
        assert not torch.cuda.is_initialized()
        with RemoteTensorSession(address) as session:
            native = torch.arange(256 * 256, dtype=torch.float32).remainder(3).reshape(256, 256)
            w = session.tensor(native, immutable=True)
            x = session.tensor(torch.full((2, 256), float(number + 1)))
            ready.wait(timeout=30)
            initial = session.stats()
            assert initial["shared_bytes"] == native.numel() * 4
            assert initial["shared_storages"] == 1
            assert initial["logical_tensor_bytes"] - initial["unique_tensor_bytes"] == native.numel() * 4
            assert initial["execution_device"] == "cuda:0"
            y = torch.relu(x @ w)
            expected = torch.full((2, 256), float(number + 1)) @ native
            assert torch.equal(y.materialize(), expected)
            view = x.view(256, 2)
            assert view.add_(2) is view
            assert view.storage_id == x.storage_id
            assert torch.equal(x.materialize(), torch.full((2, 256), float(number + 3)))
            assert x.remote_view.version == view.remote_view.version == 1
            destination = session.tensor(torch.zeros(2, 256))
            assert torch.add(x, x, out=destination) is destination
            assert torch.equal(destination.materialize(), torch.full((2, 256), float(2 * (number + 3))))
            try:
                w.t().add_(1)
            except RemoteTensorV2Error as error:
                assert "immutable" in str(error)
            else:
                raise AssertionError("shared mutation accepted")
            private = w.clone()
            private.add_(1)
            assert torch.equal(w.materialize(), native)
            assert torch.equal(private.materialize(), native + 1)
            ready.wait(timeout=30)
            if number == 0:
                session.close()
                first_closed.set()
            else:
                assert first_closed.wait(30)
                assert session.stats()["shared_bytes"] == native.numel() * 4
                assert torch.equal((w + w).materialize(), native * 2)
            result = dict(
                client=number,
                pid=os.getpid(),
                worker_pid=initial["pid"],
                storage_id=w.storage_id,
                shared_bytes=initial["shared_bytes"],
                deduplicated_bytes=initial["logical_tensor_bytes"] - initial["unique_tensor_bytes"],
                execution_device=initial["execution_device"],
                cuda_initialized=torch.cuda.is_initialized(),
                bytes_sent=session.bytes_sent,
                bytes_received=session.bytes_received,
                exact=True,
            )
            assert not result["cuda_initialized"]
        results.put(result)
    except BaseException:
        results.put(dict(client=number, error=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--residency", action="store_true")
    modes.add_argument("--groups", action="store_true")
    modes.add_argument("--retirement", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "djinn").rglob("*.py")) + sorted(Path(__file__).resolve().parent.glob("*.py"))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "source.json").write_text(json.dumps(hashes, indent=2) + "\n")
    with tarfile.open(out / "source.tar.gz", "w:gz") as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(root)))
    env = dict(
        os.environ,
        DJINN_REMOTE_TENSOR="1",
        DJINN_REMOTE_TENSOR_DIAGNOSTICS="1" if args.residency else "0",
        DJINN_REQUEST_LIFETIME_V1="1",
        DJINN_SERIALIZE_GPU_EXECUTION="1",
        PYTHONPATH=str(root),
        PYTHONDONTWRITEBYTECODE="1",
        DJINN_OWNED_QUALIFICATION=str(out.resolve()),
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        sys.executable,
        "-B",
        "-m",
        ("OSDI_Evaluation.remote_tensor.profile_worker" if env.get("DJINN_QUALIFY_COMPONENT_PROFILE")
         else "djinn.server.server_main"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu",
        "0",
    ]
    report = dict(
        command=command, scope="loopback TCP across independent OS processes; actual A40 worker", started=time.time()
    )
    report["selected_environment"] = {
        key: env.get(key)
        for key in (
            "GENIE_VMU_TEXT_CAP_GB",
            "DJINN_REMOTE_TENSOR",
            "DJINN_REMOTE_TENSOR_DIAGNOSTICS",
            "DJINN_REQUEST_LIFETIME_V1",
            "DJINN_SERIALIZE_GPU_EXECUTION",
            "DJINN_HOST_PAYLOAD_LIMIT_BYTES",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS",
            "DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS",
            "DJINN_QUALIFY_IDLE_SECONDS",
            "DJINN_QUALIFY_COMPONENT_PROFILE",
        )
    }
    log = (out / "worker.log").open("w")
    server = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    clients = []
    try:
        deadline = time.monotonic() + 90
        while True:
            if server.poll() is not None:
                raise RuntimeError("worker exited; inspect worker.log")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("worker startup")
                time.sleep(0.1)
        ctx = mp.get_context("spawn")
        ready = ctx.Barrier(2)
        closed = ctx.Event()
        results = ctx.Queue()
        chosen_client = client
        if args.residency:
            from .qualify_residency import client as chosen_client
        if args.groups:
            from .qualify_groups import client as chosen_client
        if args.retirement:
            from .qualify_retirement import client as chosen_client
        for number in range(2):
            p = ctx.Process(target=chosen_client, args=(f"127.0.0.1:{port}", number, ready, closed, results))
            p.start()
            clients.append(p)
        report["clients"] = [results.get(timeout=90) for _ in clients]
        for p in clients:
            p.join(timeout=10)
            assert p.exitcode == 0, report["clients"]
        assert all(x.get("exact") for x in report["clients"])
        assert len({x["worker_pid"] for x in report["clients"]}) == 1
        assert len({x["pid"] for x in report["clients"]}) == 2
        assert len({x["storage_id"] for x in report["clients"]}) == 1
        if args.residency:
            by_client = {item["client"]: item for item in report["clients"]}
            before = by_client[0]["before"]["gpu_allocated_bytes"]
            parked = by_client[1]["all_parked"]["gpu_allocated_bytes"]
            report["live_allocation_reclaimed_bytes"] = before - parked
            assert before - parked >= 8 * 1024**2
        if args.groups:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "OSDI_Evaluation.remote_tensor.qualify_groups",
                    "--native",
                    str(out / "native.json"),
                ],
                cwd=root,
                env=env,
                check=True,
                timeout=45,
            )
            report["native"] = json.loads((out / "native.json").read_text())
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

        with RemoteTensorSession(f"127.0.0.1:{port}") as observer:
            report["after_close"] = observer.stats()
            assert report["after_close"]["unique_tensor_bytes"] == 0
            assert report["after_close"]["shared_bytes"] == 0
            if args.residency or args.retirement:
                from .qualify_residency import resource_snapshot
                report["after_close_inventory"] = resource_snapshot(f"127.0.0.1:{port}", 0, 0)
                last_report = report["after_close_inventory"][-1]
                assert last_report["hbm"]["available"] and last_report["hbm"]["known"]
                assert last_report["storage_inventory"]["providers"]["remote_tensor"]["totals"]["physical_storages"] == 0
        report["source_unchanged"] = all(
            hashlib.sha256((root / p).read_bytes()).hexdigest() == h for p, h in hashes.items()
        )
        assert report["source_unchanged"]
        report["passed"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        report["passed"] = False
        raise
    finally:
        for p in clients:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=5)
        log.close()
        report["finished"] = time.time()
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
