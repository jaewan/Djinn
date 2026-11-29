"""Auditable two-client remote tensor demonstration, not a performance claim.

Run on a separate CPU client host against a named managed-tensor-v1 worker.
The source manifest must be copied from the frozen worker acquisition. Client
Python retains control flow; admitted tensor operations execute on the worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import time
import traceback


def _region(x, w):
    import torch
    for _ in range(8):
        x = torch.relu(x @ w + 1)
    return {"sum": x.sum(), "sample": x[:2, :2], "full": x}


def _client(address, number, control, barrier, first_parked, first_closed,
            results, session_bytes, size):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DJINN_IMPORT_MODE"] = "managed"
    trace = []
    try:
        import torch
        import djinn
        from djinn import RemoteTensorPlan, RemoteTensorSession
        from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
        root = Path(__file__).resolve().parents[2]
        assert Path(djinn.__file__).resolve().is_relative_to(root)
        torch.set_num_threads(1)
        assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
        native = torch.arange(size * size, dtype=torch.float32).remainder(7).reshape(size, size) + number
        weight = torch.eye(size)
        nbytes = native.numel() * native.element_size()
        with RemoteTensorSession(address, timeout=30, expected_max_bytes=session_bytes,
                                 expected_profile="managed-tensor-v1") as session:
            assert session.execution_device.startswith("cuda")
            x = session.tensor(native)
            if number == 0:
                w, capability = session.publish_immutable(weight)
                control.send(capability.to_dict())
            else:
                w = session.attach_shared(control.recv())
            alias = x.t()
            alias.add_(1)
            assert alias.storage_id == x.storage_id
            assert alias.remote_view.version == x.remote_view.version == 1
            assert torch.equal(x.materialize(), native + 1)
            trace.append(dict(action="alias_mutation", version=x.remote_view.version, exact=True))
            out = session.tensor(torch.zeros_like(native))
            out_alias = out.t()
            with session.phase(out, terminal_placement="retain", retire_outputs=True) as phase:
                torch.add(x, w, out=out)
                temporary = out.clone()
                temporary_view = temporary.t()
            assert out.remote_view.version == out_alias.remote_view.version == 1
            assert torch.equal(phase.materialized, native + 1 + weight)
            assert torch.equal(out.materialize(), native + 1 + weight)
            assert torch.equal(out_alias.materialize(), (native + 1 + weight).t())
            sequence = session._sequence
            for retired in (temporary, temporary_view):
                try:
                    retired.materialize()
                except RemoteTensorV2Error:
                    pass
                else:
                    raise AssertionError("retired phase wrapper remained live")
            assert session._sequence == sequence
            session.release(out_alias, out)
            trace.append(dict(action="retained_phase_out_write_and_temporary_retirement",
                              version=1, exact=True))
            immutable_alias = w.t()
            try:
                immutable_alias.add_(1)
            except RemoteTensorV2Error:
                pass
            else:
                raise AssertionError("immutable alias accepted a write")
            finally:
                session.release(immutable_alias)
            clone = w.clone()
            clone.add_(2)
            assert torch.equal(w.materialize(), weight)
            assert torch.equal(clone.materialize(), weight + 2)
            session.release(clone)
            trace.append(dict(action="immutable_alias_refusal_and_clone_isolation", exact=True))
            plan = RemoteTensorPlan.capture(session, _region, x, w)
            started = time.perf_counter()
            observed = plan.observe(session, x, w)
            elapsed = time.perf_counter() - started
            expected = _region(native + 1, weight)
            assert set(observed) == set(expected)
            assert all(torch.equal(observed[key], expected[key]) for key in expected)
            # The remote scalar returns to ordinary Python. A new admitted
            # tensor program is selected without changing the worker service.
            offset = 2 if observed["sum"].item() > size * size * 12 else 3
            changed = RemoteTensorPlan.capture(session, lambda value: (value + offset).sum(), x)
            score = changed.observe(session, x)
            assert torch.equal(score, (native + 1 + offset).sum())
            before = session.stats()
            trace.append(dict(action="client_defined_region", matmuls=8,
                              selected_output_sum=observed["sum"].item(),
                              selected_sample=observed["sample"].tolist(),
                              full_output_sha256=hashlib.sha256(observed["full"].numpy().tobytes()).hexdigest(),
                              full_output_bytes=nbytes,
                              observed_seconds=elapsed, exact=True))
            trace.append(dict(action="python_decision_and_changed_program", offset=offset,
                              score=score.item(), exact=True))
            barrier.wait(30)
            if number == 0:
                parked = session.park()
                assert parked["blocked_shared"] == [w.storage_id]
                assert parked["stats"]["parked_tensor_bytes"] == nbytes
                first_parked.set()
            else:
                assert first_parked.wait(30)
                parked = session.park()
                assert parked["stats"]["resident_tensor_bytes"] == 0
                assert parked["stats"]["parked_tensor_bytes"] == 3 * nbytes
                trace.append(dict(action="all_state_parked", resident_bytes=0,
                                  parked_bytes=3 * nbytes))
            barrier.wait(30)
            if number == 0:
                assert torch.equal(alias.materialize(), (native + 1).t())
                selected = session.stats()
                assert selected["resident_tensor_bytes"] == nbytes
                assert selected["parked_tensor_bytes"] == 2 * nbytes
                trace.append(dict(action="dependency_only_restore", resident_bytes=nbytes,
                                  parked_bytes=2 * nbytes, exact=True))
                session.close()
                first_closed.set()
            else:
                assert first_closed.wait(30)
                assert torch.equal(w.materialize(), weight)
                assert torch.equal(alias.materialize(), (native + 1).t())
                x.add_(1)
                assert alias.remote_view.version == x.remote_view.version == 2
                assert torch.equal(x.materialize(), native + 2)
                trace.append(dict(action="surviving_owner_after_peer_close", version=2, exact=True))
            assert not torch.cuda.is_initialized()
            assert not any(name.startswith("djinn.server") for name in sys.modules)
            result = dict(client=number, client_hostname=socket.gethostname(), client_pid=os.getpid(),
                          worker_pid=before["pid"], execution_device=session.execution_device,
                          deployment_profile=session.deployment_profile["name"],
                          shared_storage_id=w.storage_id, cuda_initialized=False,
                          torch=torch.__version__, trace=trace, exact=True)
        results.put(result)
    except BaseException:
        barrier.abort()
        first_parked.set()
        first_closed.set()
        results.put(dict(client=number, exact=False, trace=trace, error=traceback.format_exc()))
        raise
    finally:
        control.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--session-bytes", type=int, default=16 * 1024**2)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.size <= 256 or args.session_bytes < 16 * 1024**2:
        parser.error("bounded demo requires size<=256 and at least16MiB/session")
    root = Path(__file__).resolve().parents[2]
    raw = args.source_manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_source_sha256:
        parser.error("source manifest identity mismatch")
    hashes = json.loads(raw)
    mismatches = [name for name, digest in hashes.items()
                  if not (root / name).is_file()
                  or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    if mismatches:
        parser.error(f"source differs: {mismatches}")
    os.environ.update(CUDA_VISIBLE_DEVICES="", DJINN_IMPORT_MODE="managed")
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    results, barrier = ctx.Queue(), ctx.Barrier(2)
    parked, closed = ctx.Event(), ctx.Event()
    parents, processes = [], []
    rows = []
    passed = False
    try:
        for number in range(2):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_client, args=(args.address, number, child, barrier,
                parked, closed, results, args.session_bytes, args.size))
            process.start()
            child.close()
            parents.append(parent)
            processes.append(process)
        if not parents[0].poll(30):
            raise TimeoutError("immutable publication did not complete")
        # Capabilities delegate attach authority; never write the live token.
        parents[1].send(parents[0].recv())
        for _ in processes:
            rows.append(results.get(timeout=90))
        for process in processes:
            process.join(10)
        assert all(row.get("exact") for row in rows), rows
        assert all(process.exitcode == 0 for process in processes)
        assert len({row["client_pid"] for row in rows}) == 2
        assert len({row["worker_pid"] for row in rows}) == 1
        assert len({row["shared_storage_id"] for row in rows}) == 1
        from djinn import RemoteTensorSession
        with RemoteTensorSession(args.address, expected_max_bytes=args.session_bytes,
                                 expected_profile="managed-tensor-v1") as observer:
            final = observer.stats()
            assert final["unique_tensor_bytes"] == final["host_reserved_bytes"] == 0
        passed = True
    finally:
        for parent in parents:
            parent.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
        unchanged = all((root / name).is_file() and
                        hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
                        for name, digest in hashes.items())
        report = dict(passed=passed and unchanged, source_unchanged=unchanged,
                      source_manifest_sha256=args.expected_source_sha256,
                      driver_hostname=socket.gethostname(), address=args.address,
                      clients=sorted(rows, key=lambda row: row["client"]),
                      limits="Remote tensor subset, explicit region capture; not general PyTorch or application performance.")
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    if not passed or not unchanged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
