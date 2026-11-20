"""Client program for --residency: independent clients, alias and allocation gates."""

import os
import time
import traceback


def resource_snapshot(address, resident_bytes, parked_bytes):
    """Read the production RESOURCE_REPORT wire outside measured intervals."""
    import socket
    import struct
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType

    body = SecureSerializer.serialize_request({"type": "RESOURCE_REPORT"})
    host, port = address.rsplit(":", 1)
    # Renewal may briefly hold inventory metadata. Preserve every response;
    # bounded retry only an explicitly incomplete observational snapshot.
    observations = []
    for _ in range(5):
        deadline = time.monotonic() + 10
        with socket.create_connection((host, int(port)), timeout=10) as sock:
            def exact(size):
                data = bytearray()
                while len(data) < size:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("resource inventory deadline")
                    sock.settimeout(left)
                    chunk = sock.recv(size - len(data))
                    if not chunk:
                        raise EOFError("resource inventory response lost")
                    data.extend(chunk)
                return bytes(data)
            sock.sendall(bytes([MessageType.RESOURCE_REPORT]) + struct.pack(">Q", len(body)) + body)
            kind, size = exact(1)[0], struct.unpack(">Q", exact(8))[0]
            assert kind == MessageType.RESOURCE_REPORT and size <= 16 * 1024**2
            report = SecureSerializer.deserialize_response(exact(size))
        assert report["status"] == "success" and report["schema"] == "djinn.worker-resource/v1"
        observations.append(report)
        owner = report["storage_inventory"]["providers"]["remote_tensor"]
        if owner["complete"] and report["storage_inventory"]["complete"]:
            for family in ("vmu", "models", "kv"):
                assert report["storage_inventory"]["providers"][family]["complete"]
            totals = owner["totals"]
            assert totals["resident_bytes"] == resident_bytes, totals
            assert totals["parked_bytes"] == parked_bytes, totals
            assert totals["physical_bytes"] == resident_bytes + parked_bytes, totals
            assert sum(row["pinned_host_bytes"] + row["pageable_host_bytes"]
                       for row in owner["storages"] if row["residency"] == "parked") == parked_bytes
            if owner["execution_device"].startswith("cuda"):
                assert totals["pinned_host_bytes"] + totals["pageable_host_bytes"] == parked_bytes, totals
            return observations
        time.sleep(.01)
    raise AssertionError("resource inventory never produced a complete sample: " + repr([
        {name: {key: value for key, value in sample.items() if key in ("complete", "reason", "error_type")}
         for name, sample in report["storage_inventory"]["providers"].items()}
        for report in observations]))


def client(address, number, ready, first_closed, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    diagnostics = None
    s = None
    try:
        import torch
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

        if os.environ.get("DJINN_QUALIFY_RENEWAL_DIAGNOSTICS") == "1":
            import contextvars
            import threading
            import djinn.frontend.core.remote_tensor_rpc as rpc
            diagnostics = {"schema": "renewal-client-diagnostic/1", "rows": [], "dropped": 0}
            lock = threading.Lock()
            current_op = contextvars.ContextVar("qualification_operation", default="unknown")

            def health(endpoint):
                if endpoint is None:
                    return None
                with endpoint._lock:
                    return dict(health=endpoint._health, terminal=endpoint.terminal,
                                deadline_slack_seconds=endpoint._deadline-time.monotonic())

            def diagnostic_snapshot():
                with lock:
                    return dict(diagnostics, rows=[dict(row) for row in diagnostics["rows"]])

            def begin(kind, op):
                with lock:
                    if len(diagnostics["rows"]) >= 512:
                        diagnostics["dropped"] += 1
                        return None
                    row = dict(kind=kind, op=op, start_ns=time.monotonic_ns())
                    diagnostics["rows"].append(row)
                    return row

            original_exchange = rpc._exchange
            def exchange(*args, **kwargs):
                row = begin("exchange", current_op.get())
                try:
                    result = original_exchange(*args, **kwargs)
                    if row is not None and isinstance(result[0], dict):
                        row["status"] = result[0].get("status")
                        row["code"] = result[0].get("code")
                        row["renewed"] = result[0].get("renewed")
                    return result
                except BaseException as error:
                    if row is not None:
                        row["error_type"] = type(error).__name__
                    raise
                finally:
                    if row is not None:
                        row["end_ns"] = time.monotonic_ns()
            rpc._exchange = exchange

            original_call = RemoteTensorSession._call
            def call(client, op, **fields):
                token = current_op.set(op)
                row = begin("call", op)
                try:
                    return original_call(client, op, **fields)
                except BaseException as error:
                    if row is not None:
                        row["error_type"] = type(error).__name__
                        row["lease"] = health(getattr(client, "_lease_endpoint", None))
                    raise
                finally:
                    if row is not None:
                        row["end_ns"] = time.monotonic_ns()
                    current_op.reset(token)
            RemoteTensorSession._call = call

            original_renew = rpc._RemoteLeaseEndpoint.renew
            async def renew(endpoint):
                token = current_op.set("renew")
                row = begin("renew", "renew")
                try:
                    return await original_renew(endpoint)
                finally:
                    if row is not None:
                        row["end_ns"] = time.monotonic_ns()
                        row["lease"] = health(endpoint)
                    current_op.reset(token)
            rpc._RemoteLeaseEndpoint.renew = renew

        torch.set_num_threads(1)
        shared = torch.arange(1024 * 1024, dtype=torch.float32).remainder(3).reshape(1024, 1024)
        private = torch.arange(512 * 1024, dtype=torch.float32).reshape(512, 1024) + number
        with RemoteTensorSession(address) as s:
            w = s.tensor(shared, immutable=True)
            x = s.tensor(private)
            view = x.t()
            sliced = x[4:8]
            ready.wait(30)
            before = s.stats()
            result = dict(
                client=number, pid=os.getpid(), worker_pid=before["pid"], storage_id=w.storage_id, before=before
            )
            if number == 0:
                start = time.perf_counter()
                first = s.park()
                result["first_park_seconds"] = time.perf_counter() - start
                assert first["blocked_shared"] == [w.storage_id]
                assert first["stats"]["parked_tensor_bytes"] == 2 * 1024**2
                assert first["stats"]["resident_tensor_bytes"] == 6 * 1024**2
                result["first_park"] = first
            ready.wait(30)
            if number == 1:
                start = time.perf_counter()
                second = s.park()
                result["all_park_seconds"] = time.perf_counter() - start
                assert not second["failed_storages"]
                assert second["stats"]["parked_tensor_bytes"] == 8 * 1024**2
                assert second["stats"]["resident_tensor_bytes"] == 0
                assert second["stats"]["host_reserved_bytes"] == 8 * 1024**2
                result["all_parked"] = second["stats"]
                result["all_parked_inventory"] = resource_snapshot(address, 0, 8 * 1024**2)
            ready.wait(30)
            if number == 0:
                start = time.perf_counter()
                assert torch.equal(sliced.materialize(), private[4:8])
                result["restore_and_materialize_seconds"] = time.perf_counter() - start
                selected = s.stats()
                result["private_only_resumed"] = selected
                assert selected["resident_tensor_bytes"] == 2 * 1024**2
                assert selected["parked_tensor_bytes"] == selected["host_reserved_bytes"] == 6 * 1024**2
                result["private_only_inventory"] = resource_snapshot(address, 2 * 1024**2, 6 * 1024**2)
                assert torch.equal(view.materialize(), private.t())
                assert x.remote_view.version == view.remote_view.version == 0
                assert torch.equal(w.materialize(), shared)
                resumed = s.stats()
                result["resumed"] = resumed
                assert resumed["resident_tensor_bytes"] == 6 * 1024**2
                assert resumed["parked_tensor_bytes"] == resumed["host_reserved_bytes"] == 2 * 1024**2
                result["shared_resumed_inventory"] = resource_snapshot(address, 6 * 1024**2, 2 * 1024**2)
                assert view.add_(2) is view
                assert torch.equal(x.materialize(), private + 2)
                s.park()
                s.close()
                first_closed.set()
            else:
                assert first_closed.wait(30)
                after = s.stats()
                result["after_other_close"] = after
                assert after["parked_tensor_bytes"] == 6 * 1024**2
                assert after["host_reserved_bytes"] == 6 * 1024**2
                assert after["resident_tensor_bytes"] == 0
                assert torch.equal(view.materialize(), private.t())
                selected = s.stats()
                result["survivor_private_only_resumed"] = selected
                assert selected["resident_tensor_bytes"] == 2 * 1024**2
                assert selected["parked_tensor_bytes"] == selected["host_reserved_bytes"] == 4 * 1024**2
                result["survivor_private_inventory"] = resource_snapshot(address, 2 * 1024**2, 4 * 1024**2)
                assert torch.equal(w.materialize(), shared)
                result["survivor_shared_inventory"] = resource_snapshot(address, 6 * 1024**2, 0)
                assert torch.equal((w + w).materialize(), shared * 2)
                s.park()
            result.update(
                exact=True,
                cuda_initialized=torch.cuda.is_initialized(),
                bytes_sent=s.bytes_sent,
                bytes_received=s.bytes_received,
            )
            assert not result["cuda_initialized"]
        if diagnostics is not None:
            result["renewal_diagnostics"] = diagnostic_snapshot()
        results.put(result)
    except BaseException:
        failure = dict(client=number, error=traceback.format_exc())
        if diagnostics is not None:
            failure["renewal_diagnostics"] = diagnostic_snapshot()
            failure["lease_at_exception"] = health(getattr(s, "_lease_endpoint", None))
        results.put(failure)
        raise
