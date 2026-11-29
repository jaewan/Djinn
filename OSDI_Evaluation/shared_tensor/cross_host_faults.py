"""Cross-host remote-tensor lifecycle controls; run after primary acquisitions."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import struct
import threading
import time
import traceback

from OSDI_Evaluation.shared_tensor.run import freeze_source, source_manifest_sha256


def _exact(sock, size):
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise EOFError("connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


class OneShotFaultProxy:
    """Frame-aware proxy that affects one selected operation exactly once."""
    def __init__(self, upstream, operation, action, delay_seconds=0):
        host, port = upstream.rsplit(":", 1)
        self.upstream = (host, int(port))
        self.operation, self.action = operation, action
        self.delay_seconds = delay_seconds
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.listener.settimeout(.2)
        self.address = f"127.0.0.1:{self.listener.getsockname()[1]}"
        self.stop_event = threading.Event()
        self.triggered = threading.Event()
        self.lock = threading.Lock()
        self.target_count = 0
        self.upstream_attempts = {}
        self.dropped_outcomes = []
        self.response_headers_seen = {}
        self.active_sockets = set()
        self.errors = []
        self.delivery = {}
        self.threads = []
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _accept(self):
        while not self.stop_event.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            thread = threading.Thread(target=self._handle, args=(client,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def _handle(self, client):
        worker = None
        target = False
        side = "downstream_request"
        try:
            with self.lock:
                self.active_sockets.add(client)
            if self.stop_event.is_set():
                return
            header = _exact(client, 9)
            body = _exact(client, struct.unpack(">Q", header[1:])[0])
            from djinn.core.remote_tensor_contract import peek_remote_tensor_metadata
            metadata = peek_remote_tensor_metadata(body)
            operation = metadata.get("op") if metadata else None
            with self.lock:
                self.upstream_attempts[operation] = self.upstream_attempts.get(operation, 0) + 1
                target = operation == self.operation and self.target_count == 0
                if target:
                    self.target_count += 1
            upstream_timeout = 30
            side = "upstream_connect"
            with socket.create_connection(self.upstream, timeout=upstream_timeout) as worker:
                with self.lock:
                    self.active_sockets.add(worker)
                if self.stop_event.is_set():
                    return
                if target and self.action == "slow":
                    self.delivery["receive_buffer_bytes"] = worker.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                side = "upstream_request"
                worker.sendall(header + body)
                side = "upstream_header"
                response_header = _exact(worker, 9)
                with self.lock:
                    self.response_headers_seen[operation] = self.response_headers_seen.get(operation, 0) + 1
                if target and self.action == "slow":
                    self.delivery.update(proxy_header_monotonic=time.monotonic(),
                                         expected_body_bytes=struct.unpack(">Q", response_header[1:])[0],
                                         upstream_body_bytes=0, downstream_body_bytes=0,
                                         pause_started_monotonic=time.monotonic())
                if target:
                    # A selected request alone does not witness output ready
                    # for a delayed reader. Start the control after its header.
                    self.triggered.set()
                if target and self.action == "slow":
                    if self.stop_event.wait(self.delay_seconds):
                        self.delivery["abort_side"] = "proxy_teardown"
                        return
                    self.delivery["pause_ended_monotonic"] = time.monotonic()
                    side = "downstream_header"
                    client.sendall(response_header)
                    self.delivery["downstream_header_forwarded_monotonic"] = time.monotonic()
                    remaining = self.delivery["expected_body_bytes"]
                    while remaining:
                        side = "upstream_body"
                        chunk = worker.recv(min(1024 * 1024, remaining))
                        if not chunk:
                            raise EOFError("upstream response truncated")
                        self.delivery["upstream_body_bytes"] += len(chunk)
                        side = "downstream_body"
                        client.sendall(chunk)
                        self.delivery["downstream_body_bytes"] += len(chunk)
                        remaining -= len(chunk)
                    self.delivery["proxy_body_forwarded_monotonic"] = time.monotonic()
                    return
                response_body = _exact(worker, struct.unpack(">Q", response_header[1:])[0])
                if target and self.action == "drop":
                    from djinn.core.secure_serializer import SecureSerializer
                    metadata = SecureSerializer.peek_metadata(response_body) or {}
                    # Retain only outcome evidence, never session tokens.
                    with self.lock:
                        self.dropped_outcomes.append({key: metadata.get(key) for key in (
                            "status", "commit_state", "completion_state", "worker_health",
                            "request_consumed", "outcome_identity",
                        )})
                else:
                    client.sendall(response_header + response_body)
        except (EOFError, OSError) as error:
            if target and self.action == "slow":
                self.delivery.update(exception_side=side, exception_type=type(error).__name__,
                                     exception_message=str(error), exception_monotonic=time.monotonic())
        except BaseException:
            with self.lock:
                self.errors.append(traceback.format_exc())
        finally:
            with self.lock:
                self.active_sockets.discard(client)
                self.active_sockets.discard(worker)
            try:
                client.close()
            except OSError:
                pass

    def traffic_snapshot(self):
        with self.lock:
            return dict(upstream_attempts=dict(self.upstream_attempts),
                        selected_requests=self.target_count,
                        response_headers_seen=dict(self.response_headers_seen),
                        dropped_outcomes=list(self.dropped_outcomes), delivery=dict(self.delivery))

    def close(self, *, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 4
        self.stop_event.set()
        self.listener.close()
        self.thread.join(timeout=max(0, deadline - time.monotonic()))
        # An abandoned materialization can leave the proxy draining a tiny
        # receive window. Retire these owned sockets before joining handlers.
        with self.lock:
            sockets = tuple(self.active_sockets)
        for connection in sockets:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        for thread in self.threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        if self.thread.is_alive() or any(thread.is_alive() for thread in self.threads):
            raise RuntimeError("fault proxy did not stop its owned connections")
        if self.errors:
            raise RuntimeError("fault proxy failed:\n" + "\n".join(self.errors))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _orphan(address, expected_max_bytes, channel, expected_profile):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    session = RemoteTensorSession(address, expected_max_bytes=expected_max_bytes,
                                  expected_profile=expected_profile)
    session.tensor(torch.ones(1024))
    channel.send(dict(session_id=session.session_id,
                      cuda_initialized=torch.cuda.is_initialized()))
    # Keep renewal and backing alive until the parent has witnessed custody.
    if channel.recv() != "exit_without_close":
        raise RuntimeError("invalid orphan exit command")
    channel.close()
    os._exit(0)


def observer_bytes(address, expected_max_bytes, expected_profile=None):
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    with RemoteTensorSession(address, expected_max_bytes=expected_max_bytes,
                             expected_profile=expected_profile) as observer:
        return observer.stats()["unique_tensor_bytes"]


def orphan_expiry(address, expected_max_bytes, lease_seconds, timeout, *, expected_profile=None):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    process = ctx.Process(target=_orphan, args=(address, expected_max_bytes, child, expected_profile))
    process.start()
    child.close()
    try:
        if not parent.poll(30):
            raise TimeoutError("orphan client setup")
        identity = parent.recv()
        initial = observer_bytes(address, expected_max_bytes, expected_profile)
        if identity["cuda_initialized"] or initial != 1024 * 4:
            raise AssertionError(f"orphan live backing was not witnessed: {identity}, {initial}")
        parent.send("exit_without_close")
        process.join(10)
        if process.exitcode != 0:
            raise RuntimeError(f"invalid orphan client exit: {process.exitcode}, {identity}")
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(10)
    started = time.monotonic()
    deadline = started + max(timeout, lease_seconds + 10)
    samples = []
    while True:
        value = observer_bytes(address, expected_max_bytes, expected_profile)
        samples.append(dict(elapsed_seconds=time.monotonic() - started,
                            unique_tensor_bytes=value))
        if value == 0:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"orphan backing not reclaimed: {value}")
        time.sleep(.2)
    return dict(mode="orphan_expiry", passed=True, identity=identity,
                live_backing_witnessed=True,
                initial_unique_tensor_bytes=initial, samples=samples)


def ambiguous_group(address, expected_max_bytes, *, expected_profile=None, retained_phase=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
    error = None
    retry_error = None
    operation = "phase" if retained_phase else "group"
    with OneShotFaultProxy(address, operation, "drop") as proxy:
        session = RemoteTensorSession(proxy.address, expected_max_bytes=expected_max_bytes,
                                      expected_profile=expected_profile)
        try:
            x = session.tensor(torch.ones(16))
            w = session.tensor(torch.ones(16), immutable=True)
            def mutate():
                context = (session.phase(x, terminal_placement="retain", retire_outputs=True)
                           if retained_phase else session.group())
                with context:
                    x.add_(w)
            try:
                mutate()
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            if error is None or not session._ambiguous or proxy.target_count != 1:
                raise AssertionError((error, session._ambiguous, proxy.target_count))
            before_retry = proxy.traffic_snapshot()
            dropped = before_retry["dropped_outcomes"]
            expected_identity = dict(session_id=session.session_id, epoch=session.epoch,
                                     sequence=session._sequence - 1,
                                     worker_epoch=session._credentials["worker_epoch"])
            if (before_retry["upstream_attempts"].get(operation) != 1 or len(dropped) != 1
                    or dropped[0].get("outcome_identity") != expected_identity
                    or any(dropped[0].get(key) != value for key, value in (
                        ("status", "success"), ("commit_state", "committed"),
                        ("completion_state", "completed"), ("worker_health", "usable"),
                        ("request_consumed", True)))):
                raise AssertionError(f"committed response loss was not witnessed: {before_retry}")
            try:
                mutate()
            except RemoteTensorV2Error as failure:
                retry_error = f"{type(failure).__name__}: {failure}"
            eager_error = None
            try:
                x.add_(w)
            except RemoteTensorV2Error as failure:
                eager_error = f"{type(failure).__name__}: {failure}"
            after_retry = proxy.traffic_snapshot()
            if (retry_error is None or eager_error is None
                    or after_retry["upstream_attempts"].get(operation) != 1
                    or after_retry["upstream_attempts"].get("execute", 0)):
                raise AssertionError(f"ambiguous follow-up was not refused locally: {after_retry}")
        finally:
            session.close()
    remaining = observer_bytes(address, expected_max_bytes, expected_profile)
    if remaining:
        raise AssertionError(f"ambiguous session cleanup retained {remaining} bytes")
    return dict(mode="ambiguous_retain" if retained_phase else "ambiguous_group", passed=True,
                injected_responses=len(after_retry["dropped_outcomes"]),
                upstream_group_attempts=after_retry["upstream_attempts"].get("group", 0),
                upstream_phase_attempts=after_retry["upstream_attempts"].get("phase", 0),
                upstream_execute_attempts=after_retry["upstream_attempts"].get("execute", 0),
                committed_reply_loss_witnessed=True, followup_locally_refused=True,
                replayed=after_retry["upstream_attempts"][operation] > 1,
                client_error=error, followup_error=retry_error,
                eager_followup_error=eager_error,
                dropped_outcomes=after_retry["dropped_outcomes"],
                remaining_tensor_bytes=remaining)


def _legacy_slow_consumer(address, expected_max_bytes, delay_seconds, *, expected_profile=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
    with OneShotFaultProxy(address, "materialize", "slow", delay_seconds) as proxy:
        session = RemoteTensorSession(proxy.address, timeout=delay_seconds + 8,
                                      expected_max_bytes=expected_max_bytes,
                                      expected_profile=expected_profile)
        try:
            value = session.tensor(torch.ones(2048, 2048))
            result, errors = [], []
            def materialize():
                try:
                    result.append(value.materialize())
                except BaseException as error:
                    errors.append(error)
            thread = threading.Thread(target=materialize)
            thread.start()
            if not proxy.triggered.wait(10):
                raise TimeoutError("slow materialization was not observed")
            started = time.monotonic()
            control_bytes = observer_bytes(address, expected_max_bytes, expected_profile)
            control_seconds = time.monotonic() - started
            thread.join(delay_seconds + 15)
            if thread.is_alive() or len(errors) + len(result) != 1:
                raise RuntimeError((thread.is_alive(), errors, len(result)))
            if result and not torch.equal(result[0], torch.ones(2048, 2048)):
                raise AssertionError("slow consumer received incorrect output")
            delivery_error = None
            if errors:
                failure = errors[0]
                if isinstance(failure, (EOFError, TimeoutError, ConnectionError, OSError)):
                    category = "transport_failure"
                elif isinstance(failure, RemoteTensorV2Error):
                    category = "remote_tensor_error"
                else:
                    raise RuntimeError("unexpected slow-consumer delivery failure") from failure
                delivery_error = dict(category=category, type=type(failure).__name__, message=str(failure))
            if control_seconds > 2:
                raise AssertionError(f"slow consumer blocked control plane for {control_seconds}s")
        finally:
            session.close()
    remaining = observer_bytes(address, expected_max_bytes, expected_profile)
    if remaining:
        raise AssertionError(f"slow consumer cleanup retained {remaining} bytes")
    return dict(mode="slow_consumer", passed=True, qualification="control_liveness_only",
                delay_seconds=delay_seconds, response_header_witnessed=True,
                control_liveness=True,
                control_seconds=control_seconds, control_unique_tensor_bytes=control_bytes,
                delivered=bool(result), delivery_correct=True if result else None,
                client_error=delivery_error,
                remaining_tensor_bytes=remaining)


DELIVERY_SCHEMA = "djinn.slow-consumer-delivery/2"


@contextmanager
def _client_receipt_trace(rpc, trace, target_thread):
    """Qualification-only socket delegation; never alter the production exchange."""
    original = rpc.connect_with_deadline

    class Socket:
        def __init__(self, connection):
            self.connection = connection
            self.header = bytearray()

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def __enter__(self):
            self.connection.__enter__()
            return self

        def __exit__(self, *args):
            return self.connection.__exit__(*args)

        def recv_into(self, buffer):
            count = self.connection.recv_into(buffer)
            now = time.monotonic()
            header_count = min(count, 9 - len(self.header))
            self.header.extend(memoryview(buffer)[:header_count])
            if len(self.header) == 9 and "client_header_monotonic" not in trace:
                trace.update(client_header_monotonic=now,
                             expected_body_bytes=struct.unpack(">Q", self.header[1:])[0])
            trace["body_bytes"] = trace.get("body_bytes", 0) + count - header_count
            if count:
                trace["last_progress_monotonic"] = now
            if trace.get("body_bytes") == trace.get("expected_body_bytes"):
                trace["client_full_body_monotonic"] = now
            return count

    def connect(*args, **kwargs):
        connection = original(*args, **kwargs)
        return Socket(connection) if threading.get_ident() == target_thread[0] else connection

    rpc.connect_with_deadline = connect
    try:
        yield
    finally:
        rpc.connect_with_deadline = original


def _output_ledger(address, timeout):
    from djinn.frontend.core.remote_tensor_rpc import _exchange
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType
    response, _, _ = _exchange(address, SecureSerializer.serialize_request({}), timeout,
                              message_type=MessageType.RESOURCE_REPORT, max_response=4 * 1024**2)
    budget = response["host_payload_budget"]
    return dict(budget["categories"].get("remote_tensor_output", {}))


def _close_session_before(session, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not session._lock.acquire(timeout=remaining):
        raise TimeoutError("slow-consumer cleanup unconfirmed: session lock")
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("slow-consumer cleanup unconfirmed: close deadline")
        session.timeout = remaining
        session.close()
    finally:
        session._lock.release()


def slow_consumer(address, expected_max_bytes, delay_seconds, *, expected_profile=None,
                  require_delivery=False):
    if type(require_delivery) is not bool:
        raise ValueError("require_delivery must be boolean")
    if not require_delivery:
        return _legacy_slow_consumer(address, expected_max_bytes, delay_seconds,
                                     expected_profile=expected_profile)
    if delay_seconds != 3:
        raise ValueError("strict delivery requires the fixed three-second pause")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import djinn.frontend.core.remote_tensor_rpc as rpc
    proxy = OneShotFaultProxy(address, "materialize", "slow", 3)
    session = observer = None
    thread = None
    result, failures, trace = [], [], {}
    target_thread = [None]
    report = dict(schema=DELIVERY_SCHEMA, mode="slow_consumer", require_delivery=True,
                  qualification="exact_delivery_and_control_liveness", passed=False,
                  receipt_timeout_seconds=30, teardown_timeout_seconds=10,
                  delay_seconds=3, client_receipt=trace, cleanup_confirmed=False,
                  delivered=False, delivery_correct=None, control_liveness=False)
    failure = None
    baseline = None
    try:
        session = rpc.RemoteTensorSession(proxy.address, timeout=30,
                                         expected_max_bytes=expected_max_bytes,
                                         expected_profile=expected_profile)
        observer = rpc.RemoteTensorSession(address, timeout=2,
                                          expected_max_bytes=expected_max_bytes,
                                          expected_profile=expected_profile)
        epoch = observer.stats()["worker_epoch"]
        baseline = _output_ledger(address, 2)
        value = session.tensor(torch.ones(2048, 2048))
        def materialize():
            target_thread[0] = threading.get_ident()
            try:
                result.append(value.materialize())
            except BaseException as error:
                failures.append(error)
                trace.update(exception_side="client_receive_or_decode", exception_type=type(error).__name__,
                             exception_message=str(error))
        with _client_receipt_trace(rpc, trace, target_thread):
            report["receipt_started_monotonic"] = time.monotonic()
            receipt_deadline = report["receipt_started_monotonic"] + 30
            thread = threading.Thread(target=materialize, daemon=True)
            thread.start()
            if not proxy.triggered.wait(min(10, max(0, receipt_deadline - time.monotonic()))):
                raise TimeoutError("slow materialization header not witnessed")
            report["response_header_witnessed"] = True
            control_started = time.monotonic()
            control = observer.stats()
            control_ended = time.monotonic()
            report.update(control_started_monotonic=control_started, control_ended_monotonic=control_ended,
                          control_seconds=control_ended-control_started,
                          control_unique_tensor_bytes=control["unique_tensor_bytes"],
                          worker_epoch_before=epoch, worker_epoch_during=control["worker_epoch"])
            thread.join(max(0, receipt_deadline - time.monotonic()))
            if thread.is_alive():
                # Closing the proxy's owned sockets retires the pending client exchange;
                # this is failure cleanup, never an extra receipt opportunity.
                with proxy.lock:
                    for connection in tuple(proxy.active_sockets):
                        try:
                            connection.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                raise TimeoutError("strict slow-consumer receipt deadline exceeded")
            if failures:
                raise AssertionError("strict slow-consumer output was not delivered") from failures[0]
            report["delivered"] = len(result) == 1
            if len(result) != 1 or not torch.equal(result[0], torch.ones(2048, 2048)):
                raise AssertionError("slow consumer received incorrect output")
            delivery = proxy.traffic_snapshot()["delivery"]
            if not (delivery["pause_started_monotonic"] <= control_started <= control_ended
                    <= delivery["pause_ended_monotonic"] and control_ended-control_started <= 2):
                raise AssertionError("control exchange did not complete within the pause/two-second bound")
            if (control["worker_epoch"] != epoch or trace.get("body_bytes") != delivery["expected_body_bytes"]
                    or "client_full_body_monotonic" not in trace):
                raise AssertionError("worker incarnation or exact receipt telemetry changed")
            if trace["client_full_body_monotonic"] > receipt_deadline:
                raise TimeoutError("strict full-body receipt exceeded deadline")
            after_epoch = observer.stats()["worker_epoch"]
            report["worker_epoch_after"] = after_epoch
            if after_epoch != epoch:
                raise AssertionError("worker incarnation changed after delivery")
            report.update(delivered=True, delivery_correct=True, control_liveness=True,
                          response_header_witnessed=True, passed=True)
    except BaseException as error:
        failure = error
        report.update(failure_type=type(error).__name__, failure_message=str(error))
    finally:
        cleanup_deadline = time.monotonic() + 10
        cleanup_errors = []
        if thread is not None and thread.is_alive():
            # Retire the pending exchange before trying to acquire its session
            # lock. Keep the listener available for authenticated close retry.
            with proxy.lock:
                sockets = tuple(proxy.active_sockets)
            for connection in sockets:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            thread.join(max(0, cleanup_deadline-time.monotonic()))
            if thread.is_alive():
                cleanup_errors.append(TimeoutError("materializer cleanup unconfirmed"))
        for owner in (session, observer):
            if owner is None:
                continue
            if owner is observer and session is not None and getattr(session, "_closed", False):
                try:
                    remaining = cleanup_deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("retained-owner cleanup observation deadline")
                    observer.timeout = remaining
                    final_stats = observer.stats()
                    report.update(remaining_tensor_bytes=final_stats["unique_tensor_bytes"],
                                  worker_epoch_after_close=final_stats["worker_epoch"])
                    if final_stats["unique_tensor_bytes"] or final_stats["worker_epoch"] != epoch:
                        raise AssertionError("retained owner or worker incarnation changed at close")
                except BaseException as error:
                    cleanup_errors.append(error)
            try:
                _close_session_before(owner, cleanup_deadline)
            except BaseException as error:
                cleanup_errors.append(error)
        try:
            proxy.close(deadline=cleanup_deadline)
        except BaseException as error:
            cleanup_errors.append(error)
        if baseline is not None:
            try:
                while True:
                    remaining = cleanup_deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("output-owner cleanup observation deadline")
                    after = _output_ledger(address, remaining)
                    report.update(worker_output_ledger_before=baseline, worker_output_ledger_after=after)
                    # Pending output reservations are charges rather than payload/RSS.
                    if all(after.get(key, 0) == baseline.get(key, 0) for key in
                           ("pending_bytes", "owned_storage_bytes", "quota_reserved_bytes", "leases")):
                        break
                    time.sleep(min(.01, max(0, cleanup_deadline-time.monotonic())))
            except BaseException as error:
                cleanup_errors.append(error)
        report["cleanup_ended_monotonic"] = time.monotonic()
        if report["cleanup_ended_monotonic"] > cleanup_deadline:
            cleanup_errors.append(TimeoutError("absolute cleanup deadline exceeded"))
        report["cleanup_confirmed"] = not cleanup_errors
        if cleanup_errors:
            report.update(passed=False, cleanup_errors=[f"{type(error).__name__}: {error}"
                                                       for error in cleanup_errors])
            if failure is None:
                failure = cleanup_errors[0]
        report["proxy_delivery"] = proxy.traffic_snapshot()["delivery"]
        report["supervisor_reservations"] = "requires isolated launcher observation; not inferred from tensor inventory"
    if failure is not None:
        failure.delivery_report = report
        raise failure
    return report




def worker_shutdown(address, expected_max_bytes, timeout, *, expected_profile=None):
    """Wait for an operator to terminate the worker and time client detection."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    session = RemoteTensorSession(address, timeout=min(5, timeout),
                                  expected_max_bytes=expected_max_bytes,
                                  expected_profile=expected_profile)
    value = session.tensor(torch.ones(1024))
    if not torch.equal(value.materialize(), torch.ones(1024)):
        raise AssertionError("worker-shutdown setup returned incorrect output")
    print(json.dumps(dict(status="READY_FOR_WORKER_SHUTDOWN",
                          session_id=session.session_id)), flush=True)
    started = time.monotonic()
    error = None
    while time.monotonic() - started < timeout:
        try:
            session.stats()
        except BaseException as failure:
            error = f"{type(failure).__name__}: {failure}"
            break
        time.sleep(.1)
    try:
        session.close()
    except BaseException:
        pass
    if error is None:
        raise TimeoutError("client did not detect worker shutdown")
    return dict(mode="worker_shutdown", passed=True,
                detection_seconds=time.monotonic() - started,
                client_error=error, cuda_initialized=torch.cuda.is_initialized())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--worker-source-sha256", required=True)
    parser.add_argument("--expected-profile", choices=["managed-tensor-v1", "compatibility"])
    parser.add_argument("--expected-max-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--lease-seconds", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--delay-seconds", type=float, default=3)
    parser.add_argument("--require-delivery", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--modes", nargs="+",
                        choices=["orphan_expiry", "ambiguous_group", "ambiguous_retain", "slow_consumer",
                                 "worker_shutdown"],
                        default=["orphan_expiry", "ambiguous_group", "slow_consumer"])
    args = parser.parse_args()
    if (args.expected_max_bytes <= 0 or args.lease_seconds <= 0
            or args.timeout <= 0 or args.delay_seconds <= 0):
        parser.error("limits and durations must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    freeze_source(root, args.output)
    manifest = source_manifest_sha256(args.output)
    if manifest != args.worker_source_sha256:
        raise RuntimeError("fault client and worker source manifests differ")
    results = []
    for mode in args.modes:
        if mode == "orphan_expiry":
            result = orphan_expiry(args.address, args.expected_max_bytes,
                                   args.lease_seconds, args.timeout,
                                   expected_profile=args.expected_profile)
        elif mode in ("ambiguous_group", "ambiguous_retain"):
            result = ambiguous_group(args.address, args.expected_max_bytes,
                                     expected_profile=args.expected_profile,
                                     retained_phase=mode == "ambiguous_retain")
        elif mode == "slow_consumer":
            try:
                result = slow_consumer(args.address, args.expected_max_bytes,
                                       args.delay_seconds, expected_profile=args.expected_profile,
                                       require_delivery=args.require_delivery)
            except BaseException as error:
                if not hasattr(error, "delivery_report"):
                    raise
                result = error.delivery_report
        else:
            result = worker_shutdown(args.address, args.expected_max_bytes,
                                     args.timeout, expected_profile=args.expected_profile)
        results.append(result)
        print(json.dumps(result), flush=True)
    (args.output / "report.json").write_text(json.dumps(dict(
        passed=all(result["passed"] for result in results), results=results,
        source_manifest_sha256=manifest,
        expected_profile=args.expected_profile,
    ), indent=2) + "\n")
    if not all(result["passed"] for result in results):
        raise RuntimeError("fault qualification failed; report retained")


if __name__ == "__main__":
    main()
