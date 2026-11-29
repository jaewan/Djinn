"""Resident sharing pilot; see PLAN.md for the frozen measurement boundary."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback

from OSDI_Evaluation.shared_tensor.native_residency import NativeResidency
from OSDI_Evaluation.shared_tensor.pressure import physical_pressure, usable_bytes


def freeze_source(root, output):
    """Freeze the implementation used by either side of a split deployment."""
    experiment = root / "OSDI_Evaluation" / "shared_tensor"
    files = (sorted((root / "djinn").rglob("*.py"))
             + sorted(experiment.glob("*.py"))
             + sorted(experiment.glob("*.md")))
    files.extend(root / "OSDI_Evaluation" / "remote_tensor" / name
                 for name in ("qualify_residency.py", "cross_host_demo.py"))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    (output / "source.json").write_text(json.dumps(hashes, indent=2))
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for name in hashes:
            archive.add(root / name, arcname=name)
    return hashes


def source_manifest_sha256(output):
    """Identify the exact frozen path/digest manifest, independent of tar metadata."""
    return hashlib.sha256((output / "source.json").read_bytes()).hexdigest()


def _command_record(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return dict(command=command, returncode=result.returncode,
                    stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(command=command, error=repr(error))


def network_snapshot(peer=None):
    """Record routes and link properties without making them correctness gates."""
    records = dict(hostname=socket.gethostname(), fqdn=socket.getfqdn(), peer=peer,
                   addresses=_command_record(["ip", "-json", "address"]),
                   links=_command_record(["ip", "-json", "link"]))
    if peer:
        resolved = sorted({item[4][0] for item in socket.getaddrinfo(
            peer, None, type=socket.SOCK_STREAM
        )})
        records["resolved"] = resolved
        records["routes"] = [_command_record(["ip", "-json", "route", "get", address])
                              for address in resolved]
        records["ping"] = _command_record(["ping", "-n", "-c", "5", "-W", "2", peer])
    return records


def central_contract_sha256(config):
    """Identify the native executor inputs that must agree across hosts."""
    keys = ("clients", "size", "kind", "device", "host_bytes", "private_weights",
            "gpu_budget_mib", "gpu_reserve_mib")
    selected = {key: config[key] for key in keys}
    selected["matched_onboarding"] = bool(config.get("matched_onboarding", False))
    selected["shared_capability_onboarding"] = bool(
        config.get("shared_capability_onboarding", False)
    )
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def worker_contract_sha256(config):
    """Identify worker-owned limits and pressure expected by an external client."""
    keys = ("device", "session_bytes", "worker_bytes", "host_bytes",
            "gpu_budget_mib", "gpu_reserve_mib", "lazy_vmu_text", "profile",
            "lease_seconds", "lease_monitor_seconds")
    selected = {key: config[key] for key in keys}
    selected["deployment_profile"] = config.get("deployment_profile", "compatibility")
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def local_gpu_observation():
    """Optional client-host telemetry, never evidence about a remote worker."""
    record = _command_record([
        "nvidia-smi", "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ])
    return dict(scope="client_host_only", remote_worker_evidence=False,
                available=record.get("returncode") == 0, observation=record)


def inputs(torch, size, client, kind, device="cpu"):
    x = torch.arange(size * size, dtype=torch.float32).reshape(size, size).remainder(7) + client
    w = torch.eye(size) if kind == "mm" else torch.ones(size, size)
    return x.to(device), w.to(device)


def program(torch, x, w, kind):
    # Keep the same operator order in every arm, including the private update.
    intermediates = []
    if kind == "mm":
        intermediates.append(x @ w)
        intermediates.append(intermediates[-1] + 1)
    elif kind == "inplace_add":
        # Payload-pressure profile: one private transactional write that reads
        # shared immutable state, without retaining artificial full-size outputs.
        x.add_(w)
        return intermediates
    else:
        intermediates.append(x + w)
    intermediates.append(torch.relu(intermediates[-1]))
    x.copy_(intermediates[-1])
    return intermediates


def summarize(rows, clients, turns, slo, dormant_clients=0):
    keys = [(r["client"], r["turn"]) for r in rows]
    if (len(keys) != len(set(keys))
            or any(not (dormant_clients <= c < clients and 0 <= t < turns)
                   for c, t in keys)):
        raise ValueError("duplicate or out-of-contract outcome")
    good = [r for r in rows if r.get("exact") and "completed" in r]
    response_lat = sorted(r["completed"] - r["due"] for r in good)
    # Clients issue one turn at a time.  A previous response can therefore make
    # a later scheduled turn dispatch late; this is client-side schedule lag,
    # not residence in a worker queue.  Likewise dispatch-to-completion is the
    # complete client-observed RPC, not worker service time.
    dispatch_lag = sorted(r["dispatched"] - r["due"] for r in good if "dispatched" in r)
    client_rpc = sorted(r["completed"] - r["dispatched"] for r in good if "dispatched" in r)
    phase_good = [r for r in good if "park_completed" in r]
    phase_lat = sorted(r["park_completed"] - r["due"] for r in phase_good)
    complete_turn = sorted(r["park_completed"] - r["dispatched"]
                           for r in phase_good if "dispatched" in r)
    quantile = lambda values, q: values[max(0, math.ceil(q * len(values)) - 1)] if values else None
    first_due = min((r["due"] for r in rows), default=0)
    response_span = max((r["completed"] for r in good), default=0) - first_due
    phase_span = max((r["park_completed"] for r in phase_good), default=0) - first_due
    offered = (clients - dormant_clients) * turns
    return dict(offered=offered, recorded=len(rows), exact_completed=len(good),
                missing=offered - len(rows),
                latency_endpoint="response_received",
                slo_completed=sum(v <= slo for v in response_lat),
                p50_seconds=quantile(response_lat, .5), p99_seconds=quantile(response_lat, .99),
                completions_per_second=(len(good) / response_span if response_span > 0 else None),
                client_dispatch_lag_p50_seconds=quantile(dispatch_lag, .5),
                client_dispatch_lag_p99_seconds=quantile(dispatch_lag, .99),
                client_observed_rpc_p50_seconds=quantile(client_rpc, .5),
                client_observed_rpc_p99_seconds=quantile(client_rpc, .99),
                phase_latency_endpoint="cleanup_and_terminal_placement_complete",
                phase_recorded=len(phase_good),
                phase_slo_completed=sum(v <= slo for v in phase_lat),
                phase_p50_seconds=quantile(phase_lat, .5),
                phase_p99_seconds=quantile(phase_lat, .99),
                client_complete_turn_p50_seconds=quantile(complete_turn, .5),
                client_complete_turn_p99_seconds=quantile(complete_turn, .99),
                phase_completions_per_second=(len(phase_good) / phase_span if phase_span > 0 else None),
                per_client=[sum(r["client"] == c for r in good) for c in range(clients)],
                per_client_slo=[sum(r["client"] == c and r["completed"] - r["due"] <= slo
                                    for r in good) for c in range(clients)],
                per_client_p99_seconds=[quantile(sorted(
                    r["completed"] - r["due"] for r in good if r["client"] == c
                ), .99) for c in range(clients)])


def add_measured_traffic(summary, events, clients):
    """Attach framed application bytes only when every client reported them."""
    finished = [event for event in events if event.get("event") == "finished"]
    complete = (len(finished) == clients and all(
        type(event.get(key)) is int and event[key] >= 0
        for event in finished for key in ("measured_bytes_sent", "measured_bytes_received")
    ))
    sent = sum(event["measured_bytes_sent"] for event in finished) if complete else None
    received = sum(event["measured_bytes_received"] for event in finished) if complete else None
    useful = summary["exact_completed"]
    summary.update(
        traffic_endpoint="framed_application_bytes_during_measured_interval",
        measured_bytes_sent=sent,
        measured_bytes_received=received,
        measured_bytes_per_useful_completion=(
            (sent + received) / useful if complete and useful else None
        ),
    )
    return summary


def placement_bytes(config, arm):
    size = config["size"] ** 2 * 4
    owners, idle = config["clients"], config["idle_clients"]
    private = config["private_weights"] or arm == "independent"
    total = (2 * owners if private else owners + 1) * size
    parked = (2 * idle if private else idle + int(idle == owners)) * size
    return total - parked, parked


def uses_tensor_phase(config, arm, *, park_after=False):
    """Whether this step uses Djinn's terminally parked tensor transaction."""
    return arm == "djinn" and (config["atomic_phase"] or park_after)


def warmup_placement_bytes(config, arm):
    """Placement after step() warmups, before explicit idle preparation.

    Warmup never passes park_after. Only Djinn's unconditional atomic-phase
    policy parks during warmup; native arms and idle-only atomic phases remain
    resident until the subsequent prepare_idle barrier.
    """
    idle = config["clients"] if uses_tensor_phase(config, arm) else 0
    return placement_bytes(dict(config, idle_clients=idle), arm)


def expected_vmu_text_bytes(config):
    """The selected remote-only profile owns no eager Text slab when lazy."""
    return 0 if config.get("lazy_vmu_text") else 256 * 1024**2


def central(connections, config, ready):
    """Trusted benchmark reference: one native GPU owner, private state per pipe."""
    try:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = config["device"]
        store = NativeResidency(device, config["host_bytes"])
        states = set(connections)
        owner_numbers = {connection: number for number, connection in enumerate(connections)}
        claimed_numbers = set()
        pending_shared = []
        ready.send(dict(pid=os.getpid(), payload_bytes=0,
                        allocated_bytes=torch.cuda.memory_allocated() if device != "cpu" else None))
        while states:
            for connection in wait(list(states)):
                command = connection.recv()
                matched = (type(command) is tuple and len(command) == 5
                           and command[0] == "open_upload")
                attached = (type(command) is tuple and len(command) == 4
                            and command[0] == "open_attach_shared")
                if command == "open" or (
                        type(command) is tuple and len(command) == 2
                        and command[0] == "open" and type(command[1]) is int
                        ) or matched or attached:
                    number = (owner_numbers[connection]
                              if command == "open" else command[1])
                    if not 0 <= number < config["clients"] or number in claimed_numbers:
                        raise ValueError("invalid or duplicate central owner identity")
                    if config.get("shared_capability_onboarding") and (
                            (matched and number != 0) or (attached and number == 0)):
                        raise ValueError("invalid shared publication role")
                    claimed_numbers.add(number)
                    if matched or attached:
                        shape, x_bytes = command[2:4]
                        weight_bytes = command[4] if matched else None
                        expected_shape = (config["size"], config["size"])
                        expected_bytes = config["size"] ** 2 * 4
                        if (shape != expected_shape or type(x_bytes) is not bytes
                                or len(x_bytes) != expected_bytes
                                or (matched and (type(weight_bytes) is not bytes
                                    or len(weight_bytes) != expected_bytes))):
                            raise ValueError("invalid matched central onboarding payload")
                        x = torch.frombuffer(bytearray(x_bytes), dtype=torch.float32).reshape(shape)
                        weight = (torch.frombuffer(bytearray(weight_bytes), dtype=torch.float32)
                                  .reshape(shape) if matched else None)
                    else:
                        x, weight = inputs(torch, config["size"], number, config["kind"])
                    if attached:
                        if "shared" not in store.backings:
                            pending_shared.append((connection, x))
                            continue
                        store.attach_shared(connection, x)
                    else:
                        store.add(connection, x, weight, shared=not config["private_weights"])
                    connection.send_bytes(b"opened")
                    if matched and config.get("shared_capability_onboarding"):
                        for pending_connection, pending_x in pending_shared:
                            store.attach_shared(pending_connection, pending_x)
                            pending_connection.send_bytes(b"opened")
                        pending_shared.clear()
                    continue
                if command == "close":
                    store.close(connection)
                    states.remove(connection)
                    connection.send_bytes(b"closed")
                    connection.close()
                    continue
                if command in ("park", "inventory"):
                    try:
                        result = store.park(connection) if command == "park" else store.snapshot()
                    except MemoryError as error:
                        result = dict(failed_storages=[str(error)], inventory=store.snapshot())
                    connection.send_bytes(json.dumps(result).encode())
                    continue
                if command not in ("step", "step_park"):
                    raise ValueError("unsupported reference command")
                park_after = command == "step_park"
                x, w = store.values(connection)
                temporaries = program(torch, x, w, config["kind"])
                output_bytes = x.numel() * x.element_size()
                with store.response_reservation(output_bytes):
                    payload = x.cpu().numpy().tobytes()
                    del temporaries, x, w  # No stale GPU alias may survive parking.
                    if park_after:
                        placement = store.park(connection)
                        if placement.get("failed_storages"):
                            raise MemoryError(f"terminal park refused: {placement}")
                    connection.send_bytes(payload)
        ready.send(dict(final_inventory=store.snapshot()))
    except BaseException:
        ready.send(dict(error=traceback.format_exc()))
        raise


def client(number, arm, config, connection, events, address, profile_dir=None):
    if arm != "independent":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if arm == "djinn" and profile_dir is not None:
        os.environ["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str(profile_dir)
        os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "onboarding"
    session = None
    try:
        if arm == "central_tcp":
            from multiprocessing.connection import Client
            host, port = address.rsplit(":", 1)
            connection = CentralChannel(
                connection, Client((host, int(port)), authkey=b"djinn-evaluation-v1")
            )
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        shared_capability = None
        if config["sequential_admission"]:
            admission = connection.recv()
            if admission == "admit":
                pass
            elif (type(admission) is tuple and len(admission) == 2
                    and admission[0] == "admit"
                    and type(admission[1]) is dict):
                shared_capability = admission[1]
            else:
                raise ValueError("missing sequential admission command")
        base, weight = inputs(torch, config["size"], number, config["kind"])
        setup_start = time.monotonic()
        onboarding = {}
        if arm == "djinn":
            from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
            started = time.monotonic()
            session = RemoteTensorSession(
                address, timeout=config["rpc_timeout"],
                expected_max_bytes=config["session_bytes"],
                expected_profile=("managed-tensor-v1" if config.get("deployment_profile")
                                  == "managed-tensor-v1" else None),
            )
            opened = time.monotonic()
            x = session.tensor(base)
            private_uploaded = time.monotonic()
            published_capability = None
            if shared_capability is not None:
                w = session.attach_shared(shared_capability)
            elif config.get("shared_capability_onboarding"):
                w, published = session.publish_immutable(weight)
                published_capability = published.to_dict()
            else:
                w = session.tensor(weight, immutable=not config["private_weights"])
            shared_uploaded = time.monotonic()
            traffic = session.traffic_snapshot()
            onboarding = dict(
                mode=("capability_attach" if shared_capability is not None else "network_upload"),
                open_seconds=opened-started,
                private_upload_seconds=private_uploaded-opened,
                shared_upload_seconds=shared_uploaded-private_uploaded,
                total_seconds=shared_uploaded-started,
                bytes_sent=traffic["bytes_sent"],
                bytes_received=traffic["bytes_received"],
                logical_tensor_bytes=base.numel()*base.element_size()
                                     + weight.numel()*weight.element_size(),
            )
        elif arm == "independent":
            store = NativeResidency(config["device"], config["host_bytes"] // config["clients"],
                                    trim_on_park=bool(config.get("gpu_budget_mib")))
            store.add(number, base, weight, shared=False)
        else:
            started = time.monotonic()
            before = connection.traffic_snapshot()
            if config.get("matched_onboarding"):
                if (config.get("shared_capability_onboarding")
                        and not config["private_weights"] and number != 0):
                    connection.send(("open_attach_shared", number, tuple(base.shape),
                                     base.numpy().tobytes()))
                    mode = "capability_attach"
                else:
                    connection.send((
                        "open_upload", number, tuple(base.shape),
                        base.numpy().tobytes(), weight.numpy().tobytes(),
                    ))
                    mode = "network_upload"
            else:
                connection.send(("open", number))
                mode = "server_constructed"
            if connection.recv_bytes() != b"opened":
                raise RuntimeError("central reference did not acknowledge owner admission")
            completed = time.monotonic()
            after = connection.traffic_snapshot()
            onboarding = dict(
                mode=mode, total_seconds=completed-started,
                bytes_sent=after["bytes_sent"]-before["bytes_sent"],
                bytes_received=after["bytes_received"]-before["bytes_received"],
                logical_tensor_bytes=(base.numel()*base.element_size()
                                      + weight.numel()*weight.element_size()
                                      if config.get("matched_onboarding") else 0),
            )

        def park():
            if arm in {"central", "central_tcp"}:
                connection.send("park")
                result = json.loads(connection.recv_bytes())
            elif arm == "djinn":
                result = session.park()
            else:
                result = store.park(number)
            if result.get("failed_storages"):
                raise RuntimeError(f"parking refused: {result}")
            return result

        def inventory():
            if arm in {"central", "central_tcp"}:
                connection.send("inventory")
                return json.loads(connection.recv_bytes())
            # One parent-owned resource snapshot is authoritative for the
            # shared worker. Per-client stats are duplicate observational RPCs
            # whose data-plane response reservations distort high-capacity profiles.
            return {} if session else store.snapshot()

        def step(*, park_after=False):
            if arm in {"central", "central_tcp"}:
                connection.send("step_park" if park_after else "step")
                data = connection.recv_bytes()
                return data, lambda: None, ({"phase": "idle"} if park_after else None)
            if arm == "djinn":
                if config.get("retain_phase", False):
                    # Explicitly discard captured outputs after the owned
                    # snapshot. Original x/w/aliases remain live. Idle clients
                    # still use the same separate park obligation as controls.
                    with session.phase(x, terminal_placement="retain",
                                       retire_outputs=True) as phase:
                        program(torch, x, w, config["kind"])
                    return phase.materialized.numpy().tobytes(), lambda: None, None
                if uses_tensor_phase(config, arm, park_after=park_after):
                    with session.phase(x) as phase:
                        temporary = program(torch, x, w, config["kind"])
                    data = phase.materialized.numpy().tobytes()
                    return data, lambda: session.release(*temporary), phase.placement
                with session.group():
                    temporary = program(torch, x, w, config["kind"])
                data = x.materialize().numpy().tobytes()
                return data, lambda: session.release(*temporary), None
            a, b = store.values(number)
            temporary = program(torch, a, b, config["kind"])
            data = a.cpu().numpy().tobytes()
            del temporary, a, b
            return data, lambda: None, None

        for turn in range(2):
            data, cleanup, _ = step()
            assert data == (base + turn + 1).numpy().tobytes()
            cleanup()
        events.put(dict(event="ready", client=number, setup_seconds=time.monotonic() - setup_start,
                        onboarding=onboarding,
                        _shared_capability=published_capability if arm == "djinn" else None,
                        deployment_profile=(session.deployment_profile if session is not None else None),
                        pid=os.getpid(), cuda_initialized=torch.cuda.is_initialized(),
                        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                        native_inventory=inventory() if session is None else None,
                        stats=None,
                        allocated_bytes=torch.cuda.memory_allocated() if arm == "independent" and config["device"] != "cpu" else None))
        command = connection.recv()
        is_idle = number < config["idle_clients"]
        is_dormant = number < config.get("dormant_clients", 0)
        if command == "prepare_idle":
            result = park() if is_idle else None
            events.put(dict(event="idle_ready", client=number, park=result))
            command = connection.recv()
            if command != "snapshot_idle":
                raise ValueError("missing idle snapshot barrier")
            events.put(dict(event="idle_snapshot", client=number, inventory=inventory()))
            command = connection.recv()
        start = command
        if session is not None:
            traffic_before = session.traffic_snapshot()
        elif arm in {"central", "central_tcp"}:
            traffic_before = connection.traffic_snapshot()
        else:
            traffic_before = None
        if os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"):
            os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
        executed_turns = 0
        for turn in range(0 if is_dormant else config["turns"]):
            period = config["idle_period"] if is_idle else config["period"]
            # Dormant owners retain state but never participate in this schedule.
            # Rank only offered clients so a large dormant prefix does not add an
            # unrelated start delay to the active cohort.
            schedule_rank = number - config.get("dormant_clients", 0)
            due = (start + schedule_rank * config["stagger"] + turn * period
                   + (period if is_idle else 0))
            time.sleep(max(0, due - time.monotonic()))
            dispatched = time.monotonic()
            try:
                data, cleanup, phase_placement = step(
                    park_after=is_idle and config.get("idle_atomic_phase", False)
                )
                completed = time.monotonic()
                exact = data == (base + turn + 3).numpy().tobytes()
                cleanup()
                cleanup_completed = time.monotonic()
                parked = (phase_placement if is_idle and phase_placement is not None
                          else park() if is_idle else None)
                row = dict(event="turn", client=number, turn=turn, due=due, dispatched=dispatched,
                           completed=completed, cleanup_completed=cleanup_completed, exact=exact,
                           park_completed=time.monotonic(), park=parked,
                           output_bytes=len(data))
                events.put(row)
                executed_turns += 1
                if not exact:
                    raise AssertionError("full output mismatch")
            except BaseException:
                # A failed/ambiguous mutation is never retried.
                events.put(dict(event="failure", client=number, turn=turn, due=due,
                                dispatched=dispatched, error=traceback.format_exc()))
                raise
        if arm != "independent" and torch.cuda.is_initialized():
            raise AssertionError("remote client initialized CUDA during measured work")
        if session is not None:
            traffic_after = session.traffic_snapshot()
        elif arm in {"central", "central_tcp"}:
            traffic_after = connection.traffic_snapshot()
        else:
            traffic_after = None
        events.put(dict(
            event="finished", client=number,
            cuda_initialized=torch.cuda.is_initialized(),
            measured_bytes_sent=(traffic_after["bytes_sent"] - traffic_before["bytes_sent"]
                                 if traffic_after is not None else None),
            measured_bytes_received=(
                traffic_after["bytes_received"] - traffic_before["bytes_received"]
                if traffic_after is not None else None),
        ))
        if os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"):
            os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "post-measurement"
        command = connection.recv()  # Keep owners alive until parent records final placement.
        if command == "snapshot_final":
            events.put(dict(event="final_snapshot", client=number, inventory=inventory()))
            command = connection.recv()
        if command == "survivor":
            data, cleanup, phase_placement = step(
                park_after=is_idle and config.get("idle_atomic_phase", False)
            )
            assert data == (base + executed_turns + 3).numpy().tobytes()
            cleanup()
            # Survivor probes validate backing ownership. Restore must not
            # accumulate across serialized probes and silently become a
            # resident-capacity test.
            parked = (phase_placement if is_idle and phase_placement is not None
                      else park() if is_idle else None)
            events.put(dict(event="survivor", client=number, exact=True, park=parked))
            command = connection.recv()
        if command != "close":
            raise ValueError("unknown final control command")
    except BaseException:
        events.put(dict(event="fatal", client=number, error=traceback.format_exc()))
    finally:
        try:
            if session is not None:
                session.close()
            if arm in {"central", "central_tcp"}:
                connection.send("close")
                if connection.recv_bytes() != b"closed":
                    raise RuntimeError("missing native close acknowledgement")
                connection.close_data()
            if arm == "independent" and "store" in locals():
                store.close(number)
                events.put(dict(event="native_closed", client=number, inventory=store.snapshot()))
        except BaseException:
            events.put(dict(event="cleanup_error", client=number, error=traceback.format_exc()))
        events.put(dict(event="closed", client=number))


@contextmanager
def worker(output, config):
    env = dict(os.environ, DJINN_REMOTE_TENSOR="1", DJINN_REQUEST_LIFETIME_V1="1",
               DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REMOTE_TENSOR_DIAGNOSTICS="0",
               GENIE_VMU_TEXT_CAP_GB="0.25",
               DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(config["host_bytes"]),
               DJINN_REMOTE_TENSOR_MAX_BYTES=str(config["session_bytes"]),
               DJINN_REMOTE_TENSOR_WORKER_BYTES=str(config["worker_bytes"]),
               DJINN_REMOTE_TENSOR_HOST_BYTES=str(config["host_bytes"]),
               DJINN_SESSION_LEASE_TIMEOUT_SECONDS=str(config["lease_seconds"]),
               DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS=str(
                   config["lease_monitor_seconds"]),
               DJINN_OWNED_QUALIFICATION=str(output.resolve()),
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(Path.cwd()))
    if config.get("profile"):
        env["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str((output / "profile").resolve())
    if config.get("gpu_budget_mib"):
        # The equal common reserve is physically withheld by the fixture. Do
        # not additionally charge only Djinn its default 2.5 GiB policy margin.
        env["DJINN_HBM_SAFETY_MARGIN_BYTES"] = "0"
        # Keep the same 256 MiB Text slab present in this small qualified
        # profile. Otherwise the default 6 GiB minimum silently omits the VMU.
        env["GENIE_VMU_MIN_VIABLE_GB"] = "0.25"
        env["GENIE_VMU_SAFETY_MARGIN_GB"] = "0"
    if config.get("lazy_vmu_text"):
        env["GENIE_VMU_LAZY_TEXT_BACKING"] = "true"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-B", "-m", "djinn.server.server_main", "--host", "127.0.0.1", "--port", str(port), "--gpu", "0",
               "--profile", config.get("deployment_profile", "compatibility")]
    (output / "worker_config.json").write_text(json.dumps(dict(command=command,
        environment={k: v for k, v in env.items() if k.startswith(("DJINN_", "GENIE_", "CUDA_", "PYTORCH_"))}), indent=2))
    with (output / "worker.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while True:
                if process.poll() is not None:
                    raise RuntimeError("worker exited during startup")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.2):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("worker startup")
                    time.sleep(.1)
            yield f"127.0.0.1:{port}"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            # A supervisor interrupted during startup can leave its separately
            # grouped GPU child behind before signal handlers are installed.
            # Only this acquisition's exact inherited marker grants ownership.
            import psutil
            owned = []
            for candidate in psutil.process_iter(["pid"]):
                try:
                    if candidate.environ().get("DJINN_OWNED_QUALIFICATION") == str(output.resolve()):
                        candidate.terminate()
                        owned.append(candidate)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            _, alive = psutil.wait_procs(owned, timeout=5)
            for candidate in alive:
                try:
                    candidate.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(alive, timeout=5)


def run_cell(arm, config, output, address=None):
    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    parents, children = zip(*(ctx.Pipe() for _ in range(config["clients"])))
    processes = []
    report = dict(arm=arm, config=config, events=[])
    reference = None
    shared_capability = None
    try:
        # Central connections carry work; separate control pipes carry start/end.
        if arm == "central":
            service, application = zip(*(ctx.Pipe() for _ in parents))
            receive_ready, send_ready = ctx.Pipe(duplex=False)
            reference = ctx.Process(target=central, args=(service, config, send_ready))
            reference.start()
            for pipe in service:
                pipe.close()
            send_ready.close()
            if not receive_ready.poll(60):
                raise TimeoutError("native reference startup")
            report["reference"] = receive_ready.recv()
            if "error" in report["reference"]:
                raise RuntimeError(report["reference"]["error"])
        for n, pipe in enumerate(children):
            channel = CentralChannel(pipe, application[n]) if arm == "central" else pipe
            p = ctx.Process(target=client, args=(
                n, arm, config, channel, events, address,
                output / "profile" if config.get("profile") else None,
            ))
            p.start()
            processes.append(p)
            pipe.close()
            if arm == "central":
                application[n].close()
        if config["sequential_admission"]:
            parents[0].send("admit")
        deadline = time.monotonic() + config["timeout"]
        ready = set()
        finished = set()
        idle_ready, idle_snapshots = set(), set()

        def release_start():
            start = time.monotonic() + max(.5, config["initial_idle"])
            report["start"] = start
            for pipe in parents:
                pipe.send(start)

        def check_snapshots(kind):
            samples = [e["inventory"] for e in report["events"] if e["event"] == kind]
            expected_resident, expected_parked = placement_bytes(config, arm)
            if arm == "djinn" and address:
                from OSDI_Evaluation.remote_tensor.qualify_residency import resource_snapshot
                report[kind + "_inventory"] = resource_snapshot(address, expected_resident, expected_parked)
                if config.get("gpu_budget_mib"):
                    vmu = report[kind + "_inventory"][-1]["storage_inventory"]["providers"]["vmu"]
                    expected_vmu = expected_vmu_text_bytes(config)
                    if vmu["totals"]["resident_bytes"] != expected_vmu:
                        raise RuntimeError(
                            "pressure qualification requires the selected VMU Text backing: "
                            f"expected {expected_vmu}, observed {vmu['totals']['resident_bytes']}"
                        )
            else:
                # Central snapshots repeat one worker inventory, not N workers.
                if arm in {"central", "central_tcp"}:
                    samples = samples[:1]
                assert sum(s["resident_bytes"] for s in samples) == expected_resident, samples
                assert sum(s["parked_bytes"] for s in samples) == expected_parked, samples
                if config["device"] != "cpu":
                    assert sum(s["pinned_host_bytes"] for s in samples) == expected_parked, samples

        with (output / "events.jsonl").open("w") as stream:
            while len(finished) < config["clients"]:
                event = events.get(timeout=max(.01, deadline - time.monotonic()))
                delegated = event.pop("_shared_capability", None)
                if delegated is not None:
                    if (not config.get("shared_capability_onboarding")
                            or event.get("client") != 0 or shared_capability is not None):
                        raise RuntimeError("unexpected shared capability publication")
                    shared_capability = delegated
                report["events"].append(event)
                stream.write(json.dumps(event) + "\n")
                stream.flush()
                if event["event"] in ("fatal", "cleanup_error"):
                    raise RuntimeError(event["error"])
                if event["event"] == "ready":
                    ready.add(event["client"])
                    if arm != "independent" and event["cuda_initialized"]:
                        raise AssertionError("remote client initialized CUDA")
                    if config["sequential_admission"]:
                        parents[event["client"]].send("prepare_idle")
                    elif len(ready) == config["clients"]:
                        if arm == "djinn" and address:
                            from OSDI_Evaluation.remote_tensor.qualify_residency import resource_snapshot
                            resident, parked = warmup_placement_bytes(config, arm)
                            report["ready_placement_expectation"] = dict(
                                stage="after_warmup_before_idle_preparation",
                                resident_bytes=resident, parked_bytes=parked,
                            )
                            # Preserve the historical report key; atomic warmup
                            # can leave its ready inventory fully parked.
                            report["resident_inventory"] = resource_snapshot(address, resident, parked)
                            if config.get("gpu_budget_mib"):
                                vmu = report["resident_inventory"][-1]["storage_inventory"]["providers"]["vmu"]
                                expected_vmu = expected_vmu_text_bytes(config)
                                if vmu["totals"]["resident_bytes"] != expected_vmu:
                                    raise RuntimeError(
                                        "pressure qualification observed the wrong VMU Text backing: "
                                        f"expected {expected_vmu}, observed "
                                        f"{vmu['totals']['resident_bytes']}"
                                    )
                        if config["device"] != "cpu":
                            report["local_gpu_observation"] = local_gpu_observation()
                        if config["idle_clients"]:
                            for pipe in parents:
                                pipe.send("prepare_idle")
                        else:
                            release_start()
                if event["event"] == "idle_ready":
                    idle_ready.add(event["client"])
                    if (config["sequential_admission"]
                            and len(idle_ready) < config["clients"]):
                        admission = "admit"
                        if (arm == "djinn" and config.get("shared_capability_onboarding")):
                            if shared_capability is None:
                                raise RuntimeError("publisher did not delegate shared capability")
                            admission = ("admit", shared_capability)
                        parents[len(idle_ready)].send(admission)
                    if len(idle_ready) == config["clients"]:
                        for pipe in parents:
                            pipe.send("snapshot_idle")
                if event["event"] == "idle_snapshot":
                    idle_snapshots.add(event["client"])
                    if len(idle_snapshots) == config["clients"]:
                        check_snapshots("idle_snapshot")
                        release_start()
                if event["event"] == "finished":
                    finished.add(event["client"])
        def receive():
            event = events.get(timeout=max(.01, deadline - time.monotonic()))
            report["events"].append(event)
            with (output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            if event["event"] in ("fatal", "cleanup_error"):
                raise RuntimeError(event["error"])
            return event

        if config["idle_clients"]:
            for pipe in parents:
                pipe.send("snapshot_final")
            final_snapshots = set()
            while len(final_snapshots) < config["clients"]:
                event = receive()
                if event["event"] == "final_snapshot":
                    final_snapshots.add(event["client"])
            check_snapshots("final_snapshot")
        closed = set()
        if config["survivor_check"] and config["clients"] > 1:
            parents[0].send("close")
            while 0 not in closed:
                event = receive()
                if event["event"] == "closed":
                    closed.add(event["client"])
            survivors = set()
            # This is an ownership check, not an overload test. Serialize full
            # output probes so their retained-response reservations cannot turn
            # a successful sparse schedule into an unrelated response burst.
            survivor_count = config.get("survivor_count", 0)
            candidates = parents[1:] if survivor_count == 0 else parents[1:1+survivor_count]
            for expected, pipe in enumerate(candidates, start=1):
                pipe.send("survivor")
                while expected not in survivors:
                    event = receive()
                    if event["event"] == "survivor":
                        survivors.add(event["client"])
        for number, pipe in enumerate(parents):
            if number not in closed:
                pipe.send("close")
        for p in processes:
            p.join(timeout=15)
            if p.is_alive() or p.exitcode != 0:
                raise RuntimeError("client failed to exit")
        while len(closed) < config["clients"]:
            event = receive()
            if event["event"] == "closed":
                closed.add(event["client"])
        if reference:
            reference.join(timeout=15)
            if reference.is_alive() or reference.exitcode != 0:
                raise RuntimeError("native reference failed to exit")
            assert receive_ready.poll(5), "missing native cleanup acknowledgement"
            report["reference_after_close"] = receive_ready.recv()
            assert report["reference_after_close"]["final_inventory"]["physical_bytes"] == 0
        if arm == "independent":
            snapshots = [e["inventory"] for e in report["events"] if e["event"] == "native_closed"]
            assert len(snapshots) == config["clients"] and all(s["physical_bytes"] == 0 for s in snapshots)
        if arm == "djinn" and address:
            from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
            with RemoteTensorSession(
                    address, timeout=config["rpc_timeout"],
                    expected_max_bytes=config["session_bytes"],
                    expected_profile=("managed-tensor-v1" if config.get("deployment_profile")
                                      == "managed-tensor-v1" else None)) as observer:
                report["after_close"] = observer.stats()
                assert report["after_close"]["unique_tensor_bytes"] == 0
        report["passed"] = True
    except BaseException:
        report.update(passed=False, error=traceback.format_exc())
        if isinstance(sys.exception(), (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        for p in processes + ([reference] if reference else []):
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
        turns = [e for e in report["events"] if e["event"] in ("turn", "failure")]
        # Failure following a delivered wrong result is diagnostic, not another request.
        unique = {(e["client"], e["turn"]): e for e in turns}
        report["summary"] = add_measured_traffic(
            summarize(list(unique.values()), config["clients"], config["turns"],
                      config["slo"], config.get("dormant_clients", 0)),
            report["events"], config["clients"],
        )
        expected = (config["clients"] - config.get("dormant_clients", 0)) * config["turns"]
        report["passed"] = (report.get("passed", False)
                            and report["summary"]["exact_completed"] == expected)
        if arm == "djinn" and (output / "profile").exists():
            from OSDI_Evaluation.shared_tensor.reduce_profile import reduce_profiles
            report["request_profile"] = reduce_profiles([output / "profile"])
            (output / "profile_summary.json").write_text(
                json.dumps(report["request_profile"], indent=2) + "\n"
            )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


class CentralChannel:
    """Separate benchmark control from the native executor's data channel."""
    def __init__(self, control, data):
        self.control, self.data = control, data
        self.bytes_sent = 0
        self.bytes_received = 0

    def send(self, value):
        from multiprocessing.reduction import ForkingPickler
        payload = ForkingPickler.dumps(value)
        self.data.send_bytes(payload)
        # Qualified messages are below 2 GiB and use Connection's 4-byte header.
        self.bytes_sent += 4 + len(payload)

    def recv(self):
        return self.control.recv()

    def recv_bytes(self):
        payload = self.data.recv_bytes()
        self.bytes_received += 4 + len(payload)
        return payload

    def traffic_snapshot(self):
        return dict(bytes_sent=self.bytes_sent, bytes_received=self.bytes_received)

    def close_data(self):
        self.data.close()


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=["djinn", "central", "central_tcp", "independent"], default=["djinn", "central", "independent"])
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--kind", choices=["elementwise", "inplace_add", "mm"], default="elementwise")
    parser.add_argument("--period", type=float, default=.1)
    parser.add_argument("--stagger", type=float, default=0)
    parser.add_argument("--slo", type=float, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--rpc-timeout", type=float, default=30)
    parser.add_argument("--session-bytes", type=int, default=16 * 1024**2,
                        help="exact worker-owned per-session profile negotiated at OPEN")
    parser.add_argument("--worker-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--host-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--private-weights", action="store_true", help="disable immutable backing sharing as a negative control")
    parser.add_argument("--idle-clients", type=int, default=0, help="first K clients park between turns")
    parser.add_argument("--dormant-clients", type=int, default=0,
                        help="first K parked clients retain state but issue no measured turns")
    parser.add_argument("--idle-period", type=float, default=.5, help="turn period and initial return delay for idle clients")
    parser.add_argument("--initial-idle", type=float, default=.5, help="idle dwell after placement barrier")
    parser.add_argument("--survivor-check", action="store_true", help="close owner zero and check another update on each survivor")
    parser.add_argument("--survivor-count", type=int, default=0,
                        help="limit survivor probes; zero preserves the all-survivor check")
    parser.add_argument("--sequential-admission", action="store_true",
                        help="admit, warm and park each owner before admitting the next")
    parser.add_argument("--atomic-phase", action="store_true",
                        help="Djinn group returns one output and parks in the same worker request")
    parser.add_argument("--idle-atomic-phase", action="store_true",
                        help="return output and terminally park each idle owner in one request")
    parser.add_argument("--retain-phase", action="store_true",
                        help="one Djinn phase returns output and retires captured temporaries; idle parking remains explicit")
    parser.add_argument("--gpu-budget-mib", type=int, default=0, help="physical cohort envelope before arm startup; zero disables ballast")
    parser.add_argument("--gpu-reserve-mib", type=int, default=64, help="common inaccessible reserve inside physical budget")
    parser.add_argument("--lazy-vmu-text", action="store_true",
                        help="demand-allocate VMU Text backing; remote-only workers retain zero Text bytes")
    parser.add_argument("--profile", action="store_true",
                        help="emit diagnostic per-RPC spans; do not use profiled latency as the primary result")
    parser.add_argument("--matched-onboarding", action="store_true",
                        help="make the central control receive the same initial tensor bytes over its data channel")
    parser.add_argument("--shared-capability-onboarding", action="store_true",
                        help="publish immutable backing once and attach later owners by explicit authority")
    parser.add_argument("--lease-seconds", type=float, default=30.0,
                        help="expected external Djinn lease timeout")
    parser.add_argument("--lease-monitor-seconds", type=float, default=5.0,
                        help="expected external Djinn expiry-monitor cadence")
    parser.add_argument("--deployment-profile", choices=["compatibility", "managed-tensor-v1"],
                        help="external Djinn requires managed-tensor-v1; owned workers default to compatibility")
    parser.add_argument("--djinn-address",
                        help="use an already-running worker at host:port; requires --arms djinn")
    parser.add_argument("--central-address",
                        help="use an external fixed-program native executor at host:port")
    parser.add_argument("--worker-source-sha256",
                        help="required external worker source-manifest identity")
    parser.add_argument("--worker-contract-sha256",
                        help="required external Djinn worker configuration identity")
    parser.add_argument("--central-contract-sha256",
                        help="required fixed-program executor configuration identity")
    return parser


def experiment_config(args):
    config = {k: v for k, v in vars(args).items()
              if k not in ("output", "arms", "djinn_address", "central_address",
                           "worker_source_sha256", "worker_contract_sha256",
                           "central_contract_sha256")}
    config["deployment_profile"] = (args.deployment_profile or
        ("managed-tensor-v1" if args.djinn_address else "compatibility"))
    return config


def main():
    parser = argument_parser()
    args = parser.parse_args()
    args.output = args.output.resolve()
    config = experiment_config(args)
    if any(config[k] <= 0 for k in ("clients", "turns", "size", "slo", "timeout",
            "rpc_timeout", "session_bytes", "worker_bytes", "host_bytes",
            "lease_seconds", "lease_monitor_seconds")) or args.period < 0 or args.stagger < 0 or any(not math.isfinite(config[k]) for k in ("period", "stagger", "slo", "timeout", "rpc_timeout", "lease_seconds", "lease_monitor_seconds")):
        parser.error("positive counts/limits and nonnegative schedule required")
    from djinn.core.remote_tensor_contract import MAX_BYTES, MAX_CONFIGURED_BYTES
    if not MAX_BYTES <= args.session_bytes <= MAX_CONFIGURED_BYTES:
        parser.error("session bytes must be within the qualified runtime profile range")
    if args.device == "cpu" and "djinn" in args.arms:
        parser.error("production Djinn pilot requires CUDA; CPU is for native harness tests")
    if args.gpu_budget_mib:
        try:
            usable_bytes(args.gpu_budget_mib, args.gpu_reserve_mib)
        except ValueError as error:
            parser.error(str(error))
        if args.device == "cpu":
            parser.error("physical GPU pressure requires CUDA")
    if not 0 <= args.idle_clients <= args.clients or args.idle_period <= 0 or args.initial_idle < 0 or not all(math.isfinite(v) for v in (args.idle_period, args.initial_idle)):
        parser.error("idle clients must be within cohort, idle period positive and dwell finite/nonnegative")
    if not 0 <= args.dormant_clients <= args.idle_clients:
        parser.error("dormant clients must be a subset of idle clients")
    if not 0 <= args.survivor_count < args.clients:
        parser.error("survivor count must be zero (all) or smaller than the cohort")
    if args.survivor_count and not args.survivor_check:
        parser.error("survivor count requires --survivor-check")
    if args.atomic_phase and args.idle_clients != args.clients:
        parser.error("atomic phase has terminal park and requires every client to be idle")
    if args.idle_atomic_phase and args.idle_clients == 0:
        parser.error("idle atomic phase requires at least one idle client")
    if args.retain_phase and (args.arms != ["djinn"] or args.atomic_phase or args.idle_atomic_phase):
        parser.error("retain phase requires only Djinn and explicit separate idle parking")
    if args.shared_capability_onboarding and (
            not args.matched_onboarding or args.private_weights):
        parser.error("shared capability onboarding requires matched shared weights")
    if args.shared_capability_onboarding and not args.sequential_admission:
        parser.error("shared capability onboarding requires sequential admission")
    if args.djinn_address:
        if args.arms != ["djinn"]:
            parser.error("an external Djinn worker requires --arms djinn")
        if config["deployment_profile"] != "managed-tensor-v1":
            parser.error("external Djinn requires managed-tensor-v1")
        try:
            host, port = args.djinn_address.rsplit(":", 1)
            if not host or not 0 < int(port) < 65536:
                raise ValueError
        except ValueError:
            parser.error("djinn address must be host:port")
        if not args.worker_source_sha256:
            parser.error("external worker requires --worker-source-sha256")
        if args.worker_contract_sha256 != worker_contract_sha256(config):
            parser.error("external Djinn worker configuration identity differs")
    if args.central_address:
        if args.arms != ["central_tcp"] or args.djinn_address:
            parser.error("an external central executor requires --arms central_tcp")
        try:
            central_host, central_port = args.central_address.rsplit(":", 1)
            if not central_host or not 0 < int(central_port) < 65536:
                raise ValueError
        except ValueError:
            parser.error("central address must be host:port")
        if not args.worker_source_sha256:
            parser.error("external central executor requires --worker-source-sha256")
        expected_contract = central_contract_sha256(config)
        if args.central_contract_sha256 != expected_contract:
            parser.error("external central executor configuration identity differs")
    if "central_tcp" in args.arms and not args.central_address:
        parser.error("central_tcp requires --central-address")
    if args.worker_source_sha256 and not (args.djinn_address or args.central_address):
        parser.error("worker source identity applies only to an external executor")
    if args.worker_contract_sha256 and not args.djinn_address:
        parser.error("worker contract identity applies only to an external Djinn worker")
    if args.central_contract_sha256 and not args.central_address:
        parser.error("central contract identity applies only to an external central executor")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    hashes = freeze_source(root, args.output)
    local_source_sha256 = source_manifest_sha256(args.output)
    if (args.worker_source_sha256 is not None
            and args.worker_source_sha256 != local_source_sha256):
        parser.error("external worker and client source manifests differ")
    (args.output / "plan.json").write_text(json.dumps(dict(config=config, arms=args.arms,
        deployment=(dict(kind="external_djinn", address=args.djinn_address,
                         source_manifest_sha256=args.worker_source_sha256,
                         contract_sha256=args.worker_contract_sha256)
                    if args.djinn_address else
                    dict(kind="external_central", address=args.central_address,
                         source_manifest_sha256=args.worker_source_sha256,
                         contract_sha256=args.central_contract_sha256)
                    if args.central_address else dict(kind="owned_loopback")),
        source_manifest_sha256=local_source_sha256,
        workload_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()), indent=2))
    peer = None
    external_address = args.djinn_address or args.central_address
    if external_address:
        peer_host, peer_port = external_address.rsplit(":", 1)
        peer = dict(host=peer_host, port=int(peer_port), resolved=sorted({
            item[4][0] for item in socket.getaddrinfo(peer_host, int(peer_port),
                                                      type=socket.SOCK_STREAM)
        }))
    (args.output / "environment.json").write_text(json.dumps(dict(
        python=sys.version, executable=sys.executable, affinity=sorted(os.sched_getaffinity(0)),
        hostname=socket.gethostname(), fqdn=socket.getfqdn(), peer=peer,
        selected={key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "PYTORCH_CUDA_ALLOC_CONF",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS")}), indent=2))
    (args.output / "network.json").write_text(json.dumps(
        network_snapshot(peer["host"] if peer else None), indent=2
    ) + "\n")
    passed = True
    for arm in args.arms:
        output = args.output / arm
        output.mkdir()
        try:
            owns_pressure = not (args.djinn_address or args.central_address)
            pressure = (physical_pressure(output, args.gpu_budget_mib, args.gpu_reserve_mib)
                        if owns_pressure else nullcontext())
            with pressure:
                if arm == "djinn":
                    if args.djinn_address:
                        report = run_cell(arm, config, output, args.djinn_address)
                    else:
                        with worker(output, config) as address:
                            report = run_cell(arm, config, output, address)
                elif arm == "central_tcp":
                    report = run_cell(arm, config, output, args.central_address)
                else:
                    report = run_cell(arm, config, output)
        except Exception:
            report = dict(
                passed=False, error=traceback.format_exc(),
                summary=summarize([], config["clients"], config["turns"],
                                  config["slo"], config.get("dormant_clients", 0)),
            )
            (output / "startup_failure.json").write_text(json.dumps(report, indent=2))
        passed &= report["passed"]
        print(arm, json.dumps(report["summary"]), flush=True)
    unchanged = all(hashlib.sha256((root / p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    (args.output / "status.json").write_text(json.dumps(dict(passed=bool(passed and unchanged), source_unchanged=unchanged)))
    raise SystemExit(0 if passed and unchanged else 1)


if __name__ == "__main__":
    main()
