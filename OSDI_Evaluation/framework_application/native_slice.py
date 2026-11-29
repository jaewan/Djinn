"""Native comparison slice for the activation-analysis arithmetic fixture.

This is deliberately a capable, workload-specific baseline.  It is not the
Djinn production transport and it does not execute a transformer or measure a
causal intervention.  The central arm preloads a frozen fixture in one CUDA
worker and serves two independent CPU-only client processes over the same
authenticated ``multiprocessing.connection`` framing used by
``shared_tensor/central_serve.py``.  The native arm executes the same program
directly on CUDA.  In both arms the result-dependent head choice is Python
client/application logic between diagnose and apply.

Example::

  python -m OSDI_Evaluation.framework_application.native_slice \
      --fixture fixture.pt --output native-slice.json --repeats 12

The fixture must contain FP32 CPU tensors named donor [1,768], recipient
[1,768], weight [768,768], and mask [12,768].  Fixture loading and CUDA
onboarding are reported separately and are not included in warm episode
latency.  Because central onboarding is worker-side preload while the local arm
loads directly, those onboarding numbers are explicitly incomparable.
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
from multiprocessing.connection import Client, Listener, wait
from pathlib import Path
import statistics
import struct
import time
import traceback


AUTHKEY = b"djinn-evaluation-v1"
DEFAULT_PROGRAM = "OSDI_Evaluation.framework_application.program"
EXPECTED = {
    "donor": (1, 768),
    "recipient": (1, 768),
    "weight": (768, 768),
    "mask": (12, 768),
}


def positive(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def nonnegative(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def _program(module_name):
    module = importlib.import_module(module_name)
    return module.diagnose, module.apply_selected


def _load_fixture(torch, path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch, retained for controlled evaluation hosts
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise ValueError("fixture must be a tensor dictionary")
    for name, shape in EXPECTED.items():
        tensor = value.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"fixture field {name!r} is not a tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"fixture field {name!r} has shape {tuple(tensor.shape)}, expected {shape}")
        if tensor.dtype != torch.float32:
            raise ValueError(f"fixture field {name!r} must be FP32")
    return {name: value[name].detach().contiguous() for name in EXPECTED}


def _cuda_policy(torch):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _summary(samples):
    ordered = sorted(samples)
    return {
        "count": len(samples),
        "min_ms": ordered[0],
        "median_ms": statistics.median(ordered),
        "mean_ms": statistics.fmean(ordered),
        "max_ms": ordered[-1],
        "samples_ms": samples,
    }


def _worker(fixture_path, module_name, ready, result_queue):
    started = time.perf_counter_ns()
    listener = None
    try:
        import torch
        _cuda_policy(torch)
        diagnose, apply_selected = _program(module_name)
        loaded0 = time.perf_counter_ns()
        fixture = _load_fixture(torch, fixture_path)
        loaded1 = time.perf_counter_ns()
        weight = fixture["weight"].to("cuda")
        mask = fixture["mask"].to("cuda")
        private_source = {
            owner: (fixture["donor"].to("cuda").clone(),
                    fixture["recipient"].to("cuda").clone())
            for owner in (0, 1)
        }
        torch.cuda.synchronize()
        onboarded = time.perf_counter_ns()
        del fixture
        listener = Listener(("127.0.0.1", 0), backlog=2, authkey=AUTHKEY)
        address = listener.address
        ready.send({"address": address,
                    "pid": __import__("os").getpid(),
                    "fixture_load_ms": (loaded1 - loaded0) / 1e6,
                    "cuda_onboarding_ms": (onboarded - loaded1) / 1e6,
                    "startup_to_ready_ms": (time.perf_counter_ns() - started) / 1e6})
        ready.close()
        connections = [listener.accept(), listener.accept()]
        owners = {}
        requests = {0: 0, 1: 0}
        closes = []
        while connections:
            for conn in wait(connections):
                message = conn.recv()
                command = message.get("command")
                if command == "register":
                    owner = int(message["owner"])
                    if owner not in private_source or owner in owners.values():
                        raise ValueError("invalid or duplicate owner")
                    owners[conn] = owner
                    conn.send({"ok": True})
                elif command == "diagnose":
                    owner = owners[conn]
                    donor, recipient = private_source[owner]
                    scores, temporaries = diagnose(torch, donor, recipient, mask, weight)
                    torch.cuda.synchronize()
                    cpu_scores = scores.detach().to("cpu").contiguous()
                    if cpu_scores.numel() != 12:
                        raise ValueError("diagnose must return 12 scores")
                    requests[owner] += 1
                    conn.send({"scores_fp32": cpu_scores.numpy().tobytes()})
                    del temporaries, scores, cpu_scores, donor, recipient
                elif command == "apply":
                    owner = owners[conn]
                    donor, recipient = private_source[owner]
                    output, temporaries = apply_selected(
                        torch, donor, recipient, weight, int(message["selected"]))
                    torch.cuda.synchronize()
                    cpu_output = output.detach().to("cpu").contiguous()
                    if cpu_output.numel() != 768:
                        raise ValueError("apply_selected must return 768 FP32 values")
                    conn.send({"output_fp32": cpu_output.numpy().tobytes()})
                    del temporaries, output, cpu_output, donor, recipient
                elif command == "close":
                    owner = owners.pop(conn)
                    del private_source[owner]
                    torch.cuda.synchronize()
                    closes.append(owner)
                    conn.send({"closed": owner})
                    conn.close()
                    connections.remove(conn)
                else:
                    raise ValueError(f"unknown command {command!r}")
        result_queue.put({"ok": True, "requests": requests,
                          "close_order": closes,
                          "private_owners_remaining": sorted(private_source),
                          "shared_weight_bytes": weight.numel() * weight.element_size(),
                          "shared_mask_bytes": mask.numel() * mask.element_size()})
    except BaseException as error:
        try:
            ready.send({"error": f"{type(error).__name__}: {error}"})
        except Exception:
            pass
        result_queue.put({"ok": False, "error": f"{type(error).__name__}: {error}",
                          "traceback": traceback.format_exc()})
    finally:
        if listener is not None:
            listener.close()


def _client(owner, address, repeats, warmup, episode_barrier, first_closed, queue):
    """CPU-only process: do not import torch here."""
    try:
        conn = Client(tuple(address), authkey=AUTHKEY)
        upload0 = time.perf_counter_ns()
        conn.send({"command": "register", "owner": owner})
        reply = conn.recv()
        upload1 = time.perf_counter_ns()
        if not reply.get("ok"):
            raise RuntimeError("registration failed")
        timings, selections, last_output, last_scores, observations = [], [], None, None, []
        total = warmup + repeats
        for index in range(total):
            # Pair offered load without charging barrier skew to the episode.
            episode_barrier.wait(timeout=120)
            begin = time.perf_counter_ns()
            conn.send({"command": "diagnose"})
            scores = list(struct.unpack("<12f", conn.recv()["scores_fp32"]))
            last_scores = scores
            # Stable descending rank; the decision remains in this client.
            selected = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[owner]
            conn.send({"command": "apply", "selected": selected})
            last_output = list(struct.unpack("<768f", conn.recv()["output_fp32"]))
            observations.append({"episode": index, "warmup": index < warmup,
                                 "scores": scores, "selected": selected,
                                 "output": last_output})
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            if index >= warmup:
                timings.append(elapsed)
                selections.append(selected)
        survival = None
        if owner == 0:
            conn.send({"command": "close"})
            conn.recv()
            conn.close()
            first_closed.set()
        else:
            if not first_closed.wait(120):
                raise TimeoutError("owner 0 did not close")
            begin = time.perf_counter_ns()
            conn.send({"command": "diagnose"})
            scores = list(struct.unpack("<12f", conn.recv()["scores_fp32"]))
            last_scores = scores
            selected = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[1]
            conn.send({"command": "apply", "selected": selected})
            last_output = list(struct.unpack("<768f", conn.recv()["output_fp32"]))
            survival = {"latency_ms": (time.perf_counter_ns() - begin) / 1e6,
                        "selected": selected, "scores": scores,
                        "output": last_output}
            conn.send({"command": "close"})
            conn.recv()
            conn.close()
        queue.put({"ok": True, "owner": owner,
                   "registration_ms": (upload1 - upload0) / 1e6,
                   "timing": _summary(timings), "selections": selections,
                   "last_scores": last_scores,
                   "observations": observations,
                   "last_output": last_output, "post_owner_close_survival": survival,
                   "logical_output_bytes": {"diagnose_response": 12 * 4,
                                            "apply_response": 768 * 4},
                   "transport": "authenticated multiprocessing.connection framing with raw FP32 response bodies; framing/pickle overhead not measured separately"})
    except BaseException as error:
        queue.put({"ok": False, "owner": owner,
                   "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc()})


def run_central(ctx, fixture, module_name, repeats, warmup):
    parent_ready, child_ready = ctx.Pipe(duplex=False)
    server_results = ctx.Queue()
    server = ctx.Process(target=_worker,
                         args=(str(fixture), module_name, child_ready, server_results),
                         name="native-slice-cuda-worker")
    server.start()
    if not parent_ready.poll(120):
        server.terminate()
        server.join()
        raise TimeoutError("CUDA worker did not become ready")
    startup = parent_ready.recv()
    if "error" in startup:
        server.join()
        detail = server_results.get()
        raise RuntimeError(detail.get("traceback", startup["error"]))
    first_closed = ctx.Event()
    episode_barrier = ctx.Barrier(2)
    client_results = ctx.Queue()
    clients = [ctx.Process(target=_client,
                           args=(owner, startup["address"], repeats, warmup,
                                 episode_barrier, first_closed, client_results),
                           name=f"native-slice-cpu-client-{owner}")
               for owner in (0, 1)]
    for process in clients:
        process.start()
    results = [client_results.get(timeout=300) for _ in clients]
    for process in clients:
        process.join(10)
    server.join(30)
    if server.is_alive():
        server.terminate()
        server.join()
        raise TimeoutError("CUDA worker did not exit")
    worker_result = server_results.get(timeout=10)
    failures = [item for item in results + [worker_result] if not item.get("ok")]
    if failures:
        raise RuntimeError("central arm failed:\n" + "\n".join(
            item.get("traceback", item.get("error", "unknown")) for item in failures))
    return {"startup": startup, "clients": sorted(results, key=lambda x: x["owner"]),
            "cleanup": worker_result,
            "timed_scope": "client send(diagnose) through receive(apply), including two RPC round trips, D2H results, and client Python selection",
            "execution_shape": "two independent CPU-only clients use a per-episode pre-timing barrier to offer paired overlapping episodes; one CUDA worker multiplexes their diagnose/apply commands",
            "onboarding_comparability": "incomparable: fixture and private clones are preloaded by the worker"}


def run_local(fixture_path, module_name, repeats, warmup):
    import torch
    _cuda_policy(torch)
    diagnose, apply_selected = _program(module_name)
    load0 = time.perf_counter_ns()
    fixture = _load_fixture(torch, fixture_path)
    load1 = time.perf_counter_ns()
    weight, mask = fixture["weight"].to("cuda"), fixture["mask"].to("cuda")
    private = [(fixture["donor"].to("cuda").clone(),
                fixture["recipient"].to("cuda").clone()) for _ in (0, 1)]
    torch.cuda.synchronize()
    onboard1 = time.perf_counter_ns()
    clients = []
    for owner in (0, 1):
        timings, selections, last, last_scores, observations = [], [], None, None, []
        donor, recipient = private[owner]
        for index in range(warmup + repeats):
            begin = time.perf_counter_ns()
            scores, diagnose_temporaries = diagnose(torch, donor, recipient, mask, weight)
            last_scores = scores.detach().cpu().contiguous().tolist()
            selected = sorted(range(len(last_scores)),
                              key=lambda i: (-last_scores[i], i))[owner]
            output, apply_temporaries = apply_selected(
                torch, donor, recipient, weight, selected)
            last = output.detach().cpu().contiguous().tolist()
            if len(last) == 1:
                last = last[0]
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            observations.append({"episode": index, "warmup": index < warmup,
                                 "scores": last_scores, "selected": selected,
                                 "output": last})
            del scores, output, diagnose_temporaries, apply_temporaries
            if index >= warmup:
                timings.append(elapsed)
                selections.append(selected)
        clients.append({"owner": owner, "timing": _summary(timings),
                        "selections": selections, "last_scores": last_scores,
                        "last_output": last, "observations": observations})
        if owner == 0:
            private[0] = None
    del private
    torch.cuda.synchronize()
    return {"fixture_load_ms": (load1 - load0) / 1e6,
            "cuda_onboarding_ms": (onboard1 - load1) / 1e6,
            "clients": clients,
            "timed_scope": "direct diagnose through apply, including result-dependent Python selection and synchronization",
            "execution_shape": "one application process runs the two client identities sequentially in a single work loop",
            "onboarding_comparability": "incomparable: direct in-process fixture load"}


def _comparison(torch, actual, expected):
    actual = torch.tensor(actual, dtype=torch.float32).reshape(-1)
    expected = expected.detach().cpu().to(torch.float32).reshape(-1)
    delta = (actual - expected).abs()
    return {"torch_equal": bool(torch.equal(actual, expected)),
            "max_abs_error": float(delta.max().item()),
            "allclose_rtol_1e-4_atol_1e-5": bool(torch.allclose(
                actual, expected, rtol=1e-4, atol=1e-5))}


def _validate_equivalence(central, local, fixture_path):
    import torch
    fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
    for name in ("reference_scores", "reference_outputs", "selected_heads"):
        if name not in fixture:
            raise ValueError(f"fixture missing required reference field {name!r}")
    if tuple(fixture["reference_scores"].shape) != (12,):
        raise ValueError("reference_scores must have shape [12]")
    if tuple(fixture["reference_outputs"].shape) != (2, 1, 768):
        raise ValueError("reference_outputs must have shape [2,1,768]")
    selected_heads = [int(value) for value in fixture["selected_heads"]]
    if len(selected_heads) != 2:
        raise ValueError("selected_heads must contain two entries")
    checks, failures = [], []
    for arm_name, arm in (("central", central), ("local_native", local)):
        for owner, client in enumerate(arm["clients"]):
            observations = list(client["observations"])
            survival = client.get("post_owner_close_survival")
            if survival is not None:
                observations.append({"episode": "post_owner_0_close", **survival})
            for observation in observations:
                score_check = _comparison(
                    torch, observation["scores"], fixture["reference_scores"])
                output_check = _comparison(
                    torch, observation["output"], fixture["reference_outputs"][owner])
                selected_ok = observation["selected"] == selected_heads[owner]
                check = {"arm": arm_name, "owner": owner,
                         "episode": observation["episode"],
                         "warmup": observation.get("warmup", False),
                         "selected": observation["selected"],
                         "declared_selected_head": selected_heads[owner],
                         "selected_matches": selected_ok,
                         "scores_vs_reference": score_check,
                         "output_vs_reference": output_check}
                checks.append(check)
                if not (selected_ok and score_check["allclose_rtol_1e-4_atol_1e-5"]
                        and output_check["allclose_rtol_1e-4_atol_1e-5"]):
                    failures.append({"arm": arm_name, "owner": owner,
                                     "episode": observation["episode"],
                                     "selected_matches": selected_ok,
                                     "scores": score_check, "output": output_check})
    return {"passed": not failures, "rtol": 1e-4, "atol": 1e-5,
            "every_return_checked": True, "checks": checks,
            "failing_episodes": failures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=positive, default=12)
    parser.add_argument("--warmup", type=nonnegative, default=2)
    parser.add_argument("--program-module", default=DEFAULT_PROGRAM,
                        help="module exporting diagnose and apply_selected")
    args = parser.parse_args(argv)
    if not args.fixture.is_file():
        parser.error(f"fixture does not exist: {args.fixture}")
    if args.output.exists():
        parser.error(f"refusing to overwrite output: {args.output}")
    # Spawn prevents the CPU-only clients from inheriting an initialized CUDA
    # context.  Central exits before local initializes CUDA in this process.
    ctx = mp.get_context("spawn")
    central = run_central(ctx, args.fixture.resolve(), args.program_module,
                          args.repeats, args.warmup)
    local = run_local(args.fixture.resolve(), args.program_module,
                      args.repeats, args.warmup)
    report = {
        "schema": "native-activation-slice-v1",
        "fixture": str(args.fixture.resolve()),
        "program_module": args.program_module,
        "precision": "FP32; CUDA matmul TF32 disabled; torch CPU threads=1",
        "repeats": args.repeats,
        "warmup": args.warmup,
        "central": central,
        "local_native": local,
        "equivalence": _validate_equivalence(central, local, args.fixture.resolve()),
        "limitations": [
            "Bounded activation projection analysis over captured pretrained-model inputs; not a transformer execution or causal-effect measurement.",
            "The specialized server is a capable native comparison, not a production Djinn path.",
            "Central and local onboarding differ and must not be compared; repeated request intervals are the measurement.",
            "JSON list serialization adds framing/serialization cost; response payloads contain 48 and 3072 FP32 data bytes.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    status = "ok" if report["equivalence"]["passed"] else "reference_mismatch"
    print(json.dumps({"status": status, "output": str(args.output),
                      "failing_episodes": report["equivalence"]["failing_episodes"]}))
    return 0 if report["equivalence"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
