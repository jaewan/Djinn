"""Actual-checkpoint adapters; GPU acquisition is exclusively main-guard owned.

G50 reuses the already qualified independent HF reference, pinned-host LRU,
normal public turnover, and append-only observer ledger. P128 is a distinct
full-forward qualification, not a G50 result or a comparative timing campaign.
No historical helpers, production code, checkpoint configs, or paper files are
rewritten by this module.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.actual_roster import protocol as p

REPO = Path(__file__).resolve().parents[3]
MODULE = "OSDI_Evaluation.resubmission_replay.actual_roster.service"
SCHEMA = "r9ai-service-status/1"
GPU_ROLES = ("reference", "baseline", "public", "p128-reference", "p128-public")
GUARD_ENVIRONMENT = "R9AI_GUARD"


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def assert_guard(spec):
    if os.environ.get(GUARD_ENVIRONMENT) != _fingerprint(spec):
        raise RuntimeError("actual-roster main-owned guard required")
    roots = {Path(row["snapshot"]).parents[2] for row in spec["models"].values()}
    if len(roots) != 1 or os.environ.get("HF_HUB_CACHE") != str(next(iter(roots))):
        raise RuntimeError("guard must select the frozen checkpoint cache")


def source_files(root=REPO):
    """Concrete clone-relative execution closure, never the manuscript repo."""
    root = Path(root).resolve()
    folders = [root / "djinn", root / "OSDI_Evaluation/resubmission_continuation"]
    folders += [root / "OSDI_Evaluation/resubmission_replay" / name for name in
                ("actual_roster", "original_roster", "switching_compare", "switching_pilot",
                 "switching_policy", "forward_overhead")]
    files = set()
    for folder in folders:
        for path in folder.rglob("*"):
            rel = path.relative_to(root)
            if (path.parent == root / "OSDI_Evaluation/resubmission_replay/actual_roster"
                    and path.name in {"reduce.py", "test_reduce.py", "REVIEW_HANDOFF.md"}):
                # The independent reader is not part of this producer's
                # execution closure. It captures its own later evaluation
                # source, allowing review to overlap native acquisition.
                continue
            if (path.is_file() and not path.is_symlink() and path.suffix in {".py", ".json", ".md"}
                    and not set(rel.parts) & {"artifacts", "executed_source", "__pycache__"}):
                files.add(path)
    for name in ("pyproject.toml", "requirements/replay-py311-cu128.txt"):
        if (root / name).is_file():
            files.add(root / name)
    # The guard imports these helpers without running their older acquisition
    # paths. Preserve their actual source, not their manuscript prerequisites.
    for name in ("whitebox_13b_actual/shared_guard.py", "whitebox_13b_actual/protocol.py",
                 "whitebox_13b_actual/support.py", "whitebox_13b/protocol.py",
                 "model_readiness/readiness.py"):
        path = root / "OSDI_Evaluation/resubmission_replay" / name
        if path.is_file():
            files.add(path)
    return sorted(files)


def capture_sources(out, scope_path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    entries = []
    for path in sorted(set(source_files() + [Path(scope_path).resolve()])):
        rel = path.relative_to(REPO) if path.is_relative_to(REPO) else Path("external_scope") / path.name
        target = out / "executed_source" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        before = _sha(path)
        shutil.copyfile(path, target)
        if _sha(target) != before or _sha(path) != before:
            raise RuntimeError("source changed during capture: " + str(path))
        entries.append({"original": str(path), "file": str(target.relative_to(out)),
                        "sha256": before, "bytes": target.stat().st_size})
    _write(out / "source_manifest.json", {"schema": "r9ai-source/1", "source_root": str(REPO),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "invocation": list(sys.argv), "files": entries,
        "paper_provenance": "manuscript excluded; upstream source claims are not reconstructed"})
    return entries


def configured(spec):
    """Process-local replacement of profile seams, restored even on failure."""
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    stack = ExitStack()
    frozen_json = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    frozen_digest = _fingerprint(spec)
    def loader(path):
        if _fingerprint(json.loads(Path(path).read_text())) != frozen_digest:
            raise ValueError("actual-roster scope changed inside acquisition")
        # Parent run/guard validate full checkpoint payloads before and after
        # acquisition. This local scope seam does not claim stat==SHA256 and
        # never hides a 33GB hash pass inside a request/observer interval.
        return json.loads(frozen_json)
    stack.enter_context(patch.object(public, "PORTS", spec["ports"]))
    stack.enter_context(patch.object(public, "load_protocol", loader))
    stack.enter_context(patch.object(pilot.scope, "load_protocol", loader))
    stack.enter_context(patch.object(pilot.scope, "protocol", lambda: json.loads(frozen_json)))
    stack.enter_context(patch.object(pilot.scope, "SCHEMA", spec["schema"]))
    return stack


def forward_contract(identity):
    ids = identity["forward_input_ids"]
    if len(ids) != 128:
        raise ValueError("P128 requires the actual frozen 128-token input")
    return {"input_ids": [list(ids)], "attention_mask": [[1] * 128],
        "position_ids": [list(range(128))], "use_cache": True, "return_dict": True,
        "flag_source": "model_config_defaults_verified_at_worker"}


def forward_inputs(identity, torch, *, device="cpu"):
    contract = forward_contract(identity)
    # The wire accepts tensor inputs only. Booleans above are verified defaults,
    # not fictitious kwargs that a serializer would silently discard.
    return {key: torch.tensor(contract[key], dtype=torch.long, device=device)
            for key in ("input_ids", "attention_mask", "position_ids")}


def _defaults(model):
    value = {"effective_use_cache": bool(model.config.use_cache),
             "effective_return_dict": bool(model.config.use_return_dict)}
    if not all(value.values()):
        raise RuntimeError("P128 requires verified true model cache/return-dict defaults")
    return value


def _cache_observation(cache, torch):
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    if not isinstance(cache, (tuple, list)) or not cache:
        raise TypeError("P128 requires an observed nonempty KV cache")
    tensors = [tensor for layer in cache for tensor in layer]
    if not tensors or any(not torch.is_tensor(tensor) or tensor.ndim < 3 for tensor in tensors):
        raise TypeError("unqualified cache tensor structure")
    lengths = {tensor.shape[-2] for tensor in tensors}
    if len(lengths) != 1:
        raise ValueError("KV tensors disagree on the cache boundary")
    return {"cache_length": next(iter(lengths)),
            "kv_tensor_bytes": sum(tensor.numel() * tensor.element_size() for tensor in tensors),
            "kv_tensor_count": len(tensors), "kv_dtypes": sorted({str(t.dtype) for t in tensors}),
            "kv_devices": sorted({str(t.device) for t in tensors})}


def p128_reference(spec, out):
    """Independent ordinary HF forwards; no Djinn decode/forward helper."""
    import torch
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    result = {"schema": "r9ai-p128-reference/1", "completed": False, "models": {},
              "timing_comparison": False, "reference": "ordinary native HF forward, repeated twice"}
    try:
        for key, identity in spec["models"].items():
            model = baseline._load(identity, torch.float16).to("cuda:0")
            defaults = _defaults(model)
            inputs = forward_inputs(identity, torch, device="cuda:0")
            row = dict(identity, outputs=[], forward_contract=forward_contract(identity), **defaults)
            result["models"][key] = row
            for repeat in range(2):
                with torch.no_grad():
                    output = model(**inputs)
                logits = output.logits.detach().cpu()
                shape = [1, 128, identity["config"]["vocab_size"]]
                if list(logits.shape) != shape or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                    raise AssertionError("P128 native output is not complete finite raw FP32 logits")
                name = f"p128_reference_{key}_{repeat}.pt"
                torch.save(logits, Path(out) / name)
                row["outputs"].append({"logits_file": name, "shape": shape, "dtype": str(logits.dtype),
                    **_cache_observation(output.past_key_values, torch)})
                del output, logits
            first, second = [torch.load(Path(out) / item["logits_file"], weights_only=True)
                             for item in row["outputs"]]
            if not torch.equal(first, second):
                raise AssertionError("P128 complete native output is not repeatable")
            del first, second, inputs, model
            torch.cuda.synchronize()
            row["resources"] = dict(baseline.process_memory(), **baseline._cuda_memory())
            if row["resources"]["peak_rss_bytes"] > spec["host_budget_bytes"]:
                raise RuntimeError("P128 reference host budget exceeded")
        result["completed"] = True
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        _write(Path(out) / "p128_reference.json", result)


@contextmanager
def p128_worker_observation(out):
    """Untimed qualification: actual root kwargs/cache, no inferred ACK proof."""
    import torch
    from djinn.server.server import DjinnServer
    from djinn.server.hybrid_executor import HybridExecutor
    old_load = DjinnServer._load_registration_model_sync
    old_execute = HybridExecutor.execute_with_lazy_outputs
    handles, rows = [], []
    owner = None

    async def execute(self, model, inputs, *args, **kwargs):
        nonlocal owner
        if owner is not None:
            raise RuntimeError("overlapping P128 qualification")
        owner = kwargs.get("session_id")
        try:
            return await old_execute(self, model, inputs, *args, **kwargs)
        finally:
            owner = None

    def loaded(self, *args, **kwargs):
        model = old_load(self, *args, **kwargs)
        active = []
        def before(module, args, kwargs):
            # Meta simulation is not an executed CUDA forward. Preserve only
            # real root forwards and their concrete input vectors.
            if kwargs.get("input_ids") is None or kwargs["input_ids"].device.type != "cuda":
                active.append(None)
                return
            row = {"name": module.config._name_or_path, "revision": module.config._commit_hash,
                   "owner": owner, "input_keys": sorted(kwargs), "start_ns": time.monotonic_ns(),
                   "kwargs": {key: kwargs[key].detach().cpu().tolist() for key in
                              ("input_ids", "attention_mask", "position_ids")}, **_defaults(module)}
            if kwargs.get("past_key_values") is not None:
                raise RuntimeError("P128 must begin without prior KV")
            rows.append(row)
            active.append(row)
        def after(module, args, kwargs, output):
            row = active.pop()
            if row is not None:
                row.update(end_ns=time.monotonic_ns(), shape=list(output.logits.shape),
                           dtype=str(output.logits.dtype), **_cache_observation(output.past_key_values, torch))
        handles.extend((model.register_forward_pre_hook(before, with_kwargs=True),
                        model.register_forward_hook(after, with_kwargs=True)))
        return model
    try:
        with patch.object(DjinnServer, "_load_registration_model_sync", loaded), \
             patch.object(HybridExecutor, "execute_with_lazy_outputs", execute):
            yield
    finally:
        for handle in handles:
            handle.remove()
        _write(Path(out) / "p128_worker_contract.json", {"schema": "r9ai-p128-worker/1", "forwards": rows,
            "scope": "actual root CUDA inputs and cache outputs; diagnostic CPU reads are not timing evidence"})


async def drive_p128_request(out, spec, key, ordinal, *, manager, model, close_session,
                             torch, capture_replies, decode_response, observe, report):
    """One real full-forward request; dependencies permit CPU control-flow tests."""
    from OSDI_Evaluation.resubmission_replay.switching_compare.public import _encode_complete
    identity = spec["models"][key]
    owner = f"r9ai-p128-{key}"
    row = {"ordinal": ordinal, "model": key, "owner": owner, "revision": identity["revision"],
           "input_ids": identity["forward_input_ids"], "forward_contract": forward_contract(identity),
           "before": observe(), "generated_tokens": 0, "hints": {
               "use_generate": False, "session_id": owner, "execution_phase": "llm_prefill"}}
    report["requests"].append(row)  # Failures remain represented, not silently omitted.
    row["registration_start_ns"] = time.monotonic_ns()
    fingerprint = await manager.register_model(model)
    row["registration_end_ns"] = time.monotonic_ns()
    report["fingerprints"][key] = row["fingerprint"] = fingerprint
    row["registered"] = observe()
    registration = row["registered"]["registrations"][fingerprint]
    if registration["allocation_end"] - registration["allocation_start"] != identity["expected_ring_bytes"]:
        raise RuntimeError("P128 observed ring footprint differs from frozen geometry")
    previous = len(capture_replies)
    row["request_start_ns"] = time.monotonic_ns()
    output, metrics = await manager.execute_model(model, forward_inputs(identity, torch),
                                                  hints=row["hints"], return_metrics=True)
    row["output_received_ns"] = time.monotonic_ns()
    row.update(metrics=metrics, returned_session_id=metrics.get("session_id"))
    row["close_start_ns"] = time.monotonic_ns()
    if row["returned_session_id"] and row["returned_session_id"] != owner:
        row["unexpected_owner_close"] = await close_session(row["returned_session_id"])
    row["close"] = await close_session(owner)
    row["close_end_ns"] = row["service_cycle_end_ns"] = time.monotonic_ns()
    row["close_success"] = row["close"].get("status") == "success" and row["close"].get("session_id") == owner
    if not row["close_success"] or row["returned_session_id"] != owner:
        raise RuntimeError("P128 returned/closed session identity differs")
    expected = [1, 128, identity["config"]["vocab_size"]]
    if (not torch.is_tensor(output) or output.device.type != "cpu" or output.dtype != torch.float32
            or list(output.shape) != expected or not torch.isfinite(output).all()):
        raise TypeError("P128 requires complete finite raw FP32 CPU logits")
    if len(capture_replies) != previous + 1:
        raise RuntimeError("P128 requires one complete wire response")
    kind, payload = capture_replies[-1]
    decoded, wire_metrics, status, message = decode_response(payload)
    row["complete_decoded_response"] = _encode_complete({"message_type": int(kind), "status": status,
        "message": message, "metrics": wire_metrics, "result": decoded}, out, f"p128_wire_{key}")
    row.update(logits_file=f"p128_public_{key}.pt", logits_shape=expected, logits_dtype=str(output.dtype))
    torch.save(output, Path(out) / row["logits_file"])
    row["after"] = observe()
    return row


async def p128_client(out, spec):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger

    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("P128 client must be GPU-free")
    initialized = await djinn.init_async(server_address=f"127.0.0.1:{spec['ports']['data']}",
                                        auto_connect=True, intercept_huggingface=True)
    if initialized.get("status") != "success":
        raise RuntimeError("P128 client initialization failed")
    manager = get_model_manager()
    coordinator = manager.coordinator
    original = coordinator._send_tcp_request
    replies, decoder = [], ledger.Decoder()
    connection = ledger.ReceivingConnection(public.Client(("127.0.0.1", spec["ports"]["observer"]),
                                                          authkey=public.AUTH), decoder)
    result = {"schema": "r9ai-p128-public/1", "completed": False, "requests": [], "fingerprints": {},
              "setup_start_ns": time.monotonic_ns(), "client_visible_gpus": 0,
              "client_cuda_initialized": False, "timing_comparison": False,
              "setup_profile": "one model registered before each full forward, then retired; no global warm-setup claim"}

    def observe(command="stats"):
        connection.send(command)
        answer = connection.recv()
        if not answer.get("ok"):
            raise RuntimeError("P128 worker observation failed: " + repr(answer))
        return answer["result"]

    async def captured(address, kind, payload, *args, **kwargs):
        reply = await original(address, kind, payload, *args, **kwargs)
        if kind == MessageType.EXECUTE_MODEL:
            replies.append(reply)
        return reply

    coordinator._send_tcp_request = captured
    try:
        result["initial"] = observe()
        result["setup_finished_ns"] = time.monotonic_ns()
        for ordinal, (key, identity) in enumerate(spec["models"].items()):
            model = transformers.AutoModelForCausalLM.from_pretrained(identity["model_id"], revision=identity["revision"])
            row = await drive_p128_request(out, spec, key, ordinal, manager=manager, model=model,
                close_session=djinn.close_session_async, torch=torch, capture_replies=replies,
                decode_response=ModelExecutionSerializer.deserialize_execute_response, observe=observe, report=result)
            fingerprint = row["fingerprint"]
            start = time.monotonic_ns()
            kind, payload = await coordinator._send_tcp_request(coordinator._address_for(None),
                MessageType.REGISTER_MODEL, SecureSerializer.serialize_request({
                    "model_cache_action": "retire", "fingerprint": fingerprint}))
            response = SecureSerializer.deserialize_response(payload)
            row["retirement"] = {"start_ns": start, "end_ns": time.monotonic_ns(),
                                 "wire_message_type": int(kind), "response": response}
            if response.get("status") != "success":
                raise RuntimeError("P128 model retirement refused")
            row["after_retirement"] = observe()
        result.update(completed=True, final=observe())
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        coordinator._send_tcp_request = original
        result["client_memory"] = public.process_memory()
        result["client_cuda_initialized"] = torch.cuda.is_initialized()
        _write(Path(out) / "p128_result.json", ledger.normalize(result))
        _write(Path(out) / "copy_ledger.json", decoder.artifact())
        try:
            observe("stop")
        finally:
            connection.close()
            tail_memory = public.process_memory()
            _write(Path(out) / "client_tail.json", {"memory": tail_memory,
                "monotonic_ns": time.monotonic_ns(), "failure": result.get("error"),
                "scope": "client VmHWM after complete result and ledger serialization"})
            if tail_memory["peak_rss_bytes"] > spec["client_host_limit_bytes"]:
                raise RuntimeError("P128 client serialization exceeded its declared host cap")
    return 0 if result["completed"] else 2


async def child(role, out, mode):
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    out = Path(out)
    spec = p.load_scope(out / "protocol.json", verify_payloads=False)
    assert_guard(spec)
    with configured(spec):
        if role == "worker":
            with p128_worker_observation(out) if mode == "p128" else ExitStack():
                await pilot.worker(out)
            return 0
        return await p128_client(out, spec) if mode == "p128" else await pilot.client(out)


def _public_children(spec, out, *, mode):
    for port in spec["ports"].values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    env = dict(os.environ, **spec["worker_environment"],
        GENIE_CONTROL_PORT=str(spec["ports"]["control"]), GENIE_DATA_PORT=str(spec["ports"]["data"]),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    worker = None
    try:
        with (out / "worker.log").open("x") as log:
            worker = subprocess.Popen([sys.executable, "-B", "-m", MODULE, "worker", "--out", str(out), "--mode", mode],
                                      env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
            deadline = time.monotonic() + min(180, spec.get("deadline_s", 180))
            while not (out / "ready.json").is_file():
                if worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("actual-roster worker startup failed")
                time.sleep(.1)
            with (out / "client.log").open("x") as log:
                client_env = dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(spec["ports"]["client_control"]),
                                  GENIE_DATA_PORT=str(spec["ports"]["client_data"]))
                result = subprocess.run([sys.executable, "-B", "-m", MODULE, "client", "--out", str(out), "--mode", mode],
                    env=client_env, stdout=log, stderr=subprocess.STDOUT, timeout=spec.get("deadline_s", 1800), cwd=REPO)
            worker.wait(timeout=60)
            if result.returncode or worker.returncode:
                raise RuntimeError("actual-roster public child failed; logs/result retained")
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try: worker.wait(timeout=5)
            except subprocess.TimeoutExpired: worker.kill(); worker.wait(timeout=5)


def run(role, out, scope_path):
    if role not in GPU_ROLES:
        raise ValueError("unknown actual-roster acquisition role")
    spec = p.load_scope(scope_path, verify_payloads=True)
    assert_guard(spec)
    out = Path(out).resolve()
    entries = capture_sources(out, scope_path)
    _write(out / "protocol.json", spec)
    _write(out / "spec.json", spec)
    status = {"schema": SCHEMA, "role": role, "completed": False, "timing_comparison": False,
        "start_ns": time.monotonic_ns(), "scope_sha256": _fingerprint(spec),
        "endpoint": "complete raw FP32 logits; G50 also includes all 50 generated IDs",
        "inherited_baseline_label_caveat": "Legacy baseline prose says FP16 logits; selected actual HF heads return raw FP32. Actual dtype and complete values are checked."}
    try:
        from OSDI_Evaluation.resubmission_replay.original_roster.adapters import stack
        torch, transformers = stack()
        torch.set_num_threads(1)
        status["environment"] = {"python": sys.version, "torch": torch.__version__,
                                 "transformers": transformers.__version__, "executable": sys.executable}
        if role in {"reference", "baseline"}:
            from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
            baseline.validate_spec(spec)
            (baseline.run_reference if role == "reference" else baseline.run_baseline)(spec, out)
        elif role == "p128-reference":
            p128_reference(spec, out)
        else:
            _public_children(spec, out, mode="p128" if role == "p128-public" else "g50")
        status["completed"] = True
    except BaseException as exc:
        status.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        changes = [entry["original"] for entry in entries if not Path(entry["original"]).is_file()
                   or _sha(entry["original"]) != entry["sha256"]]
        status["source_unchanged"] = not changes
        status["completed"] &= not changes
        try: status["checkpoint_unchanged"] = p.load_scope(scope_path, verify_payloads=True) == spec
        except BaseException as exc:
            status.update(checkpoint_unchanged=False, checkpoint_error=repr(exc))
        status["completed"] &= status["checkpoint_unchanged"]
        status["end_ns"] = time.monotonic_ns()
        _write(out / "source_boundary.json", {"unchanged": not changes, "changed_sources": changes})
        _write(out / "status.json", status)
        from OSDI_Evaluation.resubmission_continuation.evidence import seal
        seal(out)
    return 0 if status["completed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=GPU_ROLES + ("worker", "client"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", "--protocol", dest="scope", type=Path)
    parser.add_argument("--mode", choices=("g50", "p128"), default="g50")
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role in {"worker", "client"}:
        return asyncio.run(child(args.role, args.out, args.mode))
    if not args.i_have_gpu_approval or args.scope is None:
        raise RuntimeError("main GPU approval, scope, and actual guard required")
    return run(args.role, args.out, args.scope)


if __name__ == "__main__":
    raise SystemExit(main())
