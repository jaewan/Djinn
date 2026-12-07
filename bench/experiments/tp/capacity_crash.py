"""LOCAL_LOOPBACK capacity sweep and ack-loss goodput campaigns.

Not a paper result. Not two-host. Protocol:
`experiments/asplos_tensor_process_capacity_crash_protocol_v1.md`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch

BENCH = Path(__file__).resolve().parents[2]
for source in (BENCH, BENCH.parent):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from djinn.server.compiler_selective_capsule import _state_items
from djinn.core.tensor_process_wire import (
    TENSOR_PROCESS_PROTOCOL_VERSION,
    tensor_process_request_digest,
)
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.session_manager import AUTO_VMU, SessionManager
from djinn.server.tensor_process_runtime import TensorProcessRuntime
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from tests.test_compiler_selective_capsule import TinyFrozenBackbone, _native_step

CAPACITY_NS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768)
ALLOCATED_BUDGET_BYTES = 40 * 1024 ** 3
WORKER_ID = "tp-capacity"
EPOCH = "capacity-crash-epoch"


def _stub_lzma() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


def build_program(program: str, device: torch.device, seed: int):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if program == "tiny":
        module = TinyFrozenBackbone().to(device).train()
        inputs = torch.randn(8, 4, device=device)
        target = torch.randint(0, 2, (8,), device=device)
        return module, inputs, target
    _stub_lzma()
    import torchvision
    module = torchvision.models.resnet18(weights=None).to(device).train()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
    inputs = torch.randn(2, 3, 64, 64, device=device)
    target = torch.tensor([2, 7], device=device)
    return module, inputs, target


def _cuda_mem(device: torch.device) -> dict[str, int]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"allocated": 0, "reserved": 0}
    return {
        "allocated": int(torch.cuda.memory_allocated(device)),
        "reserved": int(torch.cuda.memory_reserved(device)),
    }


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text


def make_runtime(device: torch.device) -> tuple[TensorProcessRuntime, SessionManager]:
    sessions = SessionManager(
        # AUTO_VMU keeps the historical behaviour (attach a global VMU if one
        # exists); vmu=None now means "no VMU" and would drop arena accounting.
        vmu=AUTO_VMU, heartbeat_timeout_secs=600, monitor_interval_secs=600,
    )
    store = PersistentStateStore(device=device, session_manager=sessions)
    runtime = TensorProcessRuntime(
        device=device, sessions=sessions, store=store,
        worker_generation=1, worker_process_epoch=EPOCH, worker_id=WORKER_ID,
    )
    return runtime, sessions


def djinn_adopt(
    runtime: TensorProcessRuntime,
    sessions: SessionManager,
    *,
    session_id: str,
    deployed: dict[str, Any],
) -> dict[str, Any]:
    sessions.create_session(session_id=session_id)
    sessions.accept_epoch(session_id, 1)
    request = {
        "protocol_version": TENSOR_PROCESS_PROTOCOL_VERSION,
        "worker_id": WORKER_ID,
        "worker_generation": 1,
        "worker_process_epoch": EPOCH,
        "session_id": session_id,
        "session_epoch": 1,
        "certificate_identity_digest": deployed["certificate_identity_digest"],
        "text_artifact_digest": deployed["text_artifact_digest"],
        "request_id": f"adopt-{session_id}",
        "expected_text_generation": 0,
        "output_mode": "materialize",
        "request_digest": "",
    }
    request["request_digest"] = tensor_process_request_digest(
        worker_id=WORKER_ID,
        worker_generation=1,
        worker_process_epoch=EPOCH,
        session_id=session_id,
        session_epoch=1,
        certificate_identity_digest=deployed["certificate_identity_digest"],
        text_artifact_digest=deployed["text_artifact_digest"],
        graph_id=None,
        continuation_id=None,
        request_id=request["request_id"],
        expected_logical_data_versions=None,
        expected_text_generation=0,
        output_mode="materialize",
        inputs=None,
        target=None,
    )
    return runtime.adopt(request)


def djinn_execute(
    runtime: TensorProcessRuntime,
    *,
    session_id: str,
    deployed: dict[str, Any],
    adopted: dict[str, Any],
    versions: dict[str, int],
    request_id: str,
    inputs: tuple[torch.Tensor, ...],
    target: torch.Tensor,
) -> dict[str, Any]:
    host_inputs = tuple(tensor.detach().cpu() for tensor in inputs)
    host_target = target.detach().cpu()
    request = {
        "protocol_version": TENSOR_PROCESS_PROTOCOL_VERSION,
        "worker_id": WORKER_ID,
        "worker_generation": 1,
        "worker_process_epoch": EPOCH,
        "session_id": session_id,
        "session_epoch": 1,
        "certificate_identity_digest": deployed["certificate_identity_digest"],
        "text_artifact_digest": deployed["text_artifact_digest"],
        "graph_id": adopted["graph_id"],
        "continuation_id": adopted["continuation_id"],
        "request_id": request_id,
        "expected_logical_data_versions": dict(versions),
        "expected_text_generation": 0,
        "output_mode": "materialize",
        "inputs": host_inputs,
        "target": host_target,
        "request_digest": "",
    }
    request["request_digest"] = tensor_process_request_digest(
        worker_id=WORKER_ID,
        worker_generation=1,
        worker_process_epoch=EPOCH,
        session_id=session_id,
        session_epoch=1,
        certificate_identity_digest=deployed["certificate_identity_digest"],
        text_artifact_digest=deployed["text_artifact_digest"],
        graph_id=adopted["graph_id"],
        continuation_id=adopted["continuation_id"],
        request_id=request_id,
        expected_logical_data_versions=dict(versions),
        expected_text_generation=0,
        output_mode="materialize",
        inputs=host_inputs,
        target=host_target,
    )
    return runtime.execute(request)


def _snapshot_row(inventory: dict[str, Any], device: torch.device) -> dict[str, Any]:
    mem = _cuda_mem(device)
    return {
        "N": inventory["N_sessions"],
        "unique_text_tokens": inventory["unique_text_tokens"],
        "physical_state_bytes": inventory["physical_state_bytes"],
        "expected_steady_bytes": inventory["expected_steady_bytes"],
        "R_bytes": inventory["R_bytes"],
        "D_bytes": inventory["D_bytes"],
        "cuda_allocated": mem["allocated"],
        "cuda_reserved": mem["reserved"],
        "oom": False,
    }


def _run_capacity_arm(
    *,
    name: str,
    device: torch.device,
    ns: tuple[int, ...],
    adopt_one: Callable[[int], None],
    inventory: Callable[[], dict[str, Any]],
    execute_n4: Callable[[], None] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    adopted = 0
    stopped = "completed"
    for n in ns:
        try:
            while adopted < n:
                adopt_one(adopted)
                adopted += 1
                if device.type == "cuda" and _cuda_mem(device)["allocated"] > ALLOCATED_BUDGET_BYTES:
                    raise RuntimeError("allocated exceeded 40 GiB budget")
            if n == 4 and execute_n4 is not None:
                execute_n4()
            inv = inventory()
            row = _snapshot_row(inv, device)
            row["matches_expected"] = row["physical_state_bytes"] == row["expected_steady_bytes"]
            rows.append(row)
        except Exception as exc:
            if not (_is_oom(exc) or "40 gib" in str(exc).lower()):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            inv = inventory()
            row = _snapshot_row(inv, device)
            row["oom"] = True
            row["stop_n"] = n
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["matches_expected"] = row["physical_state_bytes"] == row["expected_steady_bytes"]
            rows.append(row)
            stopped = "oom_or_budget"
            break
    return {"arm": name, "stopped": stopped, "rows": rows}


def capacity_sweep(*, program: str, device: torch.device, seed: int) -> dict[str, Any]:
    ns = CAPACITY_NS if program == "resnet18" else (1, 2, 4, 8, 16, 32, 64)
    arms: dict[str, Any] = {}

    runtime, sessions = make_runtime(device)
    try:
        module, inputs, target = build_program(program, device, seed)
        deployed = runtime.deploy_module(module, (inputs,), target)
        adopted_0: dict[str, Any] | None = None

        def adopt_djinn(index: int) -> None:
            nonlocal adopted_0
            result = djinn_adopt(
                runtime, sessions, session_id=f"cap-{index}", deployed=deployed,
            )
            if index == 0:
                adopted_0 = result

        def exec_djinn_n4() -> None:
            assert adopted_0 is not None
            djinn_execute(
                runtime, session_id="cap-0", deployed=deployed, adopted=adopted_0,
                versions=adopted_0["logical_data_versions"],
                request_id="cap-n4", inputs=(inputs,), target=target,
            )

        arms["djinn"] = _run_capacity_arm(
            name="djinn_shared",
            device=device,
            ns=ns,
            adopt_one=adopt_djinn,
            inventory=runtime.physical_inventory,
            execute_n4=exec_djinn_n4,
        )
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for share_text, key in ((True, "ei_shared"), (False, "ei_unshared")):
        module, inputs, target = build_program(program, device, seed)
        arm = ExplicitTensorProcessArm(device=device, share_text=share_text)
        arm.deploy_module(module, (inputs,), target)

        def adopt_ei(index: int, ei_arm: ExplicitTensorProcessArm = arm) -> None:
            ei_arm.adopt(f"cap-{index}")

        def exec_ei_n4(ei_arm: ExplicitTensorProcessArm = arm) -> None:
            ei_arm.execute("cap-0", (inputs,), target)

        try:
            arms[key] = _run_capacity_arm(
                name=("ei_shared" if share_text else "ei_unshared"),
                device=device,
                ns=ns,
                adopt_one=adopt_ei,
                inventory=arm.physical_inventory,
                execute_n4=exec_ei_n4,
            )
        finally:
            for session_id in list(arm._sessions):
                arm.close_session(session_id)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    djinn_rows = {row["N"]: row for row in arms["djinn"]["rows"] if not row.get("oom")}
    shared_rows = {row["N"]: row for row in arms["ei_shared"]["rows"] if not row.get("oom")}
    unshared = arms["ei_unshared"]
    token_grew = any(
        row["unique_text_tokens"] != arms["djinn"]["rows"][0]["unique_text_tokens"]
        for row in arms["djinn"]["rows"]
        if not row.get("oom") and row["N"] > 1
    )
    if token_grew:
        decision = "STOP_TEXT_NOT_PHYSICAL"
    elif unshared["stopped"] == "oom_or_budget" and arms["djinn"]["stopped"] == "completed":
        decision = "SHARED_FITS_UNSHARED_FAILS"
    else:
        slope_ok = all(row.get("matches_expected") for row in unshared["rows"])
        shared_ok = all(row.get("matches_expected") for row in arms["djinn"]["rows"])
        tokens_match = all(
            n in shared_rows and djinn_rows[n]["unique_text_tokens"] == shared_rows[n]["unique_text_tokens"]
            for n in djinn_rows
        )
        if slope_ok and shared_ok and tokens_match:
            decision = "SLOPE_HOLDS_UNSHARED_DID_NOT_BIND"
        else:
            decision = "INDETERMINATE_SLOPE"
    return {
        "schema": "djinn.tensor-process-capacity-crash/v1",
        "campaign": "capacity",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "unshared_is_strawman": True,
        "program": program,
        "seed": seed,
        "allocated_budget_bytes": ALLOCATED_BUDGET_BYTES,
        "arms": arms,
        "decision": decision,
    }


def _d_cpu(runtime: TensorProcessRuntime, session_id: str) -> dict[str, torch.Tensor]:
    binding = runtime._bindings[session_id]
    program = runtime._programs[binding.certificate_digest]
    graph = runtime.graph._graph(binding.graph_id, session_id)
    return {
        name: graph.live_tensors[name].detach().to("cpu").contiguous().clone()
        for name in program.capsule._d_names
        if name in graph.live_tensors
    }


def _ei_d_cpu(arm: ExplicitTensorProcessArm, session_id: str) -> dict[str, torch.Tensor]:
    session = arm._sessions[session_id]
    return {
        name: session.active_d[name].detach().to("cpu").contiguous().clone()
        for name in arm._d_names
    }


def _states_close(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
) -> bool:
    if set(actual) != set(expected):
        return False
    try:
        for name in actual:
            torch.testing.assert_close(
                actual[name], expected[name], rtol=1e-7, atol=1e-8,
            )
    except AssertionError:
        return False
    return True


def _native_k_state(
    module: torch.nn.Module,
    inputs: torch.Tensor,
    target: torch.Tensor,
    k: int,
    d_names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    native = copy.deepcopy(module)
    for _ in range(k):
        _native_step(native, inputs, target)
    state, _kinds = _state_items(native)
    return {
        name: state[name].detach().to("cpu").contiguous().clone()
        for name in d_names
        if name in state
    }


def crash_goodput(
    *,
    program: str,
    device: torch.device,
    seed: int,
    intended_steps: int,
    ack_loss_rate: float,
) -> dict[str, Any]:
    rng = random.Random(seed)
    retry_mask = [rng.random() < ack_loss_rate for _ in range(intended_steps)]
    retries = int(sum(retry_mask))

    runtime, sessions = make_runtime(device)
    try:
        module, inputs, target = build_program(program, device, seed)
        deployed = runtime.deploy_module(copy.deepcopy(module), (inputs,), target)
        adopted = djinn_adopt(
            runtime, sessions, session_id="ackloss", deployed=deployed,
        )
        versions = dict(adopted["logical_data_versions"])
        t0 = time.perf_counter()
        djinn_replays = 0
        for step, retry in enumerate(retry_mask):
            request_id = f"step-{step}"
            first = djinn_execute(
                runtime, session_id="ackloss", deployed=deployed, adopted=adopted,
                versions=versions, request_id=request_id, inputs=(inputs,), target=target,
            )
            assert first["replayed"] is False
            if retry:
                second = djinn_execute(
                    runtime, session_id="ackloss", deployed=deployed, adopted=adopted,
                    versions=versions, request_id=request_id, inputs=(inputs,),
                    target=target,
                )
                assert second["replayed"] is True
                djinn_replays += 1
            versions = dict(first["logical_data_versions"])
        djinn_wall = time.perf_counter() - t0
        program_obj = runtime._programs[deployed["certificate_identity_digest"]]
        d_names = tuple(program_obj.capsule._d_names)
        native_k = _native_k_state(module, inputs, target, intended_steps, d_names)
        djinn_d = _d_cpu(runtime, "ackloss")
        djinn_match = _states_close(djinn_d, native_k)
        version_sum = int(sum(versions.values()) / max(len(versions), 1))
        djinn_result = {
            "wall_s": djinn_wall,
            "replays": djinn_replays,
            "committed_version_per_name": version_sum,
            "matches_native_K": djinn_match,
            "extra_applies": version_sum - intended_steps,
            "correct_commits_per_s": (
                intended_steps / djinn_wall if djinn_match and djinn_wall > 0 else 0.0
            ),
        }
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ei_module, ei_inputs, ei_target = build_program(program, device, seed)
    ei = ExplicitTensorProcessArm(device=device, share_text=True)
    ei.deploy_module(copy.deepcopy(ei_module), (ei_inputs,), ei_target)
    ei.adopt("ackloss")
    t1 = time.perf_counter()
    for step, retry in enumerate(retry_mask):
        ei.execute("ackloss", (ei_inputs,), ei_target)
        if retry:
            ei.execute("ackloss", (ei_inputs,), ei_target)
    ei_wall = time.perf_counter() - t1
    ei_versions = ei._sessions["ackloss"].versions
    ei_version_sum = int(sum(ei_versions.values()) / max(len(ei_versions), 1))
    ei_native = _native_k_state(
        ei_module, ei_inputs, ei_target, intended_steps, tuple(ei._d_names),
    )
    ei_match = _states_close(_ei_d_cpu(ei, "ackloss"), ei_native)

    if not djinn_result["matches_native_K"]:
        decision = "STOP"
    elif djinn_result["extra_applies"] == 0 and not ei_match:
        decision = "DJINN_EXACTLY_ONCE_EI_DOUBLE_APPLIES"
    elif ei_match and djinn_result["matches_native_K"]:
        decision = "PRACTICALLY_INCONCLUSIVE"
    else:
        decision = "INDETERMINATE"
    return {
        "schema": "djinn.tensor-process-capacity-crash/v1",
        "campaign": "ack_loss",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": program,
        "seed": seed,
        "intended_steps": intended_steps,
        "ack_loss_rate": ack_loss_rate,
        "retries": retries,
        "retry_mask": retry_mask,
        "djinn": djinn_result,
        "ei_explicit": {
            "wall_s": ei_wall,
            "committed_version_per_name": ei_version_sum,
            "matches_native_K": ei_match,
            "extra_applies": ei_version_sum - intended_steps,
            "correct_commits_per_s": (
                intended_steps / ei_wall if ei_match and ei_wall > 0 else 0.0
            ),
        },
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", choices=("capacity", "ack-loss", "both"))
    parser.add_argument("--program", choices=("tiny", "resnet18"), default="resnet18")
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--intended-steps", type=int, default=0)
    parser.add_argument("--ack-loss-rate", type=float, default=0.5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device("cuda:0")
    artifact = args.artifact_dir
    artifact.mkdir(parents=True, exist_ok=True)
    intended = args.intended_steps or (32 if args.program == "tiny" else 8)
    payloads: list[dict[str, Any]] = []
    if args.campaign in ("capacity", "both"):
        payload = capacity_sweep(program=args.program, device=device, seed=args.seed)
        (artifact / "capacity.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"campaign": "capacity", "decision": payload["decision"]}, indent=2))
        payloads.append(payload)
    if args.campaign in ("ack-loss", "both"):
        payload = crash_goodput(
            program=args.program,
            device=device,
            seed=args.seed,
            intended_steps=intended,
            ack_loss_rate=args.ack_loss_rate,
        )
        (artifact / "ack_loss.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"campaign": "ack_loss", "decision": payload["decision"]}, indent=2))
        payloads.append(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
