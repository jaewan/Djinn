"""Gate 4 plants: ResNet-18 execute oracle and N-session Text sharing.

Component correctness on production TensorProcessRuntime. Not a paper result.
"""

from __future__ import annotations

import copy
import sys
import types

import pytest
import torch

from djinn.core.tensor_process_wire import (
    TENSOR_PROCESS_PROTOCOL_VERSION,
    tensor_process_request_digest,
)
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.session_manager import SessionManager
from djinn.server.tensor_process_runtime import TensorProcessRuntime
from tests.test_compiler_selective_capsule import TinyFrozenBackbone, _native_step


def _stub_lzma_if_needed() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


def _loss_fn(output, target):
    return torch.nn.functional.cross_entropy(output, target)


def _native_resnet_step(module, inputs, target):
    output = module(inputs)
    loss = _loss_fn(output, target)
    params = [module.fc.bias, module.fc.weight]
    gradients = torch.autograd.grad(loss, params)
    with torch.no_grad():
        for parameter, gradient in zip(params, gradients):
            parameter.copy_(parameter - 0.01 * gradient)
    return loss.detach()


def _runtime(device: torch.device):
    sessions = SessionManager(
        vmu=None, heartbeat_timeout_secs=30, monitor_interval_secs=60,
    )
    store = PersistentStateStore(device=device, session_manager=sessions)
    runtime = TensorProcessRuntime(
        device=device, sessions=sessions, store=store,
        worker_generation=1, worker_process_epoch="gate4-epoch", worker_id="tp-gate4",
    )
    return runtime, sessions


def _adopt(runtime, sessions, *, session_id, deployed):
    sessions.create_session(session_id=session_id)
    sessions.accept_epoch(session_id, 1)
    request = {
        "protocol_version": TENSOR_PROCESS_PROTOCOL_VERSION,
        "worker_id": "tp-gate4",
        "worker_generation": 1,
        "worker_process_epoch": "gate4-epoch",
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
        worker_id="tp-gate4",
        worker_generation=1,
        worker_process_epoch="gate4-epoch",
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


def _execute(runtime, *, session_id, deployed, adopted, versions, request_id, inputs, target):
    host_inputs = tuple(tensor.detach().cpu() for tensor in inputs)
    host_target = target.detach().cpu()
    request = {
        "protocol_version": TENSOR_PROCESS_PROTOCOL_VERSION,
        "worker_id": "tp-gate4",
        "worker_generation": 1,
        "worker_process_epoch": "gate4-epoch",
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
        worker_id="tp-gate4",
        worker_generation=1,
        worker_process_epoch="gate4-epoch",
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


@pytest.mark.gpu
def test_tiny_cuda_production_execute_matches_native_four_steps():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda:0")
    runtime, sessions = _runtime(device)
    try:
        torch.manual_seed(7)
        torch.cuda.manual_seed_all(7)
        module = TinyFrozenBackbone().to(device).train()
        native = copy.deepcopy(module)
        inputs = torch.randn(8, 4, device=device)
        target = torch.randint(0, 2, (8,), device=device)
        deployed = runtime.deploy_module(module, (inputs,), target)
        adopted = _adopt(runtime, sessions, session_id="tiny-s", deployed=deployed)
        versions = adopted["logical_data_versions"]
        binding = runtime._bindings["tiny-s"]
        executors = []
        for step in range(4):
            expected = _native_step(native, inputs, target)
            result = _execute(
                runtime, session_id="tiny-s", deployed=deployed, adopted=adopted,
                versions=versions, request_id=f"tiny-step-{step}",
                inputs=(inputs,), target=target,
            )
            torch.testing.assert_close(
                result["loss"], expected.cpu(), rtol=1e-7, atol=1e-8,
            )
            executors.append(result["executor"])
            versions = result["logical_data_versions"]
        assert len(binding.cuda_graphs) == 2
        assert all(
            executor in {"cuda_graph_capture", "cuda_graph_replay", "eager"}
            for executor in executors
        )
        if all(value is not None for value in binding.cuda_graphs.values()):
            assert executors[0] == "cuda_graph_capture"
            assert executors[1] == "cuda_graph_capture"
            assert executors[2] == "cuda_graph_replay"
            assert executors[3] == "cuda_graph_replay"
        else:
            # Fail-closed slots stay eager forever; accepted slots may still replay.
            for executor in executors:
                if executor == "cuda_graph_replay":
                    continue
                assert executor in {"cuda_graph_capture", "eager"}
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()


@pytest.mark.gpu
def test_gate4_resnet18_two_step_execute_oracle():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _stub_lzma_if_needed()
    torchvision = pytest.importorskip("torchvision")
    device = torch.device("cuda:0")
    runtime, sessions = _runtime(device)
    try:
        torch.manual_seed(20260821)
        torch.cuda.manual_seed_all(20260821)
        module = torchvision.models.resnet18(weights=None).to(device).train()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
        native = copy.deepcopy(module)
        inputs = torch.randn(2, 3, 64, 64, device=device)
        target = torch.tensor([2, 7], device=device)
        deployed = runtime.deploy_module(module, (inputs,), target)
        adopted = _adopt(runtime, sessions, session_id="gate4-exec", deployed=deployed)
        versions = adopted["logical_data_versions"]
        binding = runtime._bindings["gate4-exec"]
        executors = []
        for step in range(2):
            expected = _native_resnet_step(native, inputs, target)
            result = _execute(
                runtime, session_id="gate4-exec", deployed=deployed, adopted=adopted,
                versions=versions, request_id=f"gate4-step-{step}",
                inputs=(inputs,), target=target,
            )
            torch.testing.assert_close(
                result["loss"], expected.cpu(), rtol=1e-7, atol=1e-8,
            )
            executors.append(result["executor"])
            versions = result["logical_data_versions"]
            assert isinstance(result["W_bytes"], int)
            assert result["W_bytes"] >= 0
        # Ping-pong: the two required steps are first visits to each D slot
        # (capture or fail-closed eager), not yet same-slot replays.
        assert executors[0] in {"cuda_graph_capture", "eager"}
        assert executors[1] in {"cuda_graph_capture", "eager"}
        assert len(binding.cuda_graphs) == 2
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()


@pytest.mark.gpu
@pytest.mark.parametrize("n_sessions", [1, 2, 4])
def test_gate4_resnet18_n_session_unique_text_inventory(n_sessions):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _stub_lzma_if_needed()
    torchvision = pytest.importorskip("torchvision")
    device = torch.device("cuda:0")
    runtime, sessions = _runtime(device)
    try:
        torch.manual_seed(20260821)
        torch.cuda.manual_seed_all(20260821)
        module = torchvision.models.resnet18(weights=None).to(device).train()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
        inputs = torch.randn(2, 3, 64, 64, device=device)
        target = torch.tensor([2, 7], device=device)
        deployed = runtime.deploy_module(module, (inputs,), target)
        adopted_by_session = {}
        versions_by_session = {}
        for index in range(n_sessions):
            session_id = f"gate4-share-{index}"
            adopted = _adopt(
                runtime, sessions, session_id=session_id, deployed=deployed,
            )
            adopted_by_session[session_id] = adopted
            versions_by_session[session_id] = adopted["logical_data_versions"]
        inventory = runtime.physical_inventory()
        text_token_count = len(set(adopted_by_session["gate4-share-0"]["text_storage_tokens"].values()))
        assert inventory["unique_text_tokens"] == text_token_count
        assert inventory["N_sessions"] == n_sessions
        assert inventory["physical_state_bytes"] == (
            inventory["R_bytes"] + 2 * n_sessions * inventory["D_bytes"]
        )
        assert inventory["physical_state_bytes"] == inventory["expected_steady_bytes"]
        # One execute to surface W_bytes separately from steady Text/Data.
        session_id = "gate4-share-0"
        result = _execute(
            runtime, session_id=session_id, deployed=deployed,
            adopted=adopted_by_session[session_id],
            versions=versions_by_session[session_id],
            request_id="gate4-share-step",
            inputs=(inputs,), target=target,
        )
        assert isinstance(result["W_bytes"], int)
        assert result["W_bytes"] >= 0
        after = runtime.physical_inventory()
        assert after["unique_text_tokens"] == text_token_count
        assert after["N_sessions"] == n_sessions
        assert after["physical_state_bytes"] == (
            after["R_bytes"] + 2 * n_sessions * after["D_bytes"]
        )
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
