"""Equal-information explicit Tensor Process substitute (LOCAL_LOOPBACK).

Independent of Djinn session/CAS. Receives the same program boundary and
writable-set information a competent explicit service can obtain from a
strict export / paired certificate. Uses one shared Text storage set and
alias-faithful unique-storage Data clones. Not a paper result.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
    _clone_unique_storages,
    _copy_storage_groups,
    _state_items,
    _storage_token,
)


def _unique_token_map(tensors: Mapping[str, torch.Tensor]) -> dict[tuple[str, int], int]:
    result: dict[tuple[str, int], int] = {}
    for tensor in tensors.values():
        key = (str(tensor.device), _storage_token(tensor))
        result[key] = int(tensor.untyped_storage().nbytes())
    return result


@dataclass
class _CapturedSlot:
    graph: Any
    inputs: tuple[torch.Tensor, ...]
    target: torch.Tensor
    loss: torch.Tensor
    module: torch.nn.Module


@dataclass
class _Session:
    session_id: str
    active_d: dict[str, torch.Tensor]
    inactive_d: dict[str, torch.Tensor]
    versions: dict[str, int]
    text: dict[str, torch.Tensor]
    text_tokens: dict[str, int]
    active: int = 0
    modules: dict[int, torch.nn.Module] = field(default_factory=dict)
    cuda_graphs: dict[int, _CapturedSlot | None] = field(default_factory=dict)
    receipts: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ExplicitTensorProcessArm:
    """GPU-owner substitute: shared Text, per-session 2D, native execute."""

    device: torch.device
    learning_rate: float = 0.01
    enable_cuda_graphs: bool = False
    share_text: bool = True
    enable_replay: bool = False
    writable_policy: str = "certificate"
    _text: dict[str, torch.Tensor] = field(default_factory=dict)
    _text_tokens: dict[str, int] = field(default_factory=dict)
    _r_names: tuple[str, ...] = ()
    _d_names: tuple[str, ...] = ()
    _d_groups: dict[str, int] = field(default_factory=dict)
    _d_group_set: set[int] = field(default_factory=set)
    _kinds: dict[str, str] = field(default_factory=dict)
    _module_template: torch.nn.Module | None = None
    _d_bytes: int = 0
    _r_bytes: int = 0
    _sessions: dict[str, _Session] = field(default_factory=dict)
    _certificate_digest: str = ""
    _text_digest: str = ""
    _d_seed: dict[str, torch.Tensor] = field(default_factory=dict)

    def deploy_module(
        self,
        module: torch.nn.Module,
        example_inputs: Sequence[torch.Tensor],
        example_target: torch.Tensor,
    ) -> dict[str, Any]:
        if self.writable_policy not in {"certificate", "trainable", "all_buffers"}:
            raise ValueError(
                "writable_policy must be certificate, trainable, or all_buffers"
            )
        owned = copy.deepcopy(module).to(self.device).train()
        if self.writable_policy == "certificate":
            capsule = CompilerSelectiveCapsule(
                module=owned,
                example_inputs=tuple(t.to(self.device) for t in example_inputs),
                example_target=example_target.to(self.device),
                loss_fn=FunctionalCrossEntropy(),
                optimizer=FunctionalSGD(self.learning_rate),
                certified_no_external_effects=True,
                certified_worker_owned_inputs=True,
            )
            r_state, d_state = capsule.detach_authoritative_images()
            self._kinds = dict(capsule._kinds)
            self._d_groups = {
                name: capsule._name_to_group[name] for name in d_state
            }
            self._d_group_set = set(capsule.certificate.d_groups)
            self._certificate_digest = capsule.certificate.identity_digest
        else:
            state, kinds = _state_items(owned)
            trainable = {
                name for name, tensor in owned.named_parameters()
                if tensor.requires_grad
            }
            if self.writable_policy == "all_buffers":
                writable = trainable | {name for name, _tensor in owned.named_buffers()}
                digest = "all-buffers-policy"
            else:
                writable = set(trainable)
                digest = "trainable-policy"
            d_state = {name: state[name] for name in sorted(writable)}
            r_state = {
                name: state[name] for name in sorted(state) if name not in writable
            }
            self._kinds = dict(kinds)
            token_to_group: dict[int, int] = {}
            self._d_groups = {}
            for name, tensor in d_state.items():
                token = _storage_token(tensor)
                self._d_groups[name] = token_to_group.setdefault(
                    token, len(token_to_group),
                )
            self._d_group_set = set(self._d_groups.values())
            self._certificate_digest = digest
        self._r_names = tuple(sorted(r_state))
        self._d_names = tuple(sorted(d_state))
        self._text = {name: r_state[name] for name in self._r_names}
        self._text_tokens = {
            name: _storage_token(tensor) for name, tensor in self._text.items()
        }
        self._module_template = copy.deepcopy(module).to(self.device).train()
        self._install_state(self._module_template, {**self._text, **d_state})
        self._r_bytes = sum(_unique_token_map(self._text).values())
        self._d_bytes = sum(_unique_token_map(d_state).values())
        self._text_digest = self._certificate_digest + ":text"
        self._d_seed = _clone_unique_storages(d_state)
        return {
            "certificate_identity_digest": self._certificate_digest,
            "text_artifact_digest": self._text_digest,
            "R_bytes": self._r_bytes,
            "D_bytes": self._d_bytes,
            "writable_policy": self.writable_policy,
            "d_names": list(self._d_names),
            "r_names": list(self._r_names),
        }

    def adopt(self, session_id: str) -> dict[str, Any]:
        if session_id in self._sessions:
            raise RuntimeError(f"session already adopted: {session_id}")
        active_d = _clone_unique_storages(self._d_seed)
        inactive_d = _clone_unique_storages(self._d_seed)
        if self.share_text:
            text = self._text
            text_tokens = dict(self._text_tokens)
        else:
            text = _clone_unique_storages(self._text)
            text_tokens = {
                name: _storage_token(tensor) for name, tensor in text.items()
            }
        session = _Session(
            session_id=session_id,
            active_d=active_d,
            inactive_d=inactive_d,
            versions={name: 0 for name in self._d_names},
            text=text,
            text_tokens=text_tokens,
        )
        if self.enable_cuda_graphs and self.device.type == "cuda":
            session.modules[0] = self._bind_module(session, active_d)
            session.modules[1] = self._bind_module(session, inactive_d)
        self._sessions[session_id] = session
        return {
            "status": "success",
            "text_storage_tokens": dict(session.text_tokens),
            "logical_data_versions": dict(session.versions),
            "accounting": self.physical_inventory(),
        }

    def execute(
        self,
        session_id: str,
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        *,
        inject_crash: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        session = self._sessions[session_id]
        if (
            self.enable_replay
            and request_id is not None
            and request_id in session.receipts
        ):
            replayed = dict(session.receipts[request_id])
            replayed["replayed"] = True
            return replayed
        host_inputs = tuple(t.detach() for t in inputs)
        host_target = target.detach()
        device_inputs = tuple(t.to(self.device) for t in host_inputs)
        device_target = host_target.to(self.device)

        _copy_storage_groups(
            session.active_d, session.inactive_d,
            self._d_groups, self._d_group_set,
        )
        if inject_crash == "before_publication":
            raise RuntimeError("injected crash cut before publication")

        slot = session.active
        inactive_slot = 1 - slot
        if self.enable_cuda_graphs and session.modules:
            module = session.modules[inactive_slot]
        else:
            module = self._module_template
            assert module is not None
            staged = {**session.text, **session.inactive_d}
            self._install_state(module, staged)

        t0 = time.perf_counter()
        loss, executor = self._compute(
            session, module, inactive_slot, device_inputs, device_target,
        )
        elapsed_s = time.perf_counter() - t0

        published = loss.detach().to("cpu").contiguous()
        session.active_d, session.inactive_d = session.inactive_d, session.active_d
        session.active = inactive_slot
        for name in self._d_names:
            session.versions[name] += 1
        result = {
            "status": "success",
            "replayed": False,
            "loss": published,
            "logical_data_versions": dict(session.versions),
            "text_storage_tokens": dict(session.text_tokens),
            "elapsed_s": elapsed_s,
            "executor": executor,
        }
        if self.enable_replay and request_id is not None:
            session.receipts[request_id] = {
                key: value for key, value in result.items() if key != "loss"
            } | {"loss": published}
        return result

    def live_state(self, session_id: str) -> dict[str, torch.Tensor]:
        session = self._sessions[session_id]
        return {**session.text, **session.active_d}

    def _trainable(self, module: torch.nn.Module) -> list[torch.nn.Parameter]:
        params = dict(module.named_parameters())
        return [
            params[name]
            for name in self._d_names
            if name in params and params[name].requires_grad
        ]

    def _eager_step(
        self,
        module: torch.nn.Module,
        device_inputs: Sequence[torch.Tensor],
        device_target: torch.Tensor,
        *,
        static_loss: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = module(*device_inputs)
        loss = F.cross_entropy(output, device_target)
        trainable = self._trainable(module)
        gradients = torch.autograd.grad(loss, trainable)
        with torch.no_grad():
            for parameter, gradient in zip(trainable, gradients):
                parameter.add_(gradient, alpha=-float(self.learning_rate))
            if static_loss is not None:
                static_loss.copy_(loss.detach())
        return loss

    def _compute(
        self,
        session: _Session,
        module: torch.nn.Module,
        inactive_slot: int,
        device_inputs: Sequence[torch.Tensor],
        device_target: torch.Tensor,
    ) -> tuple[torch.Tensor, str]:
        use_graphs = (
            self.enable_cuda_graphs
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and session.modules
        )
        if not use_graphs:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            loss = self._eager_step(module, device_inputs, device_target)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return loss, "explicit_native"

        captured = session.cuda_graphs.get(inactive_slot, "missing")
        if captured is None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            loss = self._eager_step(module, device_inputs, device_target)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return loss, "explicit_native"
        if captured != "missing":
            for static, incoming in zip(captured.inputs, device_inputs):
                static.copy_(incoming, non_blocking=True)
            captured.target.copy_(device_target, non_blocking=True)
            captured.graph.replay()
            torch.cuda.current_stream(self.device).synchronize()
            return captured.loss, "cuda_graph_replay"

        static_inputs = tuple(tensor.clone() for tensor in device_inputs)
        static_target = device_target.clone()
        static_loss = torch.empty((), device=self.device, dtype=torch.float32)
        for static, incoming in zip(static_inputs, device_inputs):
            static.copy_(incoming)
        static_target.copy_(device_target)

        def restore() -> None:
            _copy_storage_groups(
                session.active_d, session.inactive_d,
                self._d_groups, self._d_group_set,
            )

        try:
            torch.cuda.synchronize(self.device)
            self._eager_step(
                module, static_inputs, static_target, static_loss=static_loss,
            )
            torch.cuda.synchronize(self.device)
            loss_eager = static_loss.detach().to("cpu").clone()
            restore()
            for static, incoming in zip(static_inputs, device_inputs):
                static.copy_(incoming)
            static_target.copy_(device_target)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._eager_step(
                    module, static_inputs, static_target, static_loss=static_loss,
                )
            torch.cuda.synchronize(self.device)
            restore()
            for static, incoming in zip(static_inputs, device_inputs):
                static.copy_(incoming)
            static_target.copy_(device_target)
            graph.replay()
            torch.cuda.synchronize(self.device)
            torch.testing.assert_close(
                static_loss.detach().to("cpu"), loss_eager, rtol=1e-7, atol=1e-8,
            )
        except (RuntimeError, AssertionError):
            restore()
            session.cuda_graphs[inactive_slot] = None
            loss = self._eager_step(module, device_inputs, device_target)
            torch.cuda.synchronize(self.device)
            return loss, "explicit_native"

        session.cuda_graphs[inactive_slot] = _CapturedSlot(
            graph=graph,
            inputs=static_inputs,
            target=static_target,
            loss=static_loss,
            module=module,
        )
        return static_loss, "cuda_graph_capture"

    def _bind_module(
        self, session: _Session, d_state: Mapping[str, torch.Tensor],
    ) -> torch.nn.Module:
        assert self._module_template is not None
        module = copy.deepcopy(self._module_template).to(self.device).train()
        self._install_state(module, {**session.text, **d_state})
        return module

    def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def physical_inventory(self) -> dict[str, Any]:
        text_tokens: dict[tuple[str, int], int] = {}
        if self.share_text:
            text_tokens.update(_unique_token_map(self._text))
        else:
            for session in self._sessions.values():
                text_tokens.update(_unique_token_map(session.text))
        data_tokens: dict[tuple[str, int], int] = {}
        for session in self._sessions.values():
            data_tokens.update(_unique_token_map(session.active_d))
            data_tokens.update(_unique_token_map(session.inactive_d))
        n = len(self._sessions)
        expected_shared = int(self._r_bytes + 2 * n * self._d_bytes)
        expected_unshared = int(n * self._r_bytes + 2 * n * self._d_bytes)
        expected = expected_shared if self.share_text else expected_unshared
        return {
            "R_bytes": int(self._r_bytes),
            "D_bytes": int(self._d_bytes),
            "N_sessions": n,
            "share_text": self.share_text,
            "unique_text_tokens": len(text_tokens),
            "unique_data_tokens": len(data_tokens),
            "physical_state_bytes": sum(text_tokens.values()) + sum(data_tokens.values()),
            "expected_steady_bytes": expected,
            "expected_shared_bytes": expected_shared,
            "expected_unshared_bytes": expected_unshared,
            "text_cdata": sorted(token for _device, token in text_tokens),
        }

    def _install_state(self, module: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
        for name, tensor in state.items():
            path, leaf = name.rsplit(".", 1) if "." in name else ("", name)
            parent: Any = module
            for component in path.split(".") if path else ():
                parent = getattr(parent, component)
            value: torch.Tensor = tensor
            if self._kinds.get(name) == "parameter":
                value = torch.nn.Parameter(tensor, requires_grad=tensor.requires_grad)
            setattr(parent, leaf, value)
