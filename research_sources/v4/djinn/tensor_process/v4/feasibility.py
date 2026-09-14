"""Executable feasibility gates for the final V4 AOTI ABI.

These are mechanism experiments, not performance measurements.  Every probe
materializes and loads a PT2 package; none silently substitutes eager execution.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Callable

import torch

from .topology import describe_tensor_topology


@dataclass(frozen=True)
class FeasibilityResult:
    name: str
    supported: bool
    detail: str


def _probe(name: str, fn: Callable[[], str]) -> FeasibilityResult:
    try:
        return FeasibilityResult(name, True, fn())
    except Exception as exc:
        return FeasibilityResult(name, False, f"{type(exc).__name__}: {exc}")


def _clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone(member) for member in value)
    if isinstance(value, list):
        return [_clone(member) for member in value]
    return value


def _assert_close(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
        return
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_close(first, second)
        return
    assert left == right


def _aoti_package(
    module: torch.nn.Module, args: tuple[Any, ...], directory: Path,
    name: str,
) -> tuple[Any, Any, str, str]:
    exported = torch.export.export(module, args, strict=True)
    assert not exported.state_dict
    assert all(
        getattr(spec.kind, "name", "") == "USER_INPUT"
        for spec in exported.graph_signature.input_specs
    )
    path = directory / f"{name}.pt2"
    generated = torch._inductor.aoti_compile_and_package(
        exported, package_path=str(path),
    )
    package_bytes = Path(generated).read_bytes()
    digest = hashlib.sha256(package_bytes).hexdigest()
    device = next(
        (value.device for value in args if isinstance(value, torch.Tensor)),
        torch.device("cpu"),
    )
    index = device.index if device.type == "cuda" and device.index is not None else -1
    runner = torch._inductor.aoti_load_package(generated, device_index=index)
    return exported, runner, str(generated), digest


def run_feasibility_spikes(*, device: str | torch.device = "cpu") -> tuple[FeasibilityResult, ...]:
    """Run the six mandatory state-free AOTI/paged-state mechanism gates."""
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        return tuple(
            FeasibilityResult(name, False, "CUDA target is unavailable")
            for name in (
                "aoti_explicit_state", "aoti_mutation_batchnorm",
                "aoti_alias_topology", "aoti_multilane_output_lifetime",
                "aoti_joint_sae_training", "paged_kv_aoti_differential",
            )
        )

    with tempfile.TemporaryDirectory(prefix="djinn-v4-spikes-") as temporary:
        directory = Path(temporary)

        def explicit_state() -> str:
            class Region(torch.nn.Module):
                def forward(self, x, state):
                    return x.sin() + state

            args = (torch.randn(8, device=target), torch.randn(8, device=target))
            native = Region()(*_clone(args))
            exported, runner, _, digest = _aoti_package(
                Region(), args, directory, "explicit-state",
            )
            packaged = runner(*_clone(args))
            _assert_close(native, packaged)
            assert not exported.state_dict
            return f"state-free PT2 {digest[:16]} native/export/AOTI parity"

        def mutation_batchnorm() -> str:
            class Mutation(torch.nn.Module):
                def forward(self, x, mean, variance, candidate):
                    candidate.add_(x.mean())
                    result = torch.ops.aten._native_batch_norm_legit_functional.default(
                        x, None, None, mean, variance, True, 0.1, 1e-5,
                    )
                    return result[0], result[1], result[2], candidate

            args = (
                torch.randn(8, 4, device=target),
                torch.zeros(4, device=target), torch.ones(4, device=target),
                torch.zeros(1, device=target),
            )
            native_args = _clone(args); native = Mutation()(*native_args)
            exported, runner, _, digest = _aoti_package(
                Mutation(), args, directory, "mutation-batchnorm",
            )
            packaged_args = _clone(args); packaged = runner(*packaged_args)
            _assert_close(native, packaged)
            schemas = tuple(
                str(node.target._schema) for node in exported.graph.nodes
                if isinstance(getattr(node, "target", None), torch._ops.OpOverload)
            )
            assert any("batch_norm" in schema for schema in schemas)
            assert any("add_" in schema for schema in schemas)
            return f"BatchNorm plus inactive-candidate mutation PT2 {digest[:16]}"

        def alias_topology() -> str:
            class AliasRead(torch.nn.Module):
                def forward(self, left, right):
                    return left + right

            class AliasMutation(torch.nn.Module):
                def forward(self, left, right):
                    left.add_(2)
                    return left, right

            backing = torch.arange(12.0, device=target)
            args = (backing[1:7], backing[4:10])
            topology = describe_tensor_topology({"left": args[0], "right": args[1]})
            assert topology.aliases("left", "right")
            exported, runner, _, digest = _aoti_package(
                AliasRead(), args, directory, "alias-topology-read",
            )
            native = AliasRead()(*_clone(args)); packaged = runner(*_clone(args))
            _assert_close(native, packaged)
            assert not exported.state_dict
            try:
                _aoti_package(
                    AliasMutation(), args, directory, "alias-topology-write",
                )
            except RuntimeError as exc:
                assert "aliased inputs" in str(exc)
            else:
                raise AssertionError(
                    "writable-alias boundary changed; recertification is required"
                )
            return (
                f"read-only overlapping views PT2 {digest[:16]}; "
                "writable aliases fail closed"
            )

        def output_lifetime() -> str:
            class Region(torch.nn.Module):
                def forward(self, x):
                    return x.sin() * 3

            args = (torch.randn(64, device=target),)
            _, first, package, digest = _aoti_package(
                Region(), args, directory, "multilane-output",
            )
            index = target.index if target.type == "cuda" and target.index is not None else -1
            second = torch._inductor.aoti_load_package(package, device_index=index)
            held = first(*_clone(args)); held_copy = _clone(held)
            first(torch.randn_like(args[0])); _assert_close(held, held_copy)

            def invoke(ordinal: int):
                value = torch.full_like(args[0], float(ordinal))
                runner = first if ordinal % 2 == 0 else second
                return runner(value)

            with ThreadPoolExecutor(max_workers=2) as executor:
                outputs = tuple(executor.map(invoke, range(8)))
            for ordinal, output in enumerate(outputs):
                _assert_close(output, Region()(torch.full_like(args[0], float(ordinal))))
            return f"two runner contexts and stable retained output PT2 {digest[:16]}"

        def joint_training() -> str:
            class JointSAEStep(torch.nn.Module):
                def forward(self, encoder, decoder, enc_momentum, dec_momentum, x):
                    hidden_pre = x @ encoder
                    hidden = torch.relu(hidden_pre)
                    reconstructed = hidden @ decoder
                    error = reconstructed - x
                    loss = (error * error).mean()
                    grad_reconstructed = (2.0 / error.numel()) * error
                    grad_decoder = hidden.transpose(0, 1) @ grad_reconstructed
                    grad_hidden = grad_reconstructed @ decoder.transpose(0, 1)
                    grad_hidden_pre = grad_hidden * (hidden_pre > 0)
                    grad_encoder = x.transpose(0, 1) @ grad_hidden_pre
                    next_enc_momentum = 0.9 * enc_momentum + grad_encoder
                    next_dec_momentum = 0.9 * dec_momentum + grad_decoder
                    next_encoder = encoder - 0.01 * next_enc_momentum
                    next_decoder = decoder - 0.01 * next_dec_momentum
                    return (
                        loss, next_encoder, next_decoder,
                        next_enc_momentum, next_dec_momentum,
                    )

            args = (
                torch.randn(6, 3, device=target), torch.randn(3, 6, device=target),
                torch.zeros(6, 3, device=target), torch.zeros(3, 6, device=target),
                torch.randn(5, 6, device=target),
            )
            native = JointSAEStep()(*_clone(args))
            _, runner, _, digest = _aoti_package(
                JointSAEStep(), args, directory, "joint-sae-step",
            )
            packaged = runner(*_clone(args)); _assert_close(native, packaged)
            return f"joint forward/loss/backward/SGD-momentum PT2 {digest[:16]}"

        def paged_kv() -> str:
            class PagedKV(torch.nn.Module):
                def forward(self, pages, block_table, positions, tokens):
                    candidate = pages.clone()
                    batch = torch.arange(positions.shape[0], device=positions.device)
                    logical_block = torch.div(positions, pages.shape[1], rounding_mode="floor")
                    offsets = torch.remainder(positions, pages.shape[1])
                    physical = block_table[batch, logical_block]
                    candidate[physical, offsets] = tokens
                    return candidate

            pages = torch.zeros(6, 4, 2, 3, device=target)
            table = torch.tensor([[0, 2, 4], [1, 3, 5]], device=target)
            positions = torch.tensor([5, 10], device=target)
            tokens = torch.randn(2, 2, 3, device=target)
            args = (pages, table, positions, tokens)
            native = PagedKV()(*_clone(args))
            exported, runner, _, digest = _aoti_package(
                PagedKV(), args, directory, "paged-kv",
            )
            exported_value = exported.module()(*_clone(args))
            packaged = runner(*_clone(args))
            _assert_close(native, exported_value); _assert_close(native, packaged)
            assert torch.count_nonzero(packaged).item() == torch.count_nonzero(tokens).item()
            return f"block-table batch ABI native/export/AOTI parity PT2 {digest[:16]}"

        return tuple(_probe(name, fn) for name, fn in (
            ("aoti_explicit_state", explicit_state),
            ("aoti_mutation_batchnorm", mutation_batchnorm),
            ("aoti_alias_topology", alias_topology),
            ("aoti_multilane_output_lifetime", output_lifetime),
            ("aoti_joint_sae_training", joint_training),
            ("paged_kv_aoti_differential", paged_kv),
        ))
