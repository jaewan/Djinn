"""Validate and execute declarative state programs on worker-resident tensors."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, ContextManager, Mapping

import torch

from djinn.core.state_program import (
    MAX_STATE_PROGRAM_BATCH_STEPS,
    MAX_STATE_PROGRAM_INPUTS,
    MAX_STATE_PROGRAM_OPERATIONS,
    STATE_PROGRAM_SCHEMA_VERSION,
    state_program_batch_digest,
    state_program_batch_step_digest,
    state_program_digest,
)
from djinn.core.state_transition import state_transition_digest
from .persistent_state_store import PersistentStateStore
from .state_program_effects import UnsafeStateProgramEffect, resolve_effect_operation


_ATEN_OPERATION = re.compile(r"^aten::[A-Za-z0-9_.]+$")
_LITERAL_TYPES = {"scalar", "tuple", "list", "none", "dtype", "slice", "device"}


class InvalidStateProgram(ValueError):
    """A declarative program failed schema or safety validation."""


def _normalize_tensor_id(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise InvalidStateProgram(f"{field} tensor IDs must be integers")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidStateProgram(f"{field} tensor IDs must be integers") from exc
    if normalized < 0:
        raise InvalidStateProgram(f"{field} tensor IDs must be non-negative")
    return normalized


def _validate_literal(value: Mapping[str, Any]) -> None:
    literal_type = value.get("type")
    if literal_type not in _LITERAL_TYPES:
        raise InvalidStateProgram(f"unsupported literal type: {literal_type!r}")
    if literal_type in {"tuple", "list"}:
        items = value.get("value")
        if not isinstance(items, list):
            raise InvalidStateProgram(f"{literal_type} literal value must be a list")
        for item in items:
            if isinstance(item, dict):
                _validate_literal(item)
    if literal_type == "device" and value.get("value") not in {"cpu", "cuda", "cuda:0"}:
        raise InvalidStateProgram("state-program device literal is not allowed")


def validate_state_program(request: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a bounded ATen DAG and reject executable/dynamic content."""
    if request.get("schema_version") != STATE_PROGRAM_SCHEMA_VERSION:
        raise InvalidStateProgram("unsupported state-program schema version")
    operations = request.get("operations")
    if not isinstance(operations, list) or not operations:
        raise InvalidStateProgram("operations must be a non-empty list")
    if len(operations) > MAX_STATE_PROGRAM_OPERATIONS:
        raise InvalidStateProgram("state program exceeds operation limit")
    raw_state_inputs = request.get("state_inputs")
    raw_inputs = request.get("input_tensors", {})
    if not isinstance(raw_state_inputs, dict) or not raw_state_inputs:
        raise InvalidStateProgram("state_inputs must be a non-empty dictionary")
    if not isinstance(raw_inputs, dict):
        raise InvalidStateProgram("input_tensors must be a dictionary")
    if len(raw_state_inputs) + len(raw_inputs) > MAX_STATE_PROGRAM_INPUTS:
        raise InvalidStateProgram("state program exceeds input limit")
    state_inputs = {
        _normalize_tensor_id(key, field="state input"): str(state_id)
        for key, state_id in raw_state_inputs.items()
    }
    input_tensors = {
        _normalize_tensor_id(key, field="ordinary input"): tensor
        for key, tensor in raw_inputs.items()
    }
    if set(state_inputs) & set(input_tensors):
        raise InvalidStateProgram("state and ordinary input tensor IDs overlap")
    if any(not state_id for state_id in state_inputs.values()):
        raise InvalidStateProgram("state input IDs cannot be empty")
    if any(not torch.is_tensor(tensor) for tensor in input_tensors.values()):
        raise InvalidStateProgram("every ordinary input must be a tensor")

    available = set(state_inputs) | set(input_tensors)
    normalized_operations = []
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            raise InvalidStateProgram(f"operation {index} must be a dictionary")
        op_id = _normalize_tensor_id(operation.get("op_id"), field="operation")
        op_name = operation.get("operation")
        if not isinstance(op_name, str) or _ATEN_OPERATION.fullmatch(op_name) is None:
            raise InvalidStateProgram(
                f"operation {index} must name a bounded aten:: operation"
            )
        if op_id in available:
            raise InvalidStateProgram(f"duplicate or shadowing tensor ID: {op_id}")
        inputs = operation.get("inputs", [])
        kwargs = operation.get("kwargs", {})
        if not isinstance(inputs, list) or not isinstance(kwargs, dict):
            raise InvalidStateProgram("operation inputs/kwargs have invalid types")
        normalized_inputs = []
        for value in inputs:
            if isinstance(value, dict):
                _validate_literal(value)
                normalized_inputs.append(value)
            else:
                tensor_id = _normalize_tensor_id(value, field="operation input")
                if tensor_id not in available:
                    raise InvalidStateProgram(
                        f"operation {index} references unavailable tensor {tensor_id}"
                    )
                normalized_inputs.append(tensor_id)
        normalized_operations.append(
            {
                "op_id": op_id,
                "operation": op_name,
                "inputs": normalized_inputs,
                "kwargs": kwargs,
                **(
                    {"result_index": operation["result_index"]}
                    if "result_index" in operation
                    else {}
                ),
            }
        )
        # Check the complete DAG before borrowing authoritative inputs. Leave
        # operation spellings unchanged: the original wire digest binds them.
        try:
            resolve_effect_operation(normalized_operations[-1])
        except UnsafeStateProgramEffect as exc:
            raise InvalidStateProgram(str(exc)) from exc
        available.add(op_id)

    raw_state_outputs = request.get("state_outputs")
    raw_result_outputs = request.get("result_outputs", {})
    if not isinstance(raw_state_outputs, dict) or not raw_state_outputs:
        raise InvalidStateProgram("state_outputs must be a non-empty dictionary")
    if not isinstance(raw_result_outputs, dict):
        raise InvalidStateProgram("result_outputs must be a dictionary")
    state_outputs = {
        str(state_id): _normalize_tensor_id(tensor_id, field="state output")
        for state_id, tensor_id in raw_state_outputs.items()
    }
    result_outputs = {
        str(name): _normalize_tensor_id(tensor_id, field="result output")
        for name, tensor_id in raw_result_outputs.items()
    }
    for tensor_id in (*state_outputs.values(), *result_outputs.values()):
        if tensor_id not in available:
            raise InvalidStateProgram(f"output references unavailable tensor {tensor_id}")
    expected_versions = request.get("expected_versions")
    if not isinstance(expected_versions, dict):
        raise InvalidStateProgram("expected_versions must be a dictionary")
    expected_versions = {
        str(state_id): version for state_id, version in expected_versions.items()
    }
    if set(expected_versions) != set(state_inputs.values()):
        raise InvalidStateProgram(
            "state inputs and expected-version state sets must match"
        )
    if not set(state_outputs).issubset(expected_versions):
        raise InvalidStateProgram("state outputs must be a subset of state inputs")
    chain_step = request.get("chain_step")
    prior_chain_digest = request.get("prior_chain_digest")
    raw_chain_names = request.get("chain_input_names")
    raw_chain_state_names = request.get("chain_state_names")
    chain_fields_absent = (
        chain_step is None
        and prior_chain_digest is None
        and raw_chain_names is None
        and raw_chain_state_names is None
    )
    if chain_fields_absent:
        chain_input_names = {}
        chain_state_names = {}
    else:
        if isinstance(chain_step, bool) or not isinstance(chain_step, int) or chain_step < 0:
            raise InvalidStateProgram("chain_step must be a non-negative integer")
        if not isinstance(prior_chain_digest, str) or len(prior_chain_digest) != 64:
            raise InvalidStateProgram("prior_chain_digest must be a SHA-256 digest")
        try:
            if len(bytes.fromhex(prior_chain_digest)) != 32:
                raise ValueError
        except ValueError as exc:
            raise InvalidStateProgram(
                "prior_chain_digest must be a SHA-256 digest"
            ) from exc
        if not isinstance(raw_chain_names, dict):
            raise InvalidStateProgram("chain_input_names must be a dictionary")
        chain_input_names = {
            _normalize_tensor_id(key, field="chain input"): str(name)
            for key, name in raw_chain_names.items()
        }
        if set(chain_input_names) != set(input_tensors):
            raise InvalidStateProgram(
                "chain_input_names must name every ordinary input tensor"
            )
        if any(not name for name in chain_input_names.values()) or len(
            set(chain_input_names.values())
        ) != len(chain_input_names):
            raise InvalidStateProgram("chain input names must be unique and non-empty")
        if not isinstance(raw_chain_state_names, dict):
            raise InvalidStateProgram("chain_state_names must be a dictionary")
        chain_state_names = {
            str(state_id): str(name)
            for state_id, name in raw_chain_state_names.items()
        }
        if set(chain_state_names) != set(state_outputs):
            raise InvalidStateProgram(
                "chain_state_names must name every state output"
            )
        if any(not name for name in chain_state_names.values()) or len(
            set(chain_state_names.values())
        ) != len(chain_state_names):
            raise InvalidStateProgram("chain state names must be unique and non-empty")
    return {
        "operations": normalized_operations,
        "state_inputs": state_inputs,
        "input_tensors": input_tensors,
        "state_outputs": state_outputs,
        "result_outputs": result_outputs,
        "expected_versions": expected_versions,
        "chain_step": chain_step,
        "prior_chain_digest": prior_chain_digest,
        "chain_input_names": chain_input_names,
        "chain_state_names": chain_state_names,
    }


def execute_state_program(
    *,
    store: PersistentStateStore,
    executor: Any,
    request: Mapping[str, Any],
    publication_guard: Callable[[], ContextManager[Any]] | None = None,
    verified_program_digest: str | None = None,
) -> dict[str, Any]:
    """Execute once from a consistent snapshot and atomically publish outputs."""
    normalized = validate_state_program(request)
    session_id = request.get("session_id")
    transition_id = request.get("transition_id")
    supplied_digest = request.get("program_digest")
    if not session_id or not transition_id or not supplied_digest:
        raise InvalidStateProgram(
            "session_id, transition_id, and program_digest are required"
        )
    observed_digest = verified_program_digest
    if observed_digest is None:
        observed_digest = state_program_digest(
            session_id=session_id,
            transition_id=transition_id,
            expected_versions=normalized["expected_versions"],
            operations=normalized["operations"],
            state_inputs=normalized["state_inputs"],
            state_outputs=normalized["state_outputs"],
            input_tensors=normalized["input_tensors"],
            result_outputs=normalized["result_outputs"],
            chain_step=normalized["chain_step"],
            prior_chain_digest=normalized["prior_chain_digest"],
            chain_input_names=normalized["chain_input_names"],
            chain_state_names=normalized["chain_state_names"],
        )
    if observed_digest != supplied_digest:
        raise InvalidStateProgram("state-program digest does not match decoded bytes")
    replay = store.replay_transition_receipt(
        session_id=session_id,
        transition_id=transition_id,
        transition_digest=observed_digest,
    )
    if replay is not None:
        return replay

    execute_start = time.perf_counter_ns()
    with store.borrow_many_for_execution(
        session_id=session_id,
        expected_versions=normalized["expected_versions"],
    ) as state_tensors:
        resident_state_bytes = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in state_tensors.values()
        )
        ordinary_input_bytes = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in normalized["input_tensors"].values()
        )
        input_data = {
            str(tensor_id): tensor
            for tensor_id, tensor in normalized["input_tensors"].items()
        }
        input_data.update(
            {
                str(tensor_id): state_tensors[state_id]
                for tensor_id, state_id in normalized["state_inputs"].items()
            }
        )
        output_ids = sorted(
            set(normalized["state_outputs"].values())
            | set(normalized["result_outputs"].values())
        )
        try:
            if hasattr(executor, "execute_bounded_program"):
                results = executor.execute_bounded_program(
                    normalized["operations"], output_ids, input_data
                )
            else:
                results = executor.execute(
                    {
                        "operations": normalized["operations"],
                        "output_ids": output_ids,
                        "input_tensors": input_data,
                    },
                    input_data,
                    return_device=True,
                )
            if not isinstance(results, dict):
                results = {output_ids[0]: results}
            if any(not torch.is_tensor(value) for value in results.values()):
                raise InvalidStateProgram("every state-program output must be a tensor")
        finally:
            # A later native op may fail after earlier kernels were queued.
            # Complete this bounded path's stream before releasing its borrows
            # and the caller's execution guard, on failure as well as success.
            # This is not recovery from a poisoned CUDA context or a fence for
            # arbitrary executors that launch untracked work on other streams.
            if store.device.type == "cuda":
                torch.cuda.current_stream(store.device).synchronize()
    execute_ns = time.perf_counter_ns() - execute_start

    replacements = {
        state_id: results[tensor_id]
        for state_id, tensor_id in normalized["state_outputs"].items()
    }
    replacement_bytes = sum(
        int(tensor.numel()) * int(tensor.element_size())
        for tensor in replacements.values()
    )
    output_digest = state_transition_digest(
        session_id=session_id,
        transition_id=transition_id,
        expected_versions={
            state_id: normalized["expected_versions"][state_id]
            for state_id in replacements
        },
        tensors=replacements,
    )
    transition_chain_digest = None
    if normalized["chain_step"] is not None:
        from djinn.core.state_transition_chain import transition_chain_link

        transition_chain_digest = transition_chain_link(
            step=normalized["chain_step"],
            prior_digest=normalized["prior_chain_digest"],
            inputs={
                name: normalized["input_tensors"][tensor_id]
                for tensor_id, name in normalized["chain_input_names"].items()
            },
            state={
                normalized["chain_state_names"][state_id]: tensor
                for state_id, tensor in replacements.items()
            },
        )
    client_results = {
        name: results[tensor_id].detach().to("cpu")
        for name, tensor_id in normalized["result_outputs"].items()
    }
    receipt = store.compare_and_swap_many(
        session_id=session_id,
        updates={
            state_id: (normalized["expected_versions"][state_id], tensor)
            for state_id, tensor in replacements.items()
        },
        transition_id=transition_id,
        transition_digest=observed_digest,
        publication_guard=publication_guard,
        preconditions=normalized["expected_versions"],
        receipt_metadata={
            "program_digest": observed_digest,
            "output_digest": output_digest,
            "server_execute_ns": execute_ns,
            "server_resource_receipt": {
                "device_type": store.device.type,
                "resident_state_bytes_before": resident_state_bytes,
                "ordinary_input_bytes": ordinary_input_bytes,
                "replacement_bytes": replacement_bytes,
                "complete_tensor_accounting": True,
            },
            "results": client_results,
            **(
                {"transition_chain_digest": transition_chain_digest}
                if transition_chain_digest is not None
                else {}
            ),
        },
    )
    return receipt


def execute_state_program_batch(
    *,
    store: PersistentStateStore,
    executor: Any,
    request: Mapping[str, Any],
    publication_guard: Callable[[], ContextManager[Any]] | None = None,
) -> dict[str, Any]:
    """Execute an ordered replay-safe continuation batch.

    Each step still has its own version check, invocation identity, receipt,
    chain link, and atomic publication. A failure may leave a committed prefix;
    resubmitting the identical batch deterministically replays that prefix and
    continues. The entire batch is validated before its first publication so a
    malformed suffix cannot cause partial state changes.
    """
    session_id = request.get("session_id")
    supplied_batch_digest = request.get("batch_digest")
    wire_steps = request.get("steps")
    if not isinstance(session_id, str) or not session_id:
        raise InvalidStateProgram("batch session_id is required")
    if not isinstance(supplied_batch_digest, str):
        raise InvalidStateProgram("batch_digest is required")
    if (
        not isinstance(wire_steps, list)
        or not wire_steps
        or len(wire_steps) > MAX_STATE_PROGRAM_BATCH_STEPS
    ):
        raise InvalidStateProgram("state-program batch has an invalid step count")
    batch_input_tensors = request.get("batch_input_tensors")
    steps = wire_steps
    if batch_input_tensors is not None:
        if not isinstance(batch_input_tensors, dict) or any(
            not torch.is_tensor(value) for value in batch_input_tensors.values()
        ):
            raise InvalidStateProgram("batch_input_tensors must contain only tensors")
        used_wire_keys = set()
        steps = []
        for index, wire_step in enumerate(wire_steps):
            if not isinstance(wire_step, dict) or "input_tensors" in wire_step:
                raise InvalidStateProgram(f"batch step {index} has ambiguous inputs")
            input_tensor_keys = wire_step.get("input_tensor_keys")
            if not isinstance(input_tensor_keys, dict):
                raise InvalidStateProgram(f"batch step {index} input keys are required")
            reconstructed = {}
            for tensor_id, wire_key in input_tensor_keys.items():
                if not isinstance(wire_key, str) or wire_key not in batch_input_tensors:
                    raise InvalidStateProgram(f"batch step {index} input key is invalid")
                if wire_key in used_wire_keys:
                    raise InvalidStateProgram("batch tensor wire keys must be unique")
                used_wire_keys.add(wire_key)
                reconstructed[tensor_id] = batch_input_tensors[wire_key]
            steps.append(
                {
                    key: value
                    for key, value in wire_step.items()
                    if key != "input_tensor_keys"
                }
                | {"input_tensors": reconstructed}
            )
        if used_wire_keys != set(batch_input_tensors):
            raise InvalidStateProgram("batch contains unreferenced tensor payloads")
    shared = {
        "schema_version": request.get("schema_version"),
        "session_id": session_id,
        "state_inputs": request.get("state_inputs"),
        "operations": request.get("operations"),
        "state_outputs": request.get("state_outputs"),
        "result_outputs": request.get("result_outputs", {}),
        "chain_input_names": request.get("chain_input_names"),
        "chain_state_names": request.get("chain_state_names"),
    }
    try:
        observed_batch_digest = state_program_batch_digest(
            session_id=session_id,
            operations=request.get("operations"),
            state_inputs=request.get("state_inputs"),
            state_outputs=request.get("state_outputs"),
            steps=steps,
            result_outputs=request.get("result_outputs", {}),
            prior_chain_digest=request.get("prior_chain_digest"),
            chain_input_names=request.get("chain_input_names"),
            chain_state_names=request.get("chain_state_names"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidStateProgram(str(exc)) from exc
    if observed_batch_digest != supplied_batch_digest:
        raise InvalidStateProgram("state-program batch digest does not match decoded bytes")

    initial_prior = request.get("prior_chain_digest")
    validation_prior = initial_prior
    prepared_requests = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise InvalidStateProgram(f"batch step {index} must be a dictionary")
        transition_id = step.get("transition_id")
        try:
            step_digest = state_program_batch_step_digest(
                batch_digest=observed_batch_digest,
                step_index=index,
                transition_id=transition_id,
            )
        except (TypeError, ValueError) as exc:
            raise InvalidStateProgram(str(exc)) from exc
        step_request = {
            **shared,
            "transition_id": transition_id,
            "expected_versions": step.get("expected_versions"),
            "input_tensors": step.get("input_tensors"),
            "chain_step": step.get("chain_step"),
            "prior_chain_digest": validation_prior,
            "program_digest": step_digest,
        }
        normalized = validate_state_program(step_request)
        if normalized["chain_step"] is not None:
            validation_prior = "0" * 64
        prepared_requests.append((step_request, step_digest))

    receipts = []
    prior_chain_digest = initial_prior
    for step_request, step_digest in prepared_requests:
        if step_request.get("chain_step") is not None:
            step_request["prior_chain_digest"] = prior_chain_digest
        receipt = execute_state_program(
            store=store,
            executor=executor,
            request=step_request,
            publication_guard=publication_guard,
            verified_program_digest=step_digest,
        )
        receipts.append(receipt)
        if step_request.get("chain_step") is not None:
            prior_chain_digest = receipt.get("transition_chain_digest")
            if not isinstance(prior_chain_digest, str):
                raise InvalidStateProgram("batch step omitted transition-chain receipt")
    return {
        "status": "success",
        "batch_digest": observed_batch_digest,
        "receipts": receipts,
        "versions": receipts[-1].get("versions", {}),
        "replayed_steps": sum(receipt.get("replayed") is True for receipt in receipts),
    }
