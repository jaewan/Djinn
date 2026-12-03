"""Exact, remotely executed intervention grids on a registered GPT-2 model."""

import uuid

import torch

from ...core.patch_grid_contract import SCHEMA, validate_grid
from ...core.persistent_state import (
    PersistentTensor,
    adopt_remote_state,
    current_session_epoch,
    current_session_id,
    _require_coordinator,
)


def _owner():
    epoch = current_session_epoch()
    if type(epoch) is not int or epoch < 0:
        raise ValueError("activation grids require an explicit djinn.session epoch")
    return current_session_id(), epoch


def _submit(fingerprint, input_ids, spec, owner, directives=None):
    from ...backend.runtime.blocking_async_bridge import run_coroutine_blocking

    validate_grid(spec)
    if _owner() != owner:
        raise ValueError("the activation grid belongs to a different session or epoch")
    hints = dict(session_id=owner[0], epoch=owner[1], execution_phase="generic", stage=SCHEMA, patch_grid=spec)
    if directives is not None:
        hints["activation_directives"] = directives
    # Older model-v1 workers refuse the stage marker before executing any effects.
    value, metrics = run_coroutine_blocking(
        _require_coordinator().execute_remote_model(
            fingerprint, {"input_ids": input_ids}, semantic_hints=hints, return_metrics=True
        )
    )
    report = metrics.get("patch_grid") or {}
    if report.get("schema") != SCHEMA:
        raise RuntimeError("worker did not confirm the activation grid contract")
    return value, metrics


def _ids(value):
    if (
        not torch.is_tensor(value)
        or value.device.type != "cpu"
        or value.dtype != torch.long
        or value.ndim != 2
        or value.shape[0] != 1
        or not 1 <= value.shape[1] <= 1024
    ):
        raise ValueError("expected one unpadded int64 CPU input_ids sequence")
    return value.detach().clone()


def _check_handle(handle, owner):
    if not isinstance(handle, PersistentTensor) or handle.is_closed or (handle.session_id, handle.epoch) != owner:
        raise ValueError("expected a live donor handle owned by this session and epoch")


def capture_grid_donors(model, input_ids, layers, *, position, replace=None):
    """Capture a bank in one source forward. Replace one donor conditionally when requested."""
    owner, ids, layers = _owner(), _ids(input_ids), list(layers)
    if type(position) is not int or not -ids.shape[1] <= position < ids.shape[1]:
        raise ValueError("donor position is outside the input sequence")
    if (
        not 1 <= len(layers) <= 64
        or any(type(i) is not int or i < 0 for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("select distinct nonnegative donor layers")
    if replace is not None:
        _check_handle(replace, owner)
        if len(layers) != 1:
            raise ValueError("replacement selects one donor")
    captures = [
        dict(
            module=f"transformer.h.{i}",
            output_index=0,
            positions=[position],
            session_id=owner[0],
            state_id=replace.state_id if replace is not None else "activation-" + uuid.uuid4().hex,
            expected_version=replace.version if replace is not None else -1,
        )
        for i in layers
    ]
    value, metrics = _submit(model.register(), ids, dict(schema=SCHEMA, op="capture"), owner, {"capture": captures})
    reports = {r["state_id"]: r for r in metrics.get("activation_captures", ())}
    if (
        value is not None
        or metrics["patch_grid"].get("output") != "ack"
        or set(reports) != {c["state_id"] for c in captures}
    ):
        raise RuntimeError("incomplete donor acknowledgement")
    bank = {}
    for layer, spec in zip(layers, captures):
        row = reports[spec["state_id"]]
        if row.get("version") != spec["expected_version"] + 1 or row.get("module") != spec["module"]:
            raise RuntimeError("worker acknowledged a different donor version or layer")
        bank[layer] = adopt_remote_state(
            state_id=spec["state_id"],
            session_id=owner[0],
            epoch=owner[1],
            name=None,
            shape=torch.Size(row["shape"]),
            dtype=getattr(torch, row["dtype"].removeprefix("torch.")),
            version=row["version"],
        )
    return bank


class ActivationGrid:
    """Freeze a recipient and ordered (donor handle, target layer) interventions.

    run('display') returns token_ids and probabilities. run('rows') returns
    complete final vocabulary rows. inspect(i) re-executes just that branch
    for full logits with the original versions and registered placement.
    """

    def __init__(self, model, input_ids, interventions):
        self._owner = _owner()
        self._input_ids = _ids(input_ids)
        self._vocab_size = model.model.config.vocab_size
        self._branches = []
        for donor, layer in interventions:
            _check_handle(donor, self._owner)
            self._branches.append([donor.state_id, donor.version, layer])
        validate_grid(dict(schema=SCHEMA, op="evaluate", output="display", branches=self._branches))
        self._fingerprint = model.register()
        self._placement = None
        self._numerics = None
        self.last_metrics = None

    def _run(self, branches, output):
        spec = dict(schema=SCHEMA, op="evaluate", branches=branches, output=output)
        if self._placement is not None:
            spec["placement"] = self._placement
            spec["numerics"] = self._numerics
        result, metrics = _submit(self._fingerprint, self._input_ids, spec, self._owner)
        report = metrics["patch_grid"]
        if (
            report.get("output") != output
            or report.get("branches") != len(branches)
            or not isinstance(report.get("placement"), dict)
            or not isinstance(report.get("numerics"), dict)
            or (
                self._placement is not None
                and (self._placement != report["placement"] or self._numerics != report["numerics"])
            )
        ):
            raise RuntimeError("worker returned an inconsistent intervention grid")

        def matches(value, dtype, shape):
            return (
                torch.is_tensor(value)
                and value.dtype == dtype
                and value.device.type == "cpu"
                and tuple(value.shape) == shape
            )

        if output == "display":
            shape = (len(branches),)
            valid = (
                isinstance(result, dict)
                and set(result) == {"token_ids", "probabilities"}
                and matches(result["token_ids"], torch.int32, shape)
                and matches(result["probabilities"], torch.float32, shape)
            )
        else:
            shape = (
                (len(branches), self._vocab_size)
                if output == "rows"
                else (1, self._input_ids.shape[1], self._vocab_size)
            )
            valid = matches(result, torch.float32, shape)
        if not valid:
            raise RuntimeError("worker returned a malformed activation grid readout")
        self._placement = dict(report["placement"])
        self._numerics = dict(report["numerics"])
        self.last_metrics = report
        return result

    def run(self, output="display"):
        if output not in ("display", "rows"):
            raise ValueError("select display or rows, or inspect one branch for full logits")
        return self._run(self._branches, output)

    def inspect(self, index):
        if type(index) is not int or not 0 <= index < len(self._branches):
            raise IndexError("grid intervention index out of bounds")
        return self._run([self._branches[index]], "full")
