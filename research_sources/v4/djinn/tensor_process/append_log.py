"""A non-KV architecture fixture for ``AppendExtentEngine``.

The fixture models a batched reinforcement-learning rollout log.  It is not an
application claim: it exists to show that immutable resident extents, portable
snapshots, and ProcessAuthority lifecycle are workload-neutral rather than KV
session machinery in disguise.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import torch

from djinn.tensor_process.append_extent import (
    APPEND_EXTENT_DISCIPLINE,
    AppendFieldSpec,
    append_schema_digest,
    build_append_extent_seed,
)


ROLLOUT_LOG_SCHEMA = "djinn.fixture.rollout_log/v1"
ROLLOUT_APPEND_TRANSITION = "djinn.fixture.rollout_log.append/v1"


def rollout_log_fields(*, observation_width: int) -> dict[str, AppendFieldSpec]:
    if type(observation_width) is not int or observation_width <= 0:
        raise ValueError("observation_width must be a positive exact int")
    return {
        "actions": AppendFieldSpec(torch.int64),
        "observations": AppendFieldSpec(torch.float32, (observation_width,)),
        "rewards": AppendFieldSpec(torch.float32),
        "terminals": AppendFieldSpec(torch.bool),
    }


def append_rollout_records(
    *, tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, Any],
    inputs: Mapping[str, Any],
):
    """Produce a private extent; committed history is intentionally absent."""
    if tensors:
        raise ValueError("append rollout transitions must not receive committed pages")
    observations = inputs["observations"]
    actions = inputs["actions"]
    rewards = inputs["rewards"]
    terminals = inputs["terminals"]
    if not all(torch.is_tensor(value) for value in (
        observations, actions, rewards, terminals,
    )):
        raise TypeError("rollout fields must be tensors")
    if observations.ndim != 2:
        raise ValueError("observations must be [records, features]")
    records = int(observations.shape[0])
    if tuple(actions.shape) != (records,) or tuple(rewards.shape) != (records,) \
            or tuple(terminals.shape) != (records,):
        raise ValueError("rollout fields disagree on the record dimension")
    extent = {
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "terminals": terminals,
    }
    return (
        extent,
        {"append_records": records},
        {
            "appended_records": records,
            "end_position": int(metadata["logical_length"]) + records,
        },
    )


def register_rollout_append_transition(
    authority: Any,
    *,
    observation_width: int,
    certify_identity_provenance: bool = False,
):
    fields = rollout_log_fields(observation_width=observation_width)
    binds = {
        "state_discipline": APPEND_EXTENT_DISCIPLINE,
        "append_schema_digest": append_schema_digest(fields),
        "fixture_schema": ROLLOUT_LOG_SCHEMA,
    }
    if certify_identity_provenance:
        binds["append_identity_provenance"] = json.dumps(
            {name: name for name in sorted(fields)},
            sort_keys=True,
            separators=(",", ":"),
        )
    return authority.register_transition(
        name=ROLLOUT_APPEND_TRANSITION,
        implementation=append_rollout_records,
        input_schema={
            "actions": "tensor",
            "observations": "tensor",
            "rewards": "tensor",
            "terminals": "tensor",
        },
        output_schema={"appended_records": "int", "end_position": "int"},
        binds=binds,
    )


def build_rollout_log_seed(
    *, session_id: str, continuation_id: str, observation_width: int,
):
    fields = rollout_log_fields(observation_width=observation_width)
    return build_append_extent_seed(
        session_id=session_id,
        continuation_id=continuation_id,
        fields=fields,
    )


__all__ = [
    "ROLLOUT_APPEND_TRANSITION",
    "ROLLOUT_LOG_SCHEMA",
    "append_rollout_records",
    "build_rollout_log_seed",
    "register_rollout_append_transition",
    "rollout_log_fields",
]
