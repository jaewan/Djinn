"""Native CPU value oracle. It never imports or queries either backend."""
from __future__ import annotations

import torch

from .contract import require


def tensor_record(value):
    require(type(value) is torch.Tensor, "observation is not an ordinary tensor")
    require(value.device.type == "cpu", "observation must be CPU owned")
    require(value.dtype == torch.float32, "observation dtype")
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "values": value.detach().reshape(-1).tolist()}


def native_reference(history, shape=(4, 4)):
    """Resolve values from native views, independent of backend state/versions.

    Placement has no value effect. Known-uncommitted writes do not advance the
    reference. Version and placement observations are separate relational checks.
    """
    base = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    owners, handles, capabilities, observations = set(), {}, {}, {}
    tensors, geometry, probes, retained, max_handles = {}, {}, {}, set(), 0
    with torch.no_grad():
        for index, step in enumerate(history["steps"], 1):
            op, owner = step["op"], step.get("owner")
            if op == "open":
                require(owner not in owners, "duplicate live owner in history")
                owners.add(owner)
            elif op == "publish_shared":
                require(owner in owners, "unknown publisher")
                value = base.clone()
                handles[step["name"]] = (owner, value)
                capabilities[step["capability"]] = value
            elif op == "attach":
                require(owner in owners, "unknown attaching owner")
                handles[step["name"]] = (owner, capabilities[step["capability"]])
            elif op in ("private_clone", "view"):
                prior_owner, value = handles[step["source"]]
                require(owner == prior_owner, "foreign source in history")
                if op == "private_clone":
                    result = value.clone()
                elif step["kind"] == "transpose":
                    result = value.t()
                elif step["kind"] == "row_slice":
                    result = value[step["start"]:step["stop"]]
                else:
                    raise ValueError("unknown native view kind")
                handles[step["name"]] = (owner, result)
            elif op == "mutate":
                if not step.get("expect_error"):
                    for write in step["writes"]:
                        prior_owner, value = handles[write["handle"]]
                        require(owner == prior_owner, "foreign mutation in history")
                        torch.ops.aten.add_.Tensor(value, write["delta"])
            elif op == "observe":
                prior_owner, value = handles[step["source"]]
                require(owner == prior_owner, "foreign observation")
                snapshot = value.detach().clone(memory_format=torch.contiguous_format)
                label = step["observation"]
                observations[label] = tensor_record(snapshot)
                if step.get("retain", False):
                    tensors[label] = snapshot
                    retained.add(label)
            elif op == "metadata":
                prior_owner, value = handles[step["source"]]
                require(owner == prior_owner, "foreign metadata")
                geometry[step["observation"]] = dict(
                    shape=list(value.shape), stride=list(value.stride()),
                    offset=value.storage_offset())
            elif op == "release":
                prior_owner, _ = handles.pop(step["source"])
                require(owner == prior_owner, "foreign release")
            elif op in ("close", "close_during_mutation", "delivery_during_close"):
                require(owner in owners, "closing unknown owner")
                if op == "delivery_during_close":
                    probes[step["observation"]] = tensor_record(handles[step["source"]][1])
                handles = {key: item for key, item in handles.items() if item[0] != owner}
                owners.remove(owner)
            elif op == "check":
                label = step["observation"]
                require(label in retained, "late check requires retained snapshot")
                require(tensor_record(tensors[label]) == observations[label], "native snapshot changed")
            elif op == "drop_snapshot":
                label = step["observation"]
                require(label in retained, "drop missing snapshot")
                retained.remove(label)
                del tensors[label]
            elif op not in ("park", "inventory", "stale_mutation"):
                raise ValueError(f"unknown history operation at {index}: {op}")
            max_handles = max(max_handles, len(handles))
            require(max_handles <= 8, "history exceeds handle envelope")
    require(not handles and not owners, "history does not release all logical owners")
    require(not retained, "history retains driver snapshots at terminal")
    return {"observations": observations, "geometry": geometry, "probe_values": probes,
            "max_remote_handles": max_handles}
