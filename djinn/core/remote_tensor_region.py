"""Logical guards for the bounded functional region extension to groups."""

import torch

REGION_SCHEMA = "djinn.remote-region/1"
OBSERVE_SCHEMA = "djinn.remote-region-observe/1"
OBSERVE_INPUT_SCHEMA = "djinn.remote-region-observe-input/1"
REGION_BUDGET_SCHEMA = "djinn.remote-region-budget/1"


def framework_abi_version():
    """Release-level ABI shared by matching CPU and CUDA PyTorch builds."""
    return str(torch.__version__).split("+", 1)[0]


def rewrite_references(tree, reference):
    """Rewrite typed tensor references, never strings in literal dictionaries."""
    if type(tree) is not dict:
        return tree
    key, value = next(iter(tree.items()))
    if key == "tensor":
        return {key: reference(value)}
    if key in ("tuple", "list"):
        return {key: [rewrite_references(x, reference) for x in value]}
    if key == "dict":
        return {key: {k: rewrite_references(v, reference) for k, v in value.items()}}
    return tree


def input_signature(descriptors):
    """Exclude concrete identity/version; preserve alias and handle equivalence."""
    backing, objects = {}, {}
    result = []
    for info in descriptors:
        result.append(dict(
            backing=backing.setdefault(info["storage_id"], len(backing)),
            object=objects.setdefault(info["handle"], len(objects)),
            shape=list(info["shape"]), stride=list(info["stride"]),
            storage_offset=info["storage_offset"], storage_bytes=info["storage_bytes"],
            dtype=info.get("dtype", "torch.float32"),
        ))
    return result
