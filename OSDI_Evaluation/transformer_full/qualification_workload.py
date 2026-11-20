"""Client-defined compositions for the managed-region qualification.

Only this client/oracle module knows the application. Both worker routes receive
generic tensor regions. The native oracle uses the independent slice-hook replay.
"""
from __future__ import annotations

import hashlib

from .workflow import LAYERS, HEADS, patched_forward


VARIANTS = ("signed_nested", "magnitude_mixture", "negative_energy")


def select_sites(baseline, scores, variant):
    if variant not in VARIANTS or len(scores) != LAYERS * HEADS:
        raise ValueError("invalid composition or incomplete exploration")
    base = float(baseline[0]) - float(baseline[1])
    effects = [(float(row[0]) - float(row[1])) - base for row in scores]
    metric = {
        "signed_nested": lambda x: -x,
        "magnitude_mixture": lambda x: -abs(x),
        "negative_energy": lambda x: x,
    }[variant]
    order = sorted(range(len(effects)), key=lambda i: (metric(effects[i]), i))
    return tuple((i // HEADS, i % HEADS) for i in order[:3])


def mixture(donors, recipients, variant):
    if variant == "magnitude_mixture":
        return tuple(left * 0.25 + right * 0.75
                     for left, right in zip(donors, recipients))
    if variant == "negative_energy":
        return tuple(left - right + left for left, right in zip(donors, recipients))
    return tuple(donors)


def observations(torch, logits, answers, variant):
    selected = torch.index_select(logits, 1, answers)
    margin = selected[:, 0] - selected[:, 1]
    if variant == "negative_energy":
        statistic = (selected ** 2).sum()
    else:
        statistic = selected.sum()
    # Result traversal deliberately disagrees with operator creation order.
    # The repeated margin must reconstruct as one object, not another copy.
    return {"diagnostics": (statistic, margin, selected),
            "full_logits": logits, "repeated_margin": margin}


def composition(torch, model, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown held-out composition")

    def execute(ids, mask, answers, *values):
        donors = mixture(values[:LAYERS], values[LAYERS:2 * LAYERS], variant)
        logits = patched_forward(
            torch, model, ids, mask, answers, donors, values[2 * LAYERS:],
            selected_only=False,
        )
        return observations(torch, logits, answers, variant)

    return execute


def compare(torch, actual, expected):
    from torch.utils import _pytree

    actual_leaves, actual_tree = _pytree.tree_flatten(actual)
    expected_leaves, expected_tree = _pytree.tree_flatten(expected)
    if actual_tree != expected_tree or len(actual_leaves) != len(expected_leaves):
        raise AssertionError("observation result tree mismatch")
    exact, max_error = True, 0.0
    for left, right in zip(actual_leaves, expected_leaves):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError("observation geometry mismatch")
        max_error = max(max_error, float((left - right).abs().max()))
        exact = exact and bool(torch.equal(left, right))
        if not torch.allclose(left, right, rtol=1e-4, atol=1e-5):
            raise AssertionError(f"observation numerical mismatch: {max_error}")
    if actual["diagnostics"][1] is not actual["repeated_margin"]:
        raise AssertionError("repeated result identity was lost")
    for i, value in enumerate(expected_leaves):
        for j in range(i):
            if value is expected_leaves[j] and actual_leaves[i] is not actual_leaves[j]:
                raise AssertionError("nested repeated result identity was lost")
    if not torch.equal(actual["full_logits"], expected["full_logits"]):
        raise AssertionError("full composite logits are not bitwise exact")
    return dict(tolerance_pass=True, bitwise_exact=exact, max_abs_error=max_error,
                full_logits_bitwise_exact=True, repeated_result_identity=True,
                full_logits_sha256=hashlib.sha256(
                    actual["full_logits"].contiguous().numpy().tobytes()).hexdigest())
