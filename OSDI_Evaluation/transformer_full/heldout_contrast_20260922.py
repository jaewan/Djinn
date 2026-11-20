"""New client composition after the repaired frontend source freeze.

Choose opposed intervention effects from different layers, then apply fixed
alternating donor contrast doses and inspect answer second moments. This is a
constructed compatibility probe, not a claim of useful causal intervention.
Neither its site rule nor its arithmetic depends on observed managed results.

The original creation record in heldout_contrast_design/WORKER_SOURCE_BEFORE.json
binds this file's absence to heldout_repair_v2/SOURCE_MANIFEST.json. The earlier
heldout_composition_20260922 remains a distinct repair-qualification program.
"""
from __future__ import annotations

import math

from .workflow import HEADS, LAYERS, patched_forward


VARIANTS = ("opposed_layer_extremes",)


def _variant(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown post-repair client composition")


def select_sites(baseline, scores, variant):
    """Pair the lowest effect with the highest effect in another layer.

Extremes refer to observed margin changes, without assuming either sign is
present. The second choice excludes the whole first layer; index breaks ties.
"""
    _variant(variant)
    if len(baseline) != 2 or len(scores) != LAYERS * HEADS:
        raise ValueError("complete two-answer exploration is required")
    base = float(baseline[0]) - float(baseline[1])
    effects = [(float(row[0]) - float(row[1])) - base for row in scores]
    if not math.isfinite(base) or not all(math.isfinite(value) for value in effects):
        raise ValueError("nonfinite intervention evidence")
    lowest = min(range(len(effects)), key=lambda index: (effects[index], index))
    remaining = (index for index in range(len(effects))
                 if index // HEADS != lowest // HEADS)
    highest = min(remaining, key=lambda index: (-effects[index], index))
    return ((lowest // HEADS, lowest % HEADS),
            (highest // HEADS, highest % HEADS))


def mixture(donors, recipients, variant):
    """Alternate reversed and amplified donor-versus-recipient contrasts."""
    _variant(variant)
    if len(donors) != LAYERS or len(recipients) != LAYERS:
        raise ValueError("one donor and recipient capture per layer is required")
    doses = (-1.0, 1.5)
    return tuple(recipient + (donor - recipient) * doses[layer % 2]
                 for layer, (donor, recipient) in enumerate(zip(donors, recipients)))


def observations(torch, logits, answers, variant):
    _variant(variant)
    selected = torch.index_select(logits, 1, answers)
    first, second = selected[:, 0], selected[:, 1]
    margin = first - second
    answer_squares = selected * selected
    cross_product = first * second
    squared_margin = margin * margin
    answer_sum = selected.sum(dim=1)
    # These insertion orders are part of the strict native result-tree check.
    # Nested lists, tuples and dictionaries contain repeated tensor objects.
    return {
        "second_moments": {
            "squared_margin": squared_margin,
            "answer_squares": answer_squares,
            "cross_product": cross_product,
        },
        "repeated_margin": margin,
        "full_logits": logits,
        "diagnostics": (squared_margin.sum(), margin,
                        [answer_sum, {"selected": selected,
                                      "answer_squares": answer_squares}]),
        "repeated_selected": [{"again": selected},
                              (cross_product, selected, answer_sum)],
    }


def composition(torch, model, variant):
    _variant(variant)

    def execute(ids, mask, answers, *values):
        donors = mixture(values[:LAYERS], values[LAYERS:2 * LAYERS], variant)
        logits = patched_forward(
            torch, model, ids, mask, answers, donors, values[2 * LAYERS:],
            selected_only=False,
        )
        return observations(torch, logits, answers, variant)

    return execute
