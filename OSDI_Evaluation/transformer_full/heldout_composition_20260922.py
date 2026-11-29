"""A new client program written after the cohort_v1 worker source freeze.

Question within the constructed intervention task: what happens when the
strongest effects from three different layers are combined with different
donor-versus-recipient contrast doses? Return answer-centered diagnostics as
well as the complete logits. This changes selection, tensor computation and
the output tree; it introduces no application endpoint or worker operator.

Creation evidence: artifacts/region_qualification_20260922/heldout_design/
WORKER_SOURCE_BEFORE.json was recorded before this file existed. The frozen
worker is the cohort_v1 source, not a worker frozen after trying this program.
"""
from __future__ import annotations

import math

from .workflow import HEADS, LAYERS, patched_forward


VARIANTS = ("layer_diverse_contrast_doses",)


def _variant(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown post-freeze client composition")


def select_sites(baseline, scores, variant):
    """Select one strongest absolute effect per layer, then three layers."""
    _variant(variant)
    if len(baseline) != 2 or len(scores) != LAYERS * HEADS:
        raise ValueError("complete two-answer exploration is required")
    base = float(baseline[0]) - float(baseline[1])
    effects = [(float(row[0]) - float(row[1])) - base for row in scores]
    if not math.isfinite(base) or not all(math.isfinite(value) for value in effects):
        raise ValueError("nonfinite intervention evidence")
    winners = [min(range(layer * HEADS, (layer + 1) * HEADS),
                   key=lambda index: (-abs(effects[index]), index))
               for layer in range(LAYERS)]
    chosen = sorted(winners, key=lambda index: (-abs(effects[index]), index))[:3]
    return tuple((index // HEADS, index % HEADS) for index in chosen)


def mixture(donors, recipients, variant):
    """Use alternating half, double and reversed half contrast by layer.

    Powers of two avoid unnecessary cross-device arithmetic differences.
    Subtract, multiply and add remain separate admitted functional operations.
    These fixed doses were chosen before any native/managed result for this
    composition; they are a compatibility experiment, not optimized treatment.
    """
    _variant(variant)
    if len(donors) != LAYERS or len(recipients) != LAYERS:
        raise ValueError("one donor and recipient capture per layer is required")
    doses = (0.5, 2.0, -0.5)
    return tuple(recipient + (donor - recipient) * doses[layer % len(doses)]
                 for layer, (donor, recipient) in enumerate(zip(donors, recipients)))


def observations(torch, logits, answers, variant):
    _variant(variant)
    selected = torch.index_select(logits, 1, answers)
    margin = selected[:, 0] - selected[:, 1]
    answer_mean = selected.sum(dim=1, keepdim=True) * 0.5
    centered = selected - answer_mean
    energy = (centered * centered).sum(dim=1)
    pair_product = selected[:, 0] * selected[:, 1]
    # Reordered/nested exports and repeated tensor objects challenge result
    # reconstruction independently of node creation order. Keep the existing
    # qualification comparator's full_logits and margin identity contract.
    return {
        "answer_contrast": {"centered": centered, "energy": energy,
                            "pair_product": pair_product},
        "repeated_margin": margin,
        "full_logits": logits,
        "diagnostics": (energy.sum(), margin,
                        {"answer_mean": answer_mean, "selected": selected}),
        "repeated_selected": (selected, {"again": selected}),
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
