"""Shared application arithmetic; no RPC, ownership, placement, or model calls.

This measures last-token attention-head contribution magnitudes at one fixed
GPT-2 projection site. It does not measure a causal effect on final logits.
"""


def diagnose(torch, donor, recipient, mask, weight):
    delta = donor - recipient
    masked = delta * mask
    projected = masked @ weight
    squared = projected * projected
    scores = squared.sum(dim=1)
    return scores, [delta, masked, projected, squared]


def apply_selected(torch, donor, recipient, weight, selected):
    work = recipient.clone()
    view = work.view(12, 64)
    target = view[selected]
    donor_view = donor.view(12, 64)
    donor_head = donor_view[selected]
    target.copy_(donor_head)
    output = work @ weight
    return output, [work, view, target, donor_view, donor_head]
