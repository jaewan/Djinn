"""Pure PyTorch functions for the complete result-guided GPT-2 episode.

These functions contain no Djinn or transport calls.  They make model state,
retained donors, intervention masks, and selected observations explicit so the
same application contract can run locally, through a centralized service, or
as managed regions.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json


LAYERS = 12
HEADS = 12
WIDTH = 64
EMBEDDING = HEADS * WIDTH


def state_table(model, values):
    names = tuple({**dict(model.named_parameters()), **dict(model.named_buffers())})
    if len(names) != len(values):
        raise ValueError("model state arity mismatch")
    return dict(zip(names, values))


def capture_donors(torch, model, ids, *values):
    """Execute the ordinary model and return each c_proj input's last token."""
    donors = []
    with ExitStack() as hooks:
        for block in model.transformer.h:
            def capture(_module, args):
                donors.append(args[0][:, -1, :])
            hooks.callback(block.attn.c_proj.register_forward_pre_hook(capture).remove)
        torch.func.functional_call(
            model, state_table(model, values), (),
            dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                 use_cache=False, return_dict=False),
        )
    if len(donors) != LAYERS:
        raise ValueError("incomplete donor capture")
    return tuple(donors)


def ordinary_scores(torch, model, ids, answer_ids, *values):
    logits = torch.func.functional_call(
        model, state_table(model, values), (),
        dict(input_ids=ids, attention_mask=torch.ones_like(ids),
             use_cache=False, return_dict=False),
    )[0][:, -1, :]
    return torch.index_select(logits, 1, answer_ids)


def patched_forward(torch, model, ids, masks, answer_ids, donors, values,
                    *, selected_only):
    """Run functional head replacement described entirely by Boolean masks.

    ``masks`` has [layer,batch,sequence,head,1] geometry.  This avoids mutable
    slice assignment and makes a client-selected composition ordinary tensor
    data rather than uploaded code or an application-specific worker command.
    """
    batch, sequence = ids.shape
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            donor = donors[layer]
            mask = masks[layer]

            def patch(_module, args, donor=donor, mask=mask):
                value = args[0]
                shaped = value.view(batch, sequence, HEADS, WIDTH)
                replacement = donor.view(1, 1, HEADS, WIDTH).expand(
                    batch, sequence, HEADS, WIDTH
                )
                updated = torch.where(mask, replacement, shaped).view(
                    batch, sequence, EMBEDDING
                )
                return (updated,) + args[1:]

            hooks.callback(block.attn.c_proj.register_forward_pre_hook(patch).remove)
        logits = torch.func.functional_call(
            model, state_table(model, values), (),
            dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                 use_cache=False, return_dict=False),
        )[0][:, -1, :]
    return torch.index_select(logits, 1, answer_ids) if selected_only else logits


def exploration_masks(torch, sequence):
    masks = torch.zeros(
        (LAYERS, LAYERS * HEADS, sequence, HEADS, 1), dtype=torch.bool,
    )
    for layer in range(LAYERS):
        for head in range(HEADS):
            masks[layer, layer * HEADS + head, -1, head, 0] = True
    return masks


def exploration_mask_batches(torch, sequence, batch_heads=6):
    """Return fixed-shape masks in canonical layer/head candidate order."""
    if type(batch_heads) is not int or batch_heads <= 0 or HEADS % batch_heads:
        raise ValueError("batch_heads must evenly divide the admitted head count")
    result = []
    for layer in range(LAYERS):
        for start in range(0, HEADS, batch_heads):
            masks = torch.zeros(
                (LAYERS, batch_heads, sequence, HEADS, 1), dtype=torch.bool,
            )
            for row, head in enumerate(range(start, start + batch_heads)):
                masks[layer, row, -1, head, 0] = True
            result.append(masks)
    return result


def composite_masks(torch, sequence, selection):
    normalized = normalize_selection(selection)
    masks = torch.zeros((LAYERS, 1, sequence, HEADS, 1), dtype=torch.bool)
    for layer, head in normalized:
        masks[layer, 0, -1, head, 0] = True
    return masks


def normalize_selection(selection):
    if (type(selection) not in (list, tuple) or len(selection) != 3
            or any(type(site) not in (list, tuple) or len(site) != 2
                   or any(type(value) is not int for value in site)
                   for site in selection)):
        raise ValueError("selection must contain exactly three layer/head sites")
    result = tuple((int(layer), int(head)) for layer, head in selection)
    if (len(set(result)) != len(result)
            or any(not 0 <= layer < LAYERS or not 0 <= head < HEADS
                   for layer, head in result)):
        raise ValueError("invalid or duplicate layer/head selection")
    return result


def exploration_digest(baseline, scores, candidates):
    payload = dict(
        baseline=[float(value) for value in baseline],
        scores=[[float(value) for value in row] for row in scores],
        candidates=[list(site) for site in candidates],
    )
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def select_top_three(baseline, scores):
    candidates = [(layer, head) for layer in range(LAYERS) for head in range(HEADS)]
    if len(scores) != len(candidates):
        raise ValueError("incomplete exploration")
    base = float(baseline[0]) - float(baseline[1])
    effects = [(float(row[0]) - float(row[1])) - base for row in scores]
    order = sorted(range(len(candidates)), key=lambda index: (-effects[index], candidates[index]))
    return tuple(candidates[index] for index in order[:3]), effects
