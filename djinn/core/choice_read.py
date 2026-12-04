"""Validation shared by the exact-version client and worker."""

READ_SCHEMA = 'djinn.kv-read/1'


def token_ids(values):
    if (not isinstance(values, (list, tuple)) or not values
            or any(type(value) is not int or not 0 <= value < 2**63 for value in values)):
        raise ValueError('expected a nonempty sequence of nonnegative integer token IDs')
    return list(values)


def select_choice(logits, choices):
    """Use caller order to break ties, including across distinct tokens."""
    import torch

    if (not torch.is_tensor(logits) or logits.ndim != 3 or logits.shape[0] != 1
            or not logits.shape[1] or max(choices) >= logits.shape[-1]):
        raise ValueError('choice selection requires single-sequence vocabulary logits')
    scores = logits[0, -1, choices]
    return select_choice_scores(scores, choices)


def select_choice_scores(scores, choices):
    """Select from already-gathered scores in the caller's order."""
    import torch

    if (not torch.is_tensor(scores) or scores.ndim != 1 or len(scores) != len(choices)
            or not scores.is_floating_point()):
        raise ValueError('choice selection requires one score per requested token')
    if torch.isnan(scores).any().item():
        raise ValueError('choice scores contain NaN')
    return choices[scores.argmax().item()], scores
