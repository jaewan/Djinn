"""Independent head-slice algebra, preserved originals and decision defeaters."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path

import pytest
import torch

from fixtures import tiny_model
from head_patching_screen import candidate_heads, choose_heads, native_capture, native_patch, screen_verdict


def protocol():
    return json.loads(Path(__file__).with_name('head_patching_protocol.json').read_text())


def test_cohorts_are_disjoint_and_selection_ignores_confirmation():
    p = protocol()
    assert not ({x for pair in p['development']['names'] for x in pair} &
                {x for pair in p['confirmation']['names'] for x in pair})
    assert not set(p['development']['templates']) & set(p['confirmation']['templates'])
    effects = torch.zeros(24, 144)
    effects[:, 8*12+2] = 3
    effects[:, 9*12+3] = 2
    effects[:, 10*12+4] = 1
    selected = choose_heads(p, effects)
    assert selected['selected'] == [[8, 2], [9, 3], [10, 4]]
    assert selected['deepest'] == [[11, 0], [11, 1], [11, 2]]
    for bad in (effects[:-1], effects[:, :-1], effects * float('nan')):
        with pytest.raises(ValueError):
            choose_heads(p, bad)


def test_confirmation_cannot_pass_on_constant_deepest_or_empty_results():
    p = protocol()
    rows = [{'case_id': i, 'effects': {'selected': 2., 'deepest': 0., 'random': 0.},
             'repeat_exact': True if i == 24 else None} for i in range(24, 48)]
    assert screen_verdict(p, rows)['passed']
    for mutation in ('same_deepest', 'small_effect', 'failed_repeat'):
        bad = copy.deepcopy(rows)
        if mutation == 'same_deepest':
            for r in bad: r['effects']['deepest'] = r['effects']['selected']
        elif mutation == 'small_effect':
            for r in bad: r['effects']['selected'] = .1
        else: bad[0]['repeat_exact'] = False
        assert not screen_verdict(p, bad)['passed']
    for bad in ([], rows[:-1], [rows[0]] * 24):
        with pytest.raises(ValueError): screen_verdict(p, bad)


@torch.no_grad()
def test_preprojection_head_patch_matches_independent_linear_output_delta():
    model = tiny_model('gpt2', 13)
    clean_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    ids = torch.tensor([[1, 2, 3, 9, 5, 6, 7]])
    _, donors = native_capture(model, clean_ids)
    original = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    frozen = {k: v.clone() for k, v in donors.items()}
    patched = native_patch(model, ids, donors, [[1, 2]])
    identity = native_patch(model, ids, donors, [])
    assert torch.equal(identity, original)
    assert not torch.equal(patched, original)
    projection = model.transformer.h[1].attn.c_proj
    received = {}
    def inputs(_module, args):
        received['value'] = args[0].clone()
    def output_delta(_module, _args, output):
        # Independent route: modify projected output using just the selected
        # weight rows, rather than replacing a slice of the projection input.
        width = model.config.n_embd // model.config.n_head
        lo, hi = 2*width, 3*width
        delta = (donors[1][:, lo:hi] - received['value'][:, -1, lo:hi]) @ projection.weight[lo:hi]
        changed = output.clone()
        changed[:, -1] += delta
        return changed
    with ExitStack() as hooks:
        hooks.callback(projection.register_forward_pre_hook(inputs).remove)
        hooks.callback(projection.register_forward_hook(output_delta).remove)
        independent = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    torch.testing.assert_close(patched, independent, atol=1e-6, rtol=1e-5)
    wrong_head = native_patch(model, ids, donors, [[1, 1]])
    assert not torch.allclose(wrong_head, independent, atol=1e-6, rtol=1e-5)
    assert all(torch.equal(donors[k], v) for k, v in frozen.items())
    assert torch.equal(native_patch(model, ids, donors, []), original)
    assert not projection._forward_hooks and not projection._forward_pre_hooks


@pytest.mark.parametrize('heads', [[[0, 4]], [[-1, 0]], [[3, 0]], [[0, True]], [[1, 2], [1, 2]]])
def test_invalid_head_specs_refuse_before_installing_hooks(heads):
    model = tiny_model('gpt2', 13)
    ids = torch.tensor([[1, 2, 3, 4]])
    _, donors = native_capture(model, ids)
    with pytest.raises(ValueError): native_patch(model, ids, donors, heads)
    assert all(not b.attn.c_proj._forward_hooks and not b.attn.c_proj._forward_pre_hooks for b in model.transformer.h)
