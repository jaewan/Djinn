"""CPU expressibility, observed work and discriminating R9-M counterexamples.

The reference executes a clean full forward, an untouched corrupt full forward,
then one fresh full corrupt forward per singleton. It never calls a Djinn or
wavefront helper and never replaces a prefix with captured hidden states.
"""
from contextlib import ExitStack
from pathlib import Path
import random
import types

import pytest
import torch

from fixtures import tiny_model
import fused_probe


def full_map():
    patches = [[[layer, head]] for layer in range(3) for head in range(4)]
    random.Random(60913).shuffle(patches)
    return patches


def fixture():
    model = tiny_model('gpt2', 60912)
    clean = torch.tensor([[4, 6, 8, 10]])
    corrupt = torch.tensor([[4, 7, 8, 10]])
    return model, clean, corrupt, full_map(), list(range(128))


@torch.no_grad()
def serial_reference(model, clean, corrupt, patches, score_ids):
    donors, bases = {}, {'clean': {}, 'corrupt': {}}

    def forward(ids, role=None):
        with ExitStack() as hooks:
            if role:
                for layer, block in enumerate(model.transformer.h):
                    def observe(_module, args, layer=layer):
                        bases[role][layer] = args[0].detach().clone()
                    hooks.callback(block.attn.c_attn.register_forward_pre_hook(observe).remove)
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, return_dict=True).logits
        return logits[:, -1, score_ids].cpu()

    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            def capture(_module, args, layer=layer):
                donors[layer] = args[0][0, -1].detach().clone()
            hooks.callback(block.attn.c_proj.register_forward_pre_hook(capture).remove)
        clean_scores = forward(clean, 'clean')
    corrupt_scores = forward(corrupt, 'corrupt')
    result = []
    for singleton in patches:
        layer, head = singleton[0]
        width = model.config.n_embd // model.config.n_head
        begin, end = head * width, (head + 1) * width

        def replace(_module, args):
            value = args[0].clone()
            value[0, -1, begin:end] = donors[layer][begin:end]
            return (value,) + args[1:]

        with ExitStack() as hooks:
            hooks.callback(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(replace).remove)
            result.append(forward(corrupt))
    return {'clean': clean_scores, 'corrupt': corrupt_scores, 'scores': torch.cat(result)}, bases


def hook_counts(model):
    return [(len(module._forward_pre_hooks), len(module._forward_hooks)) for module in model.modules()]


def assert_scores(actual, expected):
    assert set(actual) == {'clean', 'corrupt', 'scores'}
    for key in expected:
        assert actual[key].device.type == 'cpu'
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=1e-6)


def test_full_permuted_map_matches_independent_serial_and_preserves_base_rows():
    model, clean, corrupt, patches, score_ids = fixture()
    expected, bases = serial_reference(model, clean, corrupt, patches, score_ids)
    before_inputs = [clean.clone(), corrupt.clone()]
    before_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    visits, actual_bases = [], {}
    before_hooks = hook_counts(model)
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            def observe(_module, args, layer=layer):
                visits.append([layer, args[0].shape[0]])
                actual_bases[layer] = args[0][:2].detach().clone()
            hooks.callback(block.attn.c_attn.register_forward_pre_hook(observe).remove)
        actual = fused_probe.fused(model, clean, corrupt, patches, score_ids)
    assert_scores(actual, expected)
    assert visits == [[0, 6], [1, 10], [2, 14]]
    assert sum(rows for _, rows in visits) == 30
    for layer in range(3):
        torch.testing.assert_close(actual_bases[layer],
                                   torch.cat([bases['clean'][layer], bases['corrupt'][layer]]),
                                   rtol=0, atol=1e-6)
    assert torch.equal(clean, before_inputs[0]) and torch.equal(corrupt, before_inputs[1])
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), before_parameters))
    assert hook_counts(model) == before_hooks
    # A second call must not execute hooks retained from the first.
    assert_scores(fused_probe.fused(model, clean, corrupt, patches, score_ids), expected)
    assert hook_counts(model) == before_hooks


@pytest.mark.parametrize('change', [
    'partial', 'duplicate', 'joint', 'empty', 'bad_layer', 'bad_head', 'bool_site',
    'non_pair', 'non_map', 'batch', 'length', 'empty_ids', 'float_ids',
    'out_of_vocab', 'too_long', 'no_scores', 'duplicate_scores', 'bad_score',
    'bool_score', 'training', 'non_gpt2', 'non_eager', 'pruned', 'module_geometry',
])
def test_invalid_request_refused_before_any_model_work(change):
    model, clean, corrupt, patches, score_ids = fixture()
    if change == 'partial': patches.pop()
    if change == 'duplicate': patches[-1] = patches[0]
    if change == 'joint': patches[0] += patches[1]
    if change == 'empty': patches[0] = []
    if change == 'bad_layer': patches[0] = [[3, 0]]
    if change == 'bad_head': patches[0] = [[0, 4]]
    if change == 'bool_site': patches[0] = [[False, 0]]
    if change == 'non_pair': patches[0] = [1]
    if change == 'non_map': patches = None
    if change == 'batch': clean = clean.repeat(2, 1)
    if change == 'length': corrupt = corrupt[:, :-1]
    if change == 'empty_ids': clean = clean[:, :0]
    if change == 'float_ids': clean = clean.float()
    if change == 'out_of_vocab': clean[0, 0] = 128
    if change == 'too_long': clean = torch.zeros((1, 33), dtype=torch.long)
    if change == 'no_scores': score_ids = None
    if change == 'duplicate_scores': score_ids = [3, 3]
    if change == 'bad_score': score_ids = [128]
    if change == 'bool_score': score_ids = [True]
    if change == 'training': model.transformer.h[1].train()
    if change == 'non_gpt2': model = tiny_model('opt', 60912)
    if change == 'non_eager': model.config._attn_implementation = 'sdpa'
    if change == 'pruned': model.prune_heads({1: [0]})
    if change == 'module_geometry': model.transformer.h[1].attn.num_heads = 2
    visits = []
    before = hook_counts(model)
    with ExitStack() as hooks:
        for module in model.modules():
            hooks.callback(module.register_forward_pre_hook(lambda *_: visits.append(1)).remove)
        with pytest.raises(ValueError):
            fused_probe.fused(model, clean, corrupt, patches, score_ids)
    assert visits == []
    assert hook_counts(model) == before


def test_exception_unwinds_only_own_hooks_and_model_is_reusable(monkeypatch):
    model, clean, corrupt, patches, score_ids = fixture()
    before = hook_counts(model)
    seen = []
    observer = model.transformer.h[0].attn.c_attn.register_forward_pre_hook(lambda *_: seen.append(1))
    with monkeypatch.context() as patch:
        def fail(*_args, **_kwargs):
            raise RuntimeError('injected second-layer failure')
        patch.setattr(model.transformer.h[1].attn.c_proj, 'forward', fail)
        with pytest.raises(RuntimeError, match='injected second-layer failure'):
            fused_probe.fused(model, clean, corrupt, patches, score_ids)
    assert seen == [1]
    observer.remove()
    assert hook_counts(model) == before
    expected, _ = serial_reference(model, clean, corrupt, patches, score_ids)
    assert_scores(fused_probe.fused(model, clean, corrupt, patches, score_ids), expected)


def mutant(before, after):
    """Apply one explicit in-memory source mutant; the real helper is untouched."""
    path = Path(fused_probe.__file__)
    source = path.read_text()
    assert source.count(before) == 1, 'mutation must change exactly one live source site'
    module = types.ModuleType('fused_probe_mutant')
    exec(compile(source.replace(before, after), str(path) + ':mutant', 'exec'), module.__dict__)
    return module.fused


@pytest.mark.parametrize('before,after', [
    ('recipient = incoming[1:2]', 'recipient = incoming[0:1]'),
    ('torch.cat((clean_ids, corrupt_ids), dim=0)', 'torch.cat((corrupt_ids, clean_ids), dim=0)'),
    ('value[positions[index], -1, selection]', 'value[1, -1, selection]'),
    ('ordered = [positions[index] for index in range(len(sites))]',
     'ordered = list(range(2, 2 + len(sites)))'),
    ('args[0][0, -1, selection]', 'args[0][1, -1, selection]'),
])
def test_semantic_mutations_are_rejected_by_serial_oracle(before, after):
    model, clean, corrupt, patches, score_ids = fixture()
    expected, _ = serial_reference(model, clean, corrupt, patches, score_ids)
    actual = mutant(before, after)(model, clean, corrupt, patches, score_ids)
    with pytest.raises(AssertionError):
        assert_scores(actual, expected)


def test_missing_hook_cleanup_mutation_is_rejected():
    model, clean, corrupt, patches, score_ids = fixture()
    before = hook_counts(model)
    mutant('hooks.callback(handle.remove)', 'pass  # injected cleanup omission')(
        model, clean, corrupt, patches, score_ids)
    assert hook_counts(model) != before


def test_base_row_observer_discriminates_intervening_on_recipient_base():
    model, clean, corrupt, patches, score_ids = fixture()
    _, expected = serial_reference(model, clean, corrupt, patches, score_ids)
    observed = {}
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            def record(_module, args, layer=layer):
                observed[layer] = args[0][1:2].detach().clone()
            hooks.callback(block.attn.c_attn.register_forward_pre_hook(record).remove)
        mutant('value[positions[index], -1, selection]', 'value[1, -1, selection]')(
            model, clean, corrupt, patches, score_ids)
    assert any(not torch.allclose(observed[layer], expected['corrupt'][layer], rtol=0, atol=1e-6)
               for layer in (1, 2))
