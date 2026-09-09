"""CPU-only R9-1 contract and reducer controls; no global runtime monkeypatches."""
import copy
import json
import pytest
import torch

from baseline import RetainedWorker, tree_copy
from fixtures import tiny_model
from qualify import acquire_case, observed_call
from reduce import equal_tree, reduce_case, reduce_wire_case, UPDATES
from reference import full_reference


@pytest.fixture(autouse=True)
def isolate_torch(monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    def no_cuda_seed(*_args, **_kwargs):
        pytest.fail('CPU packet attempted to reseed CUDA')
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', no_cuda_seed)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(old_threads)


def setup(architecture='llama'):
    model = tiny_model(architecture, 7)
    worker = RetainedWorker(model, architecture)
    ids = torch.tensor([[1, 4, 9, 2, 8, 3, 10]])
    donor = torch.tensor([[1, 4, 9, 6, 8, 3, 10]])
    extra = {'attention_mask': torch.ones_like(ids)}
    if architecture != 'opt':
        extra['position_ids'] = torch.arange(ids.shape[1]).unsqueeze(0) + 3
    return model, worker, ids, donor, extra


@pytest.mark.parametrize('architecture', ['gpt2', 'llama', 'opt'])
@pytest.mark.parametrize('cut', [0, 1, 2])
def test_reusable_suffix_matches_independent_full_forward(architecture, cut):
    model, worker, ids, donor, extra = setup(architecture)
    row, payload = acquire_case(model, worker, architecture=architecture, case_id=7, cut=cut,
                                recipient=ids, donor_ids=donor, extra=extra)
    checks = reduce_case(row, payload, cut=cut, length=7, layers=3, vocab=128,
                         tolerance={'atol': 1e-6, 'rtol': 1e-5})
    assert all(checks.values()), checks
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation', ['output', 'empty_output', 'missing_update', 'full_forward',
    'consumed_original', 'close_error', 'foreign_allowed', 'lost_mask', 'wrong_cut'])
def test_reducer_rejects_named_mutation(mutation):
    model, worker, ids, donor, extra = setup()
    row, p = acquire_case(model, worker, architecture='llama', case_id=7, cut=0,
                          recipient=ids, donor_ids=donor, extra=extra)
    if mutation == 'output':
        p['actual']['donor_all_channels'].add_(1)
    elif mutation == 'empty_output':
        p['actual']['donor_all_channels'] = torch.empty(0)
    elif mutation == 'missing_update':
        del p['actual']['donor_first_half_channels']
    elif mutation == 'full_forward':
        row['visits']['donor_all_channels'] = [0, 1, 2]
    elif mutation == 'consumed_original':
        p['state_after']['donor_all_channels']['hidden'].add_(1)
    elif mutation == 'close_error':
        row['closed']['checkpoints'] = 1
    elif mutation == 'foreign_allowed':
        row['foreign_error_type'] = None
    elif mutation == 'lost_mask':
        del p['state_after']['identity']['context'][1][1]['attention_mask']
    elif mutation == 'wrong_cut':
        row['visits']['identity'] = [2]
    try:
        checks = reduce_case(row, p, cut=0, length=7, layers=3, vocab=128,
                             tolerance={'atol': 1e-6, 'rtol': 1e-5})
    except KeyError:
        return  # missing mandatory field is a rejected record, not success
    assert not all(checks.values()), mutation


def test_actual_context_loss_changes_output_not_just_metadata():
    model, worker, ids, _donor, extra = setup()
    expected, _ = full_reference(model, ids, 0, inputs=extra)
    _, handle = worker.capture('A', ids, 0, **extra)
    for _args, kwargs in worker.states[handle].state['context'].values():
        kwargs['attention_mask'] = None
    assert not torch.allclose(worker.resume('A', handle), expected, atol=1e-6, rtol=1e-5)


def test_failure_after_working_patch_keeps_original_and_removes_hooks():
    model, worker, ids, donor_ids, extra = setup()
    _, donor = full_reference(model, donor_ids, 0, inputs=extra)
    _, handle = worker.capture('A', ids, 0, **extra)
    original = tree_copy(worker.states[handle].state)
    def fail(*_args):
        raise RuntimeError('injected suffix failure')
    hook = worker.blocks[1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected suffix'):
            worker.resume('A', handle, update='donor_all_channels', donor=donor[:, -1:, :])
    finally:
        hook.remove()
    assert equal_tree(original, worker.states[handle].state)
    reference, _ = full_reference(model, ids, 0, inputs=extra)
    assert torch.equal(reference, worker.resume('A', handle))


def test_capture_failure_does_not_publish_or_destroy_existing_checkpoint():
    model, worker, ids, _donor, extra = setup()
    reference, existing = worker.capture('A', ids, 0, **extra)
    counts = [(len(b._forward_hooks), len(b._forward_pre_hooks)) for b in worker.blocks]
    def fail(*_args):
        raise RuntimeError('injected later-layer failure')
    hook = worker.blocks[-1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected later'):
            worker.capture('A', ids, 0, **extra)
    finally:
        hook.remove()
    assert list(worker.states) == [existing]
    assert counts == [(len(b._forward_hooks), len(b._forward_pre_hooks)) for b in worker.blocks]
    assert torch.equal(worker.resume('A', existing), reference)


def test_two_private_owners_close_and_refusals():
    model, worker, ids, _donor, extra = setup()
    _, a = worker.capture('A', ids, 0, **extra)
    expected, b = worker.capture('B', ids, 1, **extra)
    with pytest.raises(PermissionError):
        worker.resume('B', a)
    for donor in (torch.zeros(1, 1, 63), torch.zeros(1, 1, 64, dtype=torch.float64)):
        with pytest.raises(ValueError, match='shape/dtype'):
            worker.resume('A', a, update='donor_all_channels', donor=donor)
    worker.close('A'); worker.close('A')
    with pytest.raises(KeyError):
        worker.resume('A', a)
    assert torch.equal(worker.resume('B', b), expected)
    assert len(worker.states) == 1


@pytest.mark.parametrize('field', ['use_cache', 'attention_mask', 'position_ids', 'batch', 'cut'])
def test_unsupported_arguments_refused(field):
    _model, worker, ids, _donor, extra = setup()
    cut = 0
    if field == 'batch':
        ids = ids.repeat(2, 1)
    elif field == 'cut':
        cut = -1
    elif field == 'use_cache':
        extra['use_cache'] = True
    elif field == 'attention_mask':
        extra[field][:, 0] = 0
    else:
        extra[field] = extra[field].float()
    with pytest.raises(ValueError):
        worker.capture('A', ids, cut, **extra)
    assert not worker.states


def test_context_copy_retains_sharing_without_alias_to_original():
    t = torch.ones(2, 3)
    result = tree_copy({'a': t, 'b': (t,)})
    assert result['a'] is result['b'][0]
    result['a'].zero_()
    assert torch.equal(t, torch.ones(2, 3))


def test_no_production_suffix_import_in_independent_reference():
    # Boundary guard only, not a semantic correctness test; numerical tests above
    # execute real full/partial forwards and are the actual correctness evidence.
    import ast
    from pathlib import Path
    for name in ('reference.py', 'baseline.py'):
        tree = ast.parse(Path(__file__).with_name(name).read_text())
        imports = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names]
        assert not any(s.startswith('djinn') for s in imports)
    assert 'baseline' not in [n.module for n in ast.walk(ast.parse(Path(__file__).with_name('reference.py').read_text())) if isinstance(n, ast.ImportFrom)]


@pytest.mark.parametrize('mutation', ['none', 'output', 'empty', 'missing', 'full_forward', 'close', 'park_noop'])
def test_wire_reduction_ignores_producer_pass_flags(mutation):
    z = torch.zeros(1, 2, 50257, dtype=torch.float16)
    reference = {'native_initial': z, 'native_B': z, 'reference': {u: z for u in UPDATES}}
    values = {k: z.clone() for k in ('donor', 'capture', 'B') + UPDATES}
    row = {'passed': True, 'checks': {'invented': True},
           'visits': {k: list(range(10, 12) if k in UPDATES else range(12)) for k in values},
           'observations': {'parked': {'checkpoints': 1, 'host_bytes': 128, 'device_bytes': 0},
                            'closed': {'checkpoints': 0, 'host_bytes': 0, 'device_bytes': 0,
                                       'donor_entries': 0, 'donor_host_bytes': 0}}}
    if mutation == 'output':
        values['donor_all_channels'].add_(1)
    elif mutation == 'empty':
        values['donor_first_half_channels'] = torch.empty(0)
    elif mutation == 'missing':
        del values['B']
    elif mutation == 'full_forward':
        row['visits']['identity'] = list(range(12))
    elif mutation == 'close':
        row['observations']['closed']['donor_entries'] = 1
    elif mutation == 'park_noop':
        row['observations']['parked']['device_bytes'] = 128
    try:
        checks = reduce_wire_case(row, values, reference, cut=9, length=2)
    except KeyError:
        assert mutation == 'missing'
        return
    assert all(checks.values()) == (mutation == 'none')
