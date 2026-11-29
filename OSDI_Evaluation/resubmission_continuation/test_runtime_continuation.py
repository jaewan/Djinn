"""R9-2 real store + runtime suffix; reference never imports this implementation."""
import copy
from contextlib import ExitStack, contextmanager
import threading
from types import SimpleNamespace

import pytest
import torch

from fixtures import tiny_model
from reference import full_reference
from djinn.server.continuation_contract import SCHEMA, ContinuationError, validate_request
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore, StateNotFound, StateVersionConflict


@pytest.fixture(autouse=True)
def isolate_torch():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def setup(kind='llama'):
    model = tiny_model(kind, 7)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    inputs = {'input_ids': torch.tensor([[1, 4, 9, 2, 8, 3, 10]])}
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    if kind != 'opt':
        inputs['position_ids'] = torch.arange(7).unsqueeze(0) + 3
    return model, store, executor, inputs


def call(executor, model, inputs=None, owner='A', fingerprint='revision-1', **request):
    return executor.execute(model, inputs or {}, owner=owner, fingerprint=fingerprint,
                            request={'schema': SCHEMA, **request})


def capture(executor, model, inputs, cut=0, role='recipient', **extra):
    return call(executor, model, inputs, op='capture', cut=cut, role=role, **extra)


def state(store):
    return {key: (entry.device_tensor if entry.device_tensor is not None else entry.host_tensor).clone()
            for key, entry in store._entries.items()}


def assert_state_equal(store, before):
    after = state(store)
    assert set(after) == set(before)
    assert all(torch.equal(after[k], before[k]) for k in before)


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
@pytest.mark.parametrize('cut', [0, 1, 2])
def test_real_runtime_matches_full_reference_reuses_original_and_skips_prefix(kind, cut):
    model, store, executor, inputs = setup(kind)
    ids = inputs['input_ids']
    extra = {k: v for k, v in inputs.items() if k != 'input_ids'}
    donor_inputs = {**inputs, 'input_ids': ids.clone()}
    donor_inputs['input_ids'][0, 3] = 6
    _, donor_hidden = full_reference(model, donor_inputs['input_ids'], cut, inputs=extra)
    original, recipient = capture(executor, model, inputs, cut)
    _, donor = capture(executor, model, donor_inputs, cut, role='donor')
    assert donor['tensor_bytes'] == donor_hidden[:, -1:, :].numel() * donor_hidden.element_size()
    before = state(store)
    # B goes through this same implementation/model, without A's handle.
    b, _ = call(executor, model, donor_inputs, owner='B', op='forward')
    torch.testing.assert_close(b['logits'], model(**donor_inputs, use_cache=False).logits)
    store.park_session('A')
    assert_state_equal(store, before)
    for update in ['identity', 'donor_all_channels', 'donor_first_half_channels', 'identity']:
        expected, _ = full_reference(model, ids, cut, inputs=extra,
                                     update=update, donor=donor_hidden[:, -1:, :])
        visits = []
        blocks = (model.transformer.h if kind == 'gpt2' else
                  model.model.layers if kind == 'llama' else model.model.decoder.layers)
        with ExitStack() as hooks:
            for index, block in enumerate(blocks):
                hooks.callback(block.register_forward_pre_hook(lambda _m, _a, i=index: visits.append(i)).remove)
            actual, meta = call(executor, model, op='resume', handle=recipient['handle'], update=update,
                                **({'donor': donor['handle']} if update != 'identity' else {}))
        torch.testing.assert_close(actual['logits'], expected, atol=1e-6, rtol=1e-5)
        assert visits == list(range(cut + 1, 3))
        assert meta['immutable']
        assert_state_equal(store, before)
    assert executor.release_session_metadata('A') == 2
    store.release_session('A')
    assert not executor._records and not store._entries
    with pytest.raises(ContinuationError, match='missing/released'):
        call(executor, model, op='resume', handle=recipient['handle'], update='identity')


@pytest.mark.parametrize('mutation', ['owner', 'fingerprint', 'model_object', 'config', 'schema', 'role', 'cut', 'backing', 'version', 'input'])
def test_fail_closed_before_any_suffix_block(mutation):
    model, store, executor, inputs = setup()
    _, recipient = capture(executor, model, inputs)
    _, donor = capture(executor, model, inputs, role='donor', cut=1)
    request = dict(op='resume', handle=recipient['handle'], update='identity')
    extra = {}
    if mutation == 'owner': extra['owner'] = 'B'
    if mutation == 'fingerprint': extra['fingerprint'] = 'other-revision'
    if mutation == 'model_object': model = tiny_model('llama', 7)
    if mutation == 'config': model.config.rope_theta *= 2
    if mutation == 'schema': request['handle'] = {'schema': 'bogus', 'id': recipient['handle']['id']}
    if mutation == 'role': request['handle'] = donor['handle']
    if mutation == 'cut': request.update(update='donor_all_channels', donor=donor['handle'])
    entry = next(iter(store._entries.values()))
    if mutation == 'backing': store.release(state_id=entry.state_id, session_id='A')
    if mutation == 'version': store.persist(state_id=entry.state_id, session_id='A', tensor=entry.device_tensor)
    if mutation == 'input': extra['inputs'] = inputs
    visits = []
    with ExitStack() as hooks:
        for block in model.model.layers:
            hooks.callback(block.register_forward_pre_hook(lambda *_: visits.append(1)).remove)
        with pytest.raises((ContinuationError, StateNotFound, StateVersionConflict)):
            call(executor, model, **request, **extra)
    assert visits == []


@pytest.mark.parametrize('failure', ['persist', 'context', 'forward'])
def test_partial_capture_unwinds_backing_and_hooks(monkeypatch, failure):
    model, store, executor, inputs = setup()
    _, good = capture(executor, model, inputs)
    before = state(store)
    original = store.persist
    count = 0
    def fail_persist(**kwargs):
        nonlocal count
        count += 1
        if count == 2: raise RuntimeError('injected copy failure')
        return original(**kwargs)
    def fail_forward(*_): raise RuntimeError('injected forward failure')
    with monkeypatch.context() as patch, ExitStack() as hooks:
        if failure == 'persist': patch.setattr(store, 'persist', fail_persist)
        elif failure == 'forward': hooks.callback(model.model.layers[2].register_forward_pre_hook(fail_forward).remove)
        else:
            def bad_context(_m, args, kwargs):
                return args, {**kwargs, 'use_cache': True}
            hooks.callback(model.model.layers[1].register_forward_pre_hook(bad_context, with_kwargs=True).remove)
        with pytest.raises((RuntimeError, ContinuationError)):
            capture(executor, model, inputs)
    assert len(executor._records) == 1
    assert_state_equal(store, before)
    assert all(not b._forward_hooks and not b._forward_pre_hooks for b in model.model.layers)
    call(executor, model, op='resume', handle=good['handle'], update='identity')


def test_failed_patched_resume_preserves_original_and_releases_borrows():
    model, store, executor, inputs = setup()
    _, recipient = capture(executor, model, inputs)
    donor_inputs = {**inputs, 'input_ids': inputs['input_ids'].clone()}
    donor_inputs['input_ids'][0, 3] = 6
    _, donor = capture(executor, model, donor_inputs, role='donor')
    before = state(store)
    def fail(*_): raise RuntimeError('injected suffix failure')
    hook = model.model.layers[1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected suffix'):
            call(executor, model, op='resume', handle=recipient['handle'], update='donor_all_channels', donor=donor['handle'])
    finally:
        hook.remove()
    assert_state_equal(store, before)
    assert all(e.active_borrows == 0 for e in store._entries.values())
    call(executor, model, op='resume', handle=recipient['handle'], update='identity')


def test_close_one_owner_twice_preserves_colleague_checkpoint_and_model():
    model, store, executor, inputs = setup()
    capture(executor, model, inputs)
    initial, colleague = capture(executor, model, inputs, owner='B')
    for _ in range(2):
        executor.release_session_metadata('A')
        store.release_session('A')
    assert len(executor._records) == 1 and all(e.session_id == 'B' for e in store._entries.values())
    resumed, _ = call(executor, model, owner='B', op='resume', handle=colleague['handle'], update='identity')
    torch.testing.assert_close(resumed['logits'], initial['logits'], atol=1e-6, rtol=1e-5)


def test_working_copy_refusal_prices_actual_members_and_unwinds_borrows(monkeypatch):
    import djinn.server.gpu_reservation as admission
    model, store, executor, inputs = setup()
    _, recipient = capture(executor, model, inputs)
    before = state(store)
    expected_bytes = sum(t.numel() * t.element_size() for t in before.values())
    @contextmanager
    def refuse(device, nbytes, *, phase):
        assert phase == 'continuation_working_copy' and nbytes == expected_bytes
        raise RuntimeError('working copy denied')
        yield
    with monkeypatch.context() as patch:
        patch.setattr(admission, 'device_allocation_preflight', refuse)
        with pytest.raises(RuntimeError, match='working copy denied'):
            call(executor, model, op='resume', handle=recipient['handle'], update='identity')
    assert_state_equal(store, before)
    assert all(e.active_borrows == 0 for e in store._entries.values())
    call(executor, model, op='resume', handle=recipient['handle'], update='identity')


@pytest.mark.parametrize('mutation', ['padding', 'batch', 'cache', 'backend', 'training', 'streaming', 'cut_bool', 'unknown'])
def test_unsupported_requests_do_not_publish(mutation):
    model, store, executor, inputs = setup()
    request = dict(op='capture', cut=0, role='recipient')
    if mutation == 'padding': inputs['attention_mask'][0, 0] = 0
    if mutation == 'batch': inputs = {k: v.repeat(2, 1) for k, v in inputs.items()}
    if mutation == 'cache': inputs['past_key_values'] = ()
    if mutation == 'backend': model.config._attn_implementation = 'sdpa'
    if mutation == 'training': model.train()
    if mutation == 'streaming': model._djinn_ring_streaming = object()
    if mutation == 'cut_bool': request['cut'] = True
    if mutation == 'unknown': request['surprise'] = 1
    with pytest.raises(ContinuationError): call(executor, model, inputs, **request)
    assert not store._entries and not executor._records


def test_both_allowlists_and_wire_response_keep_handle_only_metadata():
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Wire
    from djinn.server.server import DjinnServer
    server = object.__new__(DjinnServer)
    request = {'schema': SCHEMA, 'op': 'resume', 'handle': {'schema': SCHEMA, 'id': 'id'}, 'update': 'identity'}
    raw = Wire.serialize_execute_request('fingerprint', {}, extra_metadata={'session_id': 'A', 'continuation': request})
    _fp, inputs, _profile, extras = Wire.deserialize_execute_request(raw)
    normalized = {}
    server._attach_stage_metadata(normalized, extras)
    assert inputs == {} and normalized['_continuation'] == request and normalized['_session_id'] == 'A'
    payload = Wire.serialize_execute_response(torch.ones(1, 2, 3), metrics={'continuation': request})
    result = Wire.deserialize_execute_response(payload)
    assert result[1]['continuation'] == request


def test_loader_attention_is_explicit_and_default_unchanged(monkeypatch):
    import transformers
    from djinn.server.server import DjinnServer, ServerConfig
    server = object.__new__(DjinnServer)
    received = []
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', lambda *a, **k: SimpleNamespace(model_type='gpt2'))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained',
                        lambda *a, **k: received.append(k) or tiny_model('gpt2', 7))
    server.config = ServerConfig(registration_attention_implementation='eager')
    server._load_registration_model_sync('gpt2', revision='pinned')
    assert received[-1]['attn_implementation'] == 'eager' and received[-1]['revision'] == 'pinned'
    server.config = ServerConfig()
    server._load_registration_model_sync('gpt2', revision='pinned')
    assert 'attn_implementation' not in received[-1]


def test_hybrid_executor_calls_real_continuation_and_unwinds_failed_materialization(monkeypatch):
    import asyncio
    import djinn.server.continuation_executor as module
    from djinn.server.hybrid_executor import HybridExecutor
    model, store, executor, inputs = setup()
    hybrid = object.__new__(HybridExecutor)
    hybrid.stream_compute = None
    hybrid.meta_simulator = None
    hybrid.phase_executor = None
    stats = dict(vmu_total_allocated_mb=0, vmu_total_capacity_mb=1, vmu_utilization_percent=0,
                 persistent_allocated_mb=0, persistent_allocated_bytes=0)
    hybrid.vmu = SimpleNamespace(device=torch.device('cpu'), lock=threading.RLock(),
                                 reset_stack=lambda: None, get_stats=lambda: stats)
    monkeypatch.setattr(module, 'get_continuation_executor', lambda: executor)
    monkeypatch.setattr(hybrid, '_ensure_model_on_gpu', lambda model: model)
    def run(values):
        return asyncio.run(hybrid.execute_with_lazy_outputs(model, values, session_id='A', return_lazy=False))
    values = {**inputs, '_continuation': {'schema': SCHEMA, 'op': 'capture', 'cut': 0, 'role': 'recipient'},
              '_continuation_fingerprint': 'fp'}
    output, metrics = run(values)
    before = state(store)
    resumed, meta = run({'_continuation': {'schema': SCHEMA, 'op': 'resume', 'handle': metrics.continuation['handle'], 'update': 'identity'},
                         '_continuation_fingerprint': 'fp'})
    torch.testing.assert_close(resumed['logits'], output['logits'], atol=1e-6, rtol=1e-5)
    def fail(_): raise RuntimeError('materialization failure')
    monkeypatch.setattr(hybrid, '_materialize_to_cpu', fail)
    with pytest.raises(RuntimeError, match='materialization failure'): run(values)
    assert_state_equal(store, before)
    assert len(executor._records) == 1
