"""Capture must not retain temporary source tensors until cyclic GC runs."""
import gc
import os
import weakref

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from djinn.server.continuation_contract import SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('fail_forward', [False, True])
@pytest.mark.parametrize('role', ['recipient', 'donor'])
def test_capture_releases_originals_without_cyclic_gc(device, fail_forward, role, monkeypatch):
    if device.startswith('cuda') and os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda':
        pytest.skip('explicit GPU lifetime gate')
    config=LlamaConfig(vocab_size=32,hidden_size=32,intermediate_size=64,
        num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2)
    config._attn_implementation='eager'
    model=LlamaForCausalLM(config).eval().to(device)
    store=PersistentStateStore(device=device,host_capacity_bytes=1024**2)
    executor=ContinuationExecutor(store)
    seen=[]
    persist=store.persist
    def observed(**kwargs):
        seen.append(weakref.ref(kwargs['tensor']))
        return persist(**kwargs)
    monkeypatch.setattr(store,'persist',observed)
    hook=None
    if fail_forward:
        def fail(*_args):raise RuntimeError('injected suffix failure')
        hook=model.model.layers[2].register_forward_pre_hook(fail)
    enabled=gc.isenabled()
    gc.disable()
    try:
        try:
            with torch.no_grad():
                result,metadata=executor.execute(model,{'input_ids':torch.tensor([[1,4,9,2]],device=device)},
                    owner='source-lifetime',fingerprint='tiny-llama',
                    request={'schema':SCHEMA,'op':'capture','cut':0,'role':role})
            assert not fail_forward
            del result,metadata
        except RuntimeError as exc:
            assert fail_forward and str(exc)=='injected suffix failure'
        executor.release_session_metadata('source-lifetime')
        store.release_session('source-lifetime')
        if device.startswith('cuda'):torch.cuda.synchronize()
        assert seen, 'must exercise actual tensor capture'
        assert all(ref() is None for ref in seen), 'capture sources remain alive until cyclic GC'
    finally:
        if hook is not None:hook.remove()
        executor.release_session_metadata('source-lifetime')
        store.release_session('source-lifetime')
        if enabled:gc.enable()
        gc.collect()
