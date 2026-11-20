"""Bounded real-GPU integration of retained activation lifetime and residency.

No model downloads. Complements KV wire and owner-start controls; not a
large-model performance or general-transparency qualification.
"""
import pytest
import torch

from djinn.server.continuation_contract import SCHEMA, ContinuationError
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA lifecycle gate')
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_activation_capture_park_resume_preserves_native_result_and_releases(dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(271)
        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=64)
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).eval().to(device='cuda:0', dtype=dtype)
    store = PersistentStateStore(device='cuda:0', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    inputs = {'input_ids': torch.tensor([[1, 4, 9, 2, 8]], device='cuda:0')}
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    inputs['position_ids'] = torch.arange(5, device='cuda:0').unsqueeze(0) + 2
    owner = 'activation-gpu'
    try:
        with torch.no_grad():
            expected = model(**inputs, use_cache=False).logits.cpu()
            captured, meta = executor.execute(model, inputs, owner=owner,
                fingerprint='tiny-llama', request={'schema': SCHEMA,
                    'op': 'capture', 'cut': 0, 'role': 'recipient'})
            torch.testing.assert_close(captured.logits.cpu(), expected)
            assert store._entries
            versions = {key: entry.version for key, entry in store._entries.items()}
            store.park_session(owner)
            assert all(entry.device_tensor is None and entry.host_tensor is not None
                       for entry in store._entries.values())
            resumed, _ = executor.execute(model, {}, owner=owner,
                fingerprint='tiny-llama', request={'schema': SCHEMA,
                    'op': 'resume', 'handle': meta['handle'], 'update': 'identity'})
            torch.testing.assert_close(resumed['logits'].cpu(), expected)
            assert {key: entry.version for key, entry in store._entries.items()} == versions
            assert all(entry.active_borrows == 0 for entry in store._entries.values())
        executor.release_session_metadata(owner)
        store.release_session(owner)
        assert not store._entries and not executor._records
        assert store._host_reserved_bytes == 0
        with pytest.raises(ContinuationError, match='missing/released'):
            executor.execute(model, {}, owner=owner, fingerprint='tiny-llama',
                request={'schema': SCHEMA, 'op': 'resume', 'handle': meta['handle'],
                         'update': 'identity'})
    finally:
        executor.release_session_metadata(owner)
        store.release_session(owner)
        torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA completion gate')
def test_completion_receipt_refuses_unrecorded_and_outstanding_device_work():
    from djinn.server.state_publication import StateCompletion, StatePublicationConflict

    event = torch.cuda.Event()
    with pytest.raises(ValueError, match='unrecorded'):
        StateCompletion.from_event(event, 'cuda:0')
    stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        event.record(stream)
    try:
        assert not event.query(), 'control must demonstrate actual outstanding CUDA work'
        with pytest.raises(StatePublicationConflict, match='not completed'):
            StateCompletion.from_event(event, 'cuda:0')
    finally:
        event.synchronize()
    proof = StateCompletion.from_event(event, 'cuda')
    assert proof.device == torch.device('cuda:0')
    proof.check()
