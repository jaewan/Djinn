"""Issued-work failure fencing through the real executor and GPU guard.

CPU stream doubles test ordering, not device memory safety. The ordinary
generation case uses the production generation loop, not a copied loop.
"""
import asyncio
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.server import gpu_serialization as serialization
from djinn.server import hybrid_executor as module


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['forward', 'generation', 'forward_cancel',
                                    'generation_cancel', 'materialize', 'record', 'wait_cancel'])
async def test_ordinary_issued_failure_finishes_before_guard_reuse(failure, monkeypatch):
    lock = asyncio.Lock()
    monkeypatch.setattr(serialization, '_lock', lock)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    trace, pending, posthooks = [], [], []
    error = (asyncio.CancelledError('injected') if 'cancel' in failure
             else RuntimeError('injected'))

    class Stream:
        def wait_stream(self, _):
            trace.append('input_dependency')

        def synchronize(self):
            assert lock.locked(), 'drain happened after guard release'
            trace.append('stream_drain')
            pending.clear()

        def wait_event(self, _):
            trace.append('output_dependency')

    stream = Stream()

    class Event:
        def record(self, selected):
            assert selected is stream
            trace.append('record')
            if failure == 'record':
                raise error

        def synchronize(self):
            assert lock.locked(), 'event wait happened after guard release'
            trace.append('event_drain')
            pending.clear()

    @contextmanager
    def stream_scope(selected):
        assert selected is stream
        yield

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'stream', stream_scope)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(module, '_begin_cuda_allocator_window', lambda: None)
    hybrid = object.__new__(module.HybridExecutor)
    hybrid.meta_simulator = hybrid.phase_executor = None
    hybrid.stream_compute = stream
    hybrid.vmu = SimpleNamespace(lock=threading.RLock())
    monkeypatch.setattr(hybrid, '_ensure_model_on_gpu', lambda model: model)
    monkeypatch.setattr(hybrid, '_move_inputs_to_gpu', lambda values: dict(values))

    def materialize(output):
        if failure == 'materialize':
            raise error
        return output

    monkeypatch.setattr(hybrid, '_materialize_to_cpu', materialize)

    class Block(torch.nn.Module):
        def forward(self, inputs):
            assert lock.locked()
            pending.append('issued_read')
            trace.append('issued_read')
            if failure in {'forward', 'generation', 'forward_cancel', 'generation_cancel'}:
                raise error
            return inputs

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

        def generate(self, *args, **kwargs):
            raise AssertionError('production must use run_generation_loop')

        def forward(self, input_ids, **kwargs):
            return self.block(input_ids)

    model = Model()
    manager = object.__new__(RingBufferHookManager)
    manager.model_id = 'ordering-fixture'
    manager.ring_buffer = SimpleNamespace(registrations={
        manager.model_id: SimpleNamespace(blocks=[SimpleNamespace(is_resident=False)])})
    manager.streamer = SimpleNamespace(record_block_done=lambda *args: posthooks.append(args))
    post = model.block.register_forward_hook(manager._create_block_post_hook(0))
    inputs = {'input_ids': torch.tensor([[1, 2]], device='cpu')}
    if failure.startswith('generation'):
        inputs['_generation_params'] = {'max_new_tokens': 2, 'do_sample': False}
    if failure == 'wait_cancel':
        # Select cancellation at the real executor's async completion boundary.
        # It must fall back to a synchronous event wait before unwinding.
        def cancelled_wait(*args):
            raise error
        monkeypatch.setattr(asyncio.get_running_loop(), 'run_in_executor', cancelled_wait)
    try:
        with pytest.raises(type(error), match='injected') as caught:
            async with serialization.gpu_execution_guard():
                await hybrid.execute_with_lazy_outputs(model, inputs, session_id='A', return_lazy=False)
        assert caught.value is error
    finally:
        post.remove()

    if failure in {'forward', 'generation', 'forward_cancel', 'generation_cancel'}:
        assert posthooks == []  # A failing real module skips its ordinary posthook.
    else:
        assert len(posthooks) == 1
    expected = 'event_drain' if failure == 'wait_cancel' else 'stream_drain'
    assert trace.count(expected) == 1
    async with serialization.gpu_execution_guard():
        assert not pending, 'next owner acquired the guard with issued work outstanding'
    assert not lock.locked()


@pytest.mark.asyncio
async def test_pre_execution_refusal_does_not_drain_compute_stream(monkeypatch):
    """No stream was selected/used; don't broaden the fence into every error."""
    hybrid = object.__new__(module.HybridExecutor)
    hybrid.stream_compute = SimpleNamespace(synchronize=lambda: pytest.fail('unused stream drained'))
    monkeypatch.setattr(module, '_begin_cuda_allocator_window', lambda: None)
    def refuse(*args):
        raise RuntimeError('pre-execution refusal')
    monkeypatch.setattr(hybrid, '_resolve_phase', refuse)
    with pytest.raises(RuntimeError, match='pre-execution refusal'):
        await hybrid.execute_with_lazy_outputs(torch.nn.Identity(), {}, return_lazy=False)
