"""Bounded layer cuts preserve an opener and fence the single exact reader."""
import asyncio
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from djinn.server import prefill_handoff as handoff


@pytest.mark.parametrize('group', [1, 2, 4])
def test_each_supported_cut_preserves_logits_and_every_kv_layer(group):
    torch.manual_seed(381)
    torch.set_num_threads(1)
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    config._attn_implementation = 'sdpa'
    model = LlamaForCausalLM(config).eval()
    ids = torch.randint(0, 128, (1, 17))
    cuts = []
    overlay = handoff.private_forward(model, cuts.append, group=group)
    with torch.inference_mode():
        reference = model(ids, past_key_values=DynamicCache())
        result = overlay(ids, past_key_values=DynamicCache())
    assert torch.equal(reference.logits, result.logits)
    assert all(torch.equal(a, b) for old, new in zip(reference.past_key_values, result.past_key_values)
               for a, b in zip(old, new))
    assert cuts == list(range(group, 8, group))


@pytest.mark.asyncio
async def test_refused_or_cancelled_loan_never_blocks_the_owner(monkeypatch):
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    model = LlamaForCausalLM(config).eval()
    monkeypatch.setenv('DJINN_PREFILL_HANDOFF_GROUP', '2')
    window = handoff.Window('owner', model, 'cpu', None, owner_deadline=time.monotonic() + 5)
    with window.open():
        async def reader():
            async with window.borrow('reader', time.monotonic() + 1, lambda _: False) as granted:
                return granted
        task = asyncio.create_task(reader())
        await asyncio.sleep(0)
        resumed = threading.Event()
        window._grant(2, resumed)
        assert not await task and resumed.is_set() and not window.used
        entered = asyncio.Event()
        async def cancellable():
            async with window.borrow('reader', time.monotonic() + 1, lambda _: True):
                entered.set()
                await asyncio.Event().wait()
        task = asyncio.create_task(cancellable())
        await asyncio.sleep(0)
        resumed = threading.Event()
        window._grant(4, resumed)
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert resumed.is_set() and window.used and window.finished_loan.is_set()


@pytest.mark.asyncio
async def test_tight_memory_refuses_the_loan_and_resumes_the_opener(monkeypatch):
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    window = handoff.Window('owner', LlamaForCausalLM(config).eval(), 'cpu', None)
    required, margin = 512 << 20, 1 << 30
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _device: (required + margin - 1, 2 << 30))
    with window.open():
        async def read():
            async with window.borrow('reader', time.monotonic() + 1,
                                     lambda attempt: handoff.physical_fit(0, required, margin, attempt)) as ok:
                return ok
        task = asyncio.create_task(read())
        await asyncio.sleep(0)
        resume = threading.Event()
        window._grant(4, resume)
        assert not await task and resume.is_set() and not window.used
        attempt = window.record['attempts'][0]
        assert attempt['free_bytes'] == required + margin - 1
        assert attempt['required_bytes'] == required and attempt['margin_bytes'] == margin
    assert handoff.current() is None


@pytest.mark.asyncio
async def test_unknown_borrower_completion_prevents_the_owner_from_resuming(monkeypatch):
    from djinn.server import completion_safe_launch as completion

    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    window = handoff.Window('owner', LlamaForCausalLM(config).eval(), 'cpu', None)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: SimpleNamespace(record=lambda _stream: None,
                                                                     synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: None)
    entered, release = asyncio.Event(), asyncio.Event()
    async def reader():
        async with window.borrow('reader', time.monotonic() + 1, lambda _attempt: True) as ok:
            assert ok
            entered.set()
            await release.wait()
    with window.open():
        task = asyncio.create_task(reader())
        await asyncio.sleep(0)
        owner = asyncio.create_task(asyncio.to_thread(window.checkpoint, 4))
        await asyncio.wait_for(entered.wait(), 1)
        def unknown():
            raise RuntimeError('completion is unknown')
        monkeypatch.setattr(completion, 'assert_gpu_completion_known', unknown)
        release.set()
        await task
        with pytest.raises(RuntimeError, match='completion is unknown'):
            await owner
        assert window.used and window.finished_loan.is_set()


def test_group_selection_and_opener_deadline_are_fenced(monkeypatch):
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    model = LlamaForCausalLM(config).eval()
    async def run():
        monkeypatch.setenv('DJINN_PREFILL_HANDOFF_GROUP', '3')
        with pytest.raises(ValueError, match='interval'):
            handoff.Window('owner', model, 'cpu', None)
        monkeypatch.setenv('DJINN_PREFILL_HANDOFF_GROUP', '4')
        window = handoff.Window('owner', model, 'cpu', None)
        window.record['start'] = time.monotonic() - .1
        attempt = {'candidate_layer': 4}
        assert not handoff.owner_can_yield(window, time.monotonic() + .1, attempt, .179)
        assert handoff.owner_can_yield(window, time.monotonic() + 5, attempt, .179)
    asyncio.run(run())


@pytest.mark.asyncio
async def test_reader_that_misses_loan_deadline_still_finishes_on_the_normal_queue(monkeypatch):
    from djinn.server import gpu_serialization as guard

    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(guard, '_lock', asyncio.Lock())
    monkeypatch.setattr(guard, '_owner_task', None)
    async with guard.gpu_execution_guard():
        window = handoff.Window('owner', LlamaForCausalLM(config).eval(), 'cpu', None)
        window.used = True
        async def read():
            async with guard.parked_reader_guard(window, 'reader', time.monotonic() + .01,
                                                 lambda _: False, phase='read', timeout_seconds=None,
                                                 fallback_deadline=False):
                return True
        task = asyncio.create_task(read())
        await asyncio.sleep(.03)
        assert not task.done()
    assert await task


@pytest.mark.asyncio
async def test_refused_loan_charges_its_wait_to_the_callers_queue_timeout(monkeypatch):
    from contextlib import asynccontextmanager
    from djinn.server import gpu_serialization as guard
    from djinn.server.gpu_reservation import GpuQueueRejected

    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(guard, '_lock', asyncio.Lock())
    monkeypatch.setattr(guard, '_owner_task', None)
    async with guard.gpu_execution_guard():
        owner = asyncio.current_task()

        class RefusedWindow:
            @asynccontextmanager
            async def borrow(self, *_args):
                await asyncio.sleep(.04)
                yield False

        window = RefusedWindow()
        window.owner = owner

        async def reader():
            async with guard.parked_reader_guard(window, 'reader', time.monotonic() + .2,
                                                 lambda _: False, phase='read', timeout_seconds=.06,
                                                 fallback_deadline=False):
                pytest.fail('reader exceeded its original queue timeout')

        started = time.monotonic()
        with pytest.raises(GpuQueueRejected):
            await reader()
        assert time.monotonic() - started < .5
        assert guard.gpu_guard_owned_by_current_task()
    assert not guard.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_noncandidate_exact_reader_obeys_its_queue_timeout(monkeypatch):
    from djinn.server import gpu_serialization as guard
    from djinn.server.gpu_reservation import GpuQueueRejected

    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(guard, '_lock', asyncio.Lock())
    monkeypatch.setattr(guard, '_owner_task', None)
    async with guard.gpu_execution_guard():
        window = SimpleNamespace(owner=object())
        with pytest.raises(GpuQueueRejected):
            async with guard.parked_reader_guard(window, 'reader', time.monotonic() + 1,
                                                 lambda _: False, phase='read', timeout_seconds=.02,
                                                 fallback_deadline=False):
                pytest.fail('reader entered a held guard')
        assert guard.gpu_guard_owned_by_current_task()


@pytest.mark.asyncio
async def test_native_owner_keeps_its_slot_while_a_single_reader_borrows(monkeypatch, tmp_path):
    study = Path(__file__).resolve().parents[1] / 'experiments/remote_contract_repair_20261204'
    monkeypatch.syspath_prepend(str(study))
    import native_handoff_worker as native

    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    model = LlamaForCausalLM(config).eval()
    prefix = torch.zeros(1, 2, 3, 8)
    scratch = native.ProbeKV(((prefix, prefix),), 1)
    language = SimpleNamespace(model=model, refs={'reader': 'doc'}, images={'doc': object()},
                               versions={'reader': 1}, worker_epoch='worker')
    controller = native.Controller(language, tmp_path)
    monkeypatch.setenv('DJINN_EXACT_HANDOFF_WORKSPACE_BYTES', str(512 << 20))
    monkeypatch.setattr(native, 'prepare_probe_kv', lambda *_args, **_kw: scratch)
    monkeypatch.setattr(native, 'owner_can_yield', lambda *_args: True)
    monkeypatch.setattr(native, 'physical_fit', lambda *_args: True)
    owner_entered, owner_release = asyncio.Event(), asyncio.Event()

    async def execute(request):
        if request['op'] == 'open':
            owner_entered.set()
            await owner_release.wait()
            return {'version': 1}
        return {'version': 1, 'token': 7}
    monkeypatch.setattr(controller, 'execute', execute)
    now = time.monotonic()
    owner = asyncio.create_task(controller.dispatch({'op': 'open', 'sid': 'owner', 'doc': 'new',
                                                      'ids': [1] * 1024, 'deadline_ms': 2582,
                                                      '_arrived': now}))
    await owner_entered.wait()
    reader = asyncio.create_task(controller.dispatch({'op': 'answer', 'sid': 'reader',
        'doc': 'doc', 'suffix': [2], 'compact': True, 'commit': False,
        'expected_version': 1, 'worker_epoch': 'worker', 'deadline_ms': 179,
        '_arrived': time.monotonic()}))
    while controller.window.pending is None:
        await asyncio.sleep(0)
    resume = threading.Event()
    controller.window._grant(4, resume)
    result = await reader
    assert result['handoff_granted'] and result['token'] == 7 and not owner.done()
    assert resume.is_set() and controller.window.used
    owner_release.set()
    assert (await owner)['version'] == 1
