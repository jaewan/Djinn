"""Bounded CUDA snapshot and borrow controls; no model or external receipts."""
import os

import pytest
import torch

from djinn.server.persistent_state_store import PersistentStateStore


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda',
                       reason='explicit CUDA qualification only'),
]


@pytest.mark.parametrize('operation', ['persist', 'persist_replace', 'write', 'cas'])
@pytest.mark.parametrize('omit_join', [False, True], ids=['completed', 'missing_join_control'])
def test_snapshot_publication_completes_producer_before_cross_stream_use(monkeypatch, operation, omit_join):
    """The negative skips only the leaf join and detects unfinished prerequisites.

    No consumer reads the incomplete negative-control allocation. All streams
    are joined before its references are released.
    """
    assert torch.cuda.is_available(), 'qualification requires real CUDA'
    store = PersistentStateStore(device='cuda' if operation == 'persist' else 'cuda:0',
                                 host_capacity_bytes=4096)
    source = torch.arange(128., device=store.device)
    expected = torch.arange(128.) + 3
    if operation != 'persist':
        store.persist(state_id='x', session_id='s', tensor=torch.zeros(128))
    producer = torch.cuda.Stream(device=store.device)
    consumer = torch.cuda.Stream(device=store.device)
    prerequisite = torch.cuda.Event()
    # First-use kernel/module loading may synchronize the context. Warm these
    # exact operations before requiring an outstanding producer witness.
    source.add_(0)
    source.clone()
    torch.cuda.synchronize(store.device)
    try:
        with torch.cuda.stream(producer):
            torch.cuda._sleep(800_000_000)
            source.add_(3)
            prerequisite.record(producer)
            assert not prerequisite.query(), 'control must begin with outstanding producer work'
            with monkeypatch.context() as patch:
                if omit_join:
                    patch.setattr(torch.cuda.Stream, 'synchronize', lambda self: None)
                if operation in {'persist', 'persist_replace'}:
                    store.persist(state_id='x', session_id='s', tensor=source)
                elif operation == 'write':
                    store.write(state_id='x', session_id='s', tensor=source)
                else:
                    store.compare_and_swap_many(session_id='s', updates={'x': (0, source)})
        if omit_join:
            with pytest.raises(AssertionError, match='published before producer completed'):
                assert prerequisite.query(), 'snapshot published before producer completed'
            return
        assert prerequisite.query(), 'snapshot published before producer completed'
        with torch.cuda.stream(consumer):
            with store.borrow_for_execution(state_id='x', session_id='s') as value:
                observed = value.clone()
        assert torch.equal(observed.cpu(), expected)
        assert torch.equal(store.read(state_id='x', session_id='s'), expected)
        assert store.park_session('s')['failed_states'] == 0
        assert store.restore_session('s')['failed_states'] == 0
        assert torch.equal(store.read(state_id='x', session_id='s'), expected)
    finally:
        producer.synchronize()
        consumer.synchronize()
        store.release_session('s')
        assert not store._entries and store.stats()['host_reserved_bytes'] == 0


@pytest.mark.parametrize('retirement', ['release', 'park'])
@pytest.mark.parametrize('omit_event', [False, True], ids=['completed', 'missing_event_control'])
def test_borrow_retirement_joins_actual_nondefault_stream(monkeypatch, retirement, omit_event):
    assert torch.cuda.is_available(), 'qualification requires real CUDA'
    store = PersistentStateStore(device='cuda:0', host_capacity_bytes=4096)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.arange(128.))
    consumer = torch.cuda.Stream(device=store.device)
    completed = torch.cuda.Event()
    borrowed = None
    entry.device_tensor.clone()
    torch.cuda.synchronize(store.device)
    try:
        with monkeypatch.context() as patch:
            if omit_event:
                def finish_without_event(current, tensor):
                    current.active_borrows -= 1
                    current.borrow_condition.notify_all()
                patch.setattr(store, '_finish_borrow_locked', finish_without_event)
            with torch.cuda.stream(consumer):
                with store.borrow_for_execution(state_id='x', session_id='s') as borrowed:
                    torch.cuda._sleep(800_000_000)
                    observed = borrowed.clone()
                    completed.record(consumer)
        assert not completed.query(), 'control must demonstrate outstanding borrower work'
        assert entry.active_borrows == 0
        if retirement == 'release':
            assert store.release_session('s') == 1
        else:
            assert store.park_session('s')['failed_states'] == 0
        if omit_event:
            with pytest.raises(AssertionError, match='retired before borrower completed'):
                assert completed.query(), 'backing retired before borrower completed'
        else:
            assert completed.query(), 'backing retired before borrower completed'
            assert torch.equal(observed.cpu(), torch.arange(128.))
    finally:
        # Retain the negative's original allocation until its queued read has
        # completed; this checks ordering without deliberately freeing live data.
        consumer.synchronize()
        borrowed = None
        store.release_session('s')
        assert not store._entries and store.stats()['host_reserved_bytes'] == 0
