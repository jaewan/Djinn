import asyncio
import json
import pytest
from OSDI_Evaluation.resubmission_replay.dormancy.resident_profile import Observer


def test_observer_preserves_results_nested_spans_and_bounded_storage(tmp_path):
    observer = Observer(tmp_path/'spans.json', limit=2)
    inner = observer.wrap(lambda: 17, 'inner')
    outer = observer.wrap(inner, 'outer')
    assert outer() == 17
    assert outer() == 17
    assert len(observer.rows) == 2 and observer.dropped == 2
    assert observer.rows[1]['parent'] == observer.rows[0]['id']
    assert all(r['end_ns'] >= r['start_ns'] for r in observer.rows)
    observer.dump()
    assert json.loads((tmp_path/'spans.json').read_text())['dropped'] == 2


def test_cancellation_restores_context_and_closes_span(tmp_path):
    observer = Observer(tmp_path/'spans.json')
    async def run():
        entered = asyncio.Event()
        async def wait():
            entered.set()
            await asyncio.Future()
        task = asyncio.create_task(observer.wrap(wait, 'wait')())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert observer.parent.get() is None
        assert observer.rows[0]['end_ns'] is not None
    asyncio.run(run())


def test_gpu_union_does_not_double_count_nested_or_overlapping_work():
    from scripts.reduce_execution_breakdown import interval_union
    assert interval_union([(0, 10), (2, 4), (8, 12), (20, 22)]) == 14
    with pytest.raises(ValueError):
        interval_union([(2, 1)])
