import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.phase_spans import Spans


@pytest.mark.asyncio
async def test_async_return_and_exception_preserved():
    spans = Spans()
    async def f(self, sid, fail=False):
        if fail: raise ValueError('original')
        return 42
    wrapped = spans.wrap(f, 'test')
    assert await wrapped(None, 's') == 42
    with pytest.raises(ValueError, match='original'):
        await wrapped(None, 's', fail=True)
    assert [r['success'] for r in spans.rows] == [True, False]
    assert spans.rows[0]['returned_bytes'] == 42
    assert all(r['end_ns'] >= r['start_ns'] for r in spans.rows)


def test_sync_preserves_identity_without_retaining_result():
    spans = Spans()
    result = object()
    wrapped = spans.wrap(lambda self, sid: result, 'sync')
    assert wrapped(None, 's') is result
    assert 'result' not in spans.rows[0] and 'returned_bytes' not in spans.rows[0]


def test_capacity_refuses_before_original():
    spans = Spans()
    spans.rows = [{}] * 2048
    calls = []
    with pytest.raises(RuntimeError, match='bounded'):
        spans.wrap(lambda self: calls.append(True), 'test')(None)
    assert calls == []
