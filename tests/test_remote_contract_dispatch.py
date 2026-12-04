"""The matched dispatcher controls which calls can reach the worker."""
import asyncio
import json
from pathlib import Path

import pytest


@pytest.fixture
def dispatch_class(monkeypatch):
    study = Path(__file__).resolve().parents[1] / 'experiments/remote_contract_repair_20261204'
    monkeypatch.chdir(study)
    monkeypatch.syspath_prepend(str(study))
    from dispatch_experiment import Dispatch
    return Dispatch


@pytest.mark.asyncio
@pytest.mark.parametrize('concurrent', [False, True])
async def test_only_concurrent_submission_can_send_behind_an_active_open(dispatch_class, concurrent):
    entered, release, answer_sent = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Reader:
        opened = False
        def __init__(self, doc):
            self.doc = doc
        async def request(self, op):
            if op == 'open':
                entered.set()
                await release.wait()
            else:
                answer_sent.set()
            return {}

    dispatch = dispatch_class(concurrent)
    dispatch.residents['live'] = 1
    opening = asyncio.create_task(dispatch.submit(Reader('cold'), 'open'))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        answer = asyncio.create_task(dispatch.submit(Reader('live'), 'answer'))
        if concurrent:
            await asyncio.wait_for(answer_sent.wait(), 1)
        else:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(answer_sent.wait(), 0.05)
        release.set()
        await asyncio.gather(opening, answer)
        assert answer_sent.is_set()
    finally:
        release.set()
        await dispatch.shutdown()


@pytest.mark.asyncio
async def test_window_dispatches_an_already_offered_answer_first(dispatch_class):
    order = []
    class Reader:
        opened = False
        def __init__(self, doc):
            self.doc = doc
        async def request(self, op):
            order.append(op)
            return {}

    dispatch = dispatch_class(False)
    dispatch.residents['live'] = 1
    try:
        opening = asyncio.create_task(dispatch.submit(Reader('cold'), 'open'))
        await asyncio.sleep(0.005)
        answer = asyncio.create_task(dispatch.submit(Reader('live'), 'answer'))
        await asyncio.gather(opening, answer)
        assert order == ['answer', 'open']
    finally:
        await dispatch.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('enabled', [False, True])
async def test_offer_deadlines_are_attached_only_for_handoff_replays(monkeypatch, dispatch_class, enabled):
    import time
    import dispatch_experiment as study

    monkeypatch.setattr(study, 'USE_OFFER_DEADLINES', enabled)
    class Reader:
        opened = False
        doc = 'resident'
        deadline_at = time.monotonic() + 1
        deadline_ms = None
        async def request(self, _op):
            return {}

    reader = Reader()
    dispatch = dispatch_class(True)
    try:
        await dispatch.submit(reader, 'answer')
        if enabled:
            assert 0 < reader.deadline_ms <= 1000
        else:
            assert reader.deadline_ms is None
    finally:
        await dispatch.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('deadline', [None, 179])
async def test_native_wire_omits_an_unspecified_deadline(monkeypatch, dispatch_class, deadline):
    import dispatch_experiment as study

    packets = []
    monkeypatch.setattr(study, 'NATIVE_EPOCH', 'epoch')
    def call(packet):
        packets.append(packet)
        return {'version': 1, 'model_step_receipt': 'version_only', 'worker_epoch': 'epoch'}
    monkeypatch.setattr(study, 'call', call)
    reader = study.Reader('hf', 'reader', next(iter(study.DOC)), 0)
    reader.deadline_ms = deadline
    await reader.request('open')
    assert ('deadline_ms' in packets[0]) == (deadline is not None)
    if deadline is not None:
        assert packets[0]['deadline_ms'] == deadline


def test_native_open_replay_returns_same_receipt_without_reexecuting(monkeypatch):
    import torch

    study = Path(__file__).resolve().parents[1] / 'experiments/remote_contract_repair_20261204'
    monkeypatch.syspath_prepend(str(study))
    from native_worker import Language

    service = object.__new__(Language)
    service.data = {'documents': {'doc': {'ids': [1, 2, 3]}}}
    service.refs, service.versions, service.images = {}, {}, {}
    service.suffixes, service.image_sizes, service.open_receipts = {}, {}, {}
    service.worker_epoch = 'native-epoch'
    calls = []
    def generate(ids, *, version_only):
        calls.append((list(ids), version_only))
        return ((torch.zeros(1), torch.ones(1)),), None
    service.generate = generate
    packet = {'op': 'open', 'sid': 's', 'doc': 'doc', 'ids': [1, 2, 3]}
    first = service.one(packet)
    replay = service.one(dict(packet))
    assert first == replay and first['version'] == 1
    assert calls == [([1, 2, 3], True)] and len(service.refs) == 1
    with pytest.raises(ValueError):
        service.one(dict(packet, ids=[1, 2, 4]))
    assert service.one({'op': 'close', 'sid': 's'})['remaining'] == 0


def test_cpu_scorer_pairs_receipts_and_requires_a_worker_collision(monkeypatch, tmp_path):
    study = Path(__file__).resolve().parents[1] / 'experiments/remote_contract_repair_20261204'
    monkeypatch.syspath_prepend(str(study))
    from score import dispatch

    protocol = {'deadline': {'open': 2.5824, 'answer': .179}, 'reference': {'q': 'A'}, 'episodes': []}
    docs = {}
    events = [{'event': 'open_replay_verified'}]
    for episode in range(12):
        offers = []
        for index in range(5):
            sid, doc = f'e{episode}-r{index}', f'doc-{episode}-{index}'
            docs[doc] = {'questions': [{'id': 'q'}]}
            offers.append({'sid': sid, 'doc': doc, 'q': 0})
            for op in ('open', 'answer'):
                received = .3 if op == 'answer' and index == 0 else .1
                timing = {'ingress': 100.2, 'gpu_start': 101.01, 'gpu_complete': 101.1, 'terminal': 101.1}
                if op == 'open':
                    timing = {'ingress': 99.9, 'gpu_start': 100., 'gpu_complete': 101.,
                              'terminal': 101., 'gpu_stream_ms': 950.}
                result = {'version': 1, 'worker_epoch': 'worker', 'worker_timing': timing,
                          'client_send': 0., 'hit': index != 2}
                if op == 'answer':
                    result.update(letter='A', token=1)
                events.append(dict(event='receipt', episode=episode, sid=sid, op=op, intended=0.,
                                   queued=0., dispatched=0., received=received,
                                   deadline=protocol['deadline'][op], result=result))
            events.append(dict(event='close', episode=episode, sid=sid, queued=.4,
                               dispatched=.4, received=.41, result={'closed': True}))
        protocol['episodes'].append({'id': episode, 'offers': offers})
    (tmp_path / 'client.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events))
    scored = dispatch(tmp_path, protocol, docs)
    assert scored['joint'] == 0 and len(scored['bottlenecks']) == 12
    assert len(scored['timeline']) == 180
