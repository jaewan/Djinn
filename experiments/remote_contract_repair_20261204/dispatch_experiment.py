"""Replay independently timed development offers with serial or concurrent sends.

All detailed client records are held until an episode has drained. Worker and
client monotonic clocks remain in their own domains; only intervals measured
on the same host are subtracted by the scorer.
"""
import asyncio
from collections import Counter, deque
import json
from pathlib import Path
import sys
import time

import torch

from quality_client import DATA, DOC, due
from wire import call, call_answer, close, emit, rpc, step_client
from djinn.wire.transport.protocol import MessageType

PROTOCOL = None
NATIVE_EPOCH = None
USE_OFFER_DEADLINES = False
CHOICES = DATA['choice_ids']


class Reader:
    def __init__(self, arm, sid, doc, question):
        self.arm, self.sid, self.doc, self.question = arm, sid, doc, question
        self.client = None
        self.opened = False
        self.deadline_ms = None
        self.deadline_at = None

    async def prepare(self):
        if self.arm == 'djinn':
            self.client = await step_client(self.sid)

    async def request(self, op):
        row = DOC[self.doc]
        if self.arm == 'djinn':
            if op == 'open':
                result, metrics = await self.client.execute(
                    'llama3-8b', {'input_ids': torch.tensor([row['ids']])},
                    phase='prefill', options={'logits_reduction': 'last_token'}, version_only=True,
                    deadline_ms=self.deadline_ms)
                assert result is None and metrics['model_step_receipt'] == 'version_only'
                assert self.client.version == 1 and metrics['model_step']['version'] == 1
                answer = {'version': 1, 'worker_epoch': metrics['model_step']['worker_epoch'],
                          'hit': bool(metrics.get('public_prefix_hit'))}
            elif op == 'answer':
                token, metrics = await self.client.read_choice(
                    'llama3-8b', 1, row['questions'][self.question]['suffix'], CHOICES,
                    deadline_ms=self.deadline_ms)
                assert metrics['kv_read'] == {'worker_epoch': self.client.worker_epoch, 'version': 1}
                answer = {'version': 1, 'worker_epoch': metrics['kv_read']['worker_epoch'],
                          'token': token, 'letter': 'ABCD'[CHOICES.index(token)]}
            else:
                result = await close(self.sid)
                assert result.get('status') == 'success', result
                return {'closed': True}
            trace = metrics.get('step_admission') or {}
            timing = metrics.get('worker_timing') or {}
            answer['worker_timing'] = {
                'ingress': timing.get('ingress'),
                'gpu_start': trace.get('executor_enter'),
                'gpu_complete': trace.get('device_complete') or trace.get('executor_return'),
                'terminal': timing.get('terminal'),
                'gpu_stream_ms': (metrics.get('timing_breakdown_ms') or {}).get('compute_stream_span'),
            }
            answer['client_send'] = self.client.coordinator.last_send
            answer['wire_bytes'] = self.client.coordinator.response_bytes
            answer['handoff_granted'] = bool(trace.get('handoff_granted'))
            answer['memory_peak_mb'] = metrics.get('memory_peak_mb')
            return answer

        if op == 'open':
            packet = {'op': op, 'sid': self.sid, 'doc': self.doc, 'q': self.question,
                      'ids': row['ids'], 'worker_epoch': NATIVE_EPOCH,
                      **({'deadline_ms': self.deadline_ms} if self.deadline_ms is not None else {})}
            sent = time.monotonic()
            result = await asyncio.to_thread(call, packet)
            assert result['version'] == 1 and result['model_step_receipt'] == 'version_only'
            assert result['worker_epoch'] == NATIVE_EPOCH
            return dict(result, client_send=sent)
        if op == 'answer':
            packet = {'op': op, 'sid': self.sid, 'doc': self.doc, 'q': self.question,
                      'suffix': row['questions'][self.question]['suffix'], 'binary': True,
                      'compact': True, 'commit': False, 'worker_epoch': NATIVE_EPOCH,
                      'expected_version': 1,
                      **({'deadline_ms': self.deadline_ms} if self.deadline_ms is not None else {})}
            sent = time.monotonic()
            output, metrics, size = await asyncio.to_thread(call_answer, packet)
            token = int(output.item())
            assert metrics['version'] == 1 and token in CHOICES
            assert metrics['worker_epoch'] == NATIVE_EPOCH
            return dict(version=1, worker_epoch=metrics['worker_epoch'], token=token,
                        letter='ABCD'[CHOICES.index(token)],
                        handoff_granted=bool(metrics.get('handoff_granted')),
                        memory_peak_mb=metrics.get('memory_peak_mb'),
                        worker_timing=metrics.get('worker_timing'), client_send=sent, wire_bytes=size)
        result = await asyncio.to_thread(call, {'op': 'close', 'sid': self.sid})
        return {'closed': True, 'remaining': result['remaining']}


class Dispatch:
    """The same 35 ms cold-open ordering; concurrent mode releases each send."""

    def __init__(self, concurrent):
        self.concurrent = concurrent
        self.queue = asyncio.Queue()
        self.residents = Counter()
        self.pending = set()
        self.worker = asyncio.create_task(self.run())

    async def submit(self, reader, op):
        future = asyncio.get_running_loop().create_future()
        queued = time.monotonic()
        await self.queue.put((reader, op, queued, future))
        return await future

    async def complete(self, item):
        reader, op, queued, future = item
        sent = time.monotonic()
        try:
            if USE_OFFER_DEADLINES and getattr(reader, 'deadline_at', None) is not None and op != 'close':
                reader.deadline_ms = max(1, int(1000 * (reader.deadline_at - sent)))
            result = await reader.request(op)
            if op == 'open':
                reader.opened = True
                self.residents[reader.doc] += 1
            elif op == 'close' and reader.opened:
                self.residents[reader.doc] -= 1
                if not self.residents[reader.doc]:
                    del self.residents[reader.doc]
            if not future.done():
                future.set_result((result, sent, queued))
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)

    async def run(self):
        backlog = deque()
        while True:
            buffered = bool(backlog)
            item = backlog.popleft() if buffered else await self.queue.get()
            reader, op, _, _ = item
            if not buffered and op == 'open' and self.residents and not self.residents[reader.doc]:
                batch = [item]
                until = time.monotonic() + 0.035
                while until > time.monotonic():
                    try:
                        batch.append(await asyncio.wait_for(self.queue.get(), until - time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                batch.sort(key=lambda row: row[1] == 'open')
                item, *rest = batch
                backlog.extend(rest)
            if self.concurrent:
                task = asyncio.create_task(self.complete(item))
                self.pending.add(task)
                task.add_done_callback(self.pending.discard)
            else:
                await self.complete(item)

    async def shutdown(self):
        self.worker.cancel()
        await asyncio.gather(self.worker, return_exceptions=True)
        if self.pending:
            await asyncio.gather(*self.pending)


async def episode(arm, entry, concurrent):
    readers = [Reader(arm, row['sid'], row['doc'], row['q']) for row in entry['offers']]
    await asyncio.gather(*(reader.prepare() for reader in readers))
    dispatch = Dispatch(concurrent)
    base = time.monotonic() + 0.15
    records = []

    async def run(row, reader):
        try:
            for op in ('open', 'answer'):
                intended = base + row[op]
                await due(intended)
                reader.deadline_at = intended + PROTOCOL['deadline'][op]
                result, sent, queued = await dispatch.submit(reader, op)
                received = time.monotonic()
                if op == 'answer':
                    qid = DOC[row['doc']]['questions'][row['q']]['id']
                    assert result['letter'] == PROTOCOL['reference'][qid], (row, result)
                records.append(dict(event='receipt', episode=entry['id'], sid=row['sid'],
                                    doc=row['doc'], op=op, intended=intended, queued=queued,
                                    dispatched=sent, received=received,
                                    deadline=PROTOCOL['deadline'][op], result=result))
        finally:
            if reader.opened:
                result, sent, queued = await dispatch.submit(reader, 'close')
                records.append(dict(event='close', episode=entry['id'], sid=row['sid'],
                                    queued=queued, dispatched=sent, received=time.monotonic(), result=result))

    tasks = [asyncio.create_task(run(row, reader)) for row, reader in zip(entry['offers'], readers)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        await dispatch.shutdown()
        for row in records:
            emit(**row)
    emit('drain', episode=entry['id'], started=base)
    if arm != 'djinn':
        await asyncio.to_thread(call, {'op': 'reset'})
    else:
        await rpc(MessageType.RESOURCE_REPORT, {'flush_dispatch_trace': True})


async def main(args):
    global PROTOCOL, NATIVE_EPOCH
    PROTOCOL = json.loads(Path('inputs/quality-power-protocol.json').read_text())
    _, arm, _, variant = args
    if variant not in ('serial', 'concurrent'):
        raise ValueError('dispatch variant must be serial or concurrent')
    first = next(iter(DOC))
    warm = Reader(arm, 'dispatch-warm', first, 0)
    await warm.prepare()
    if arm == 'djinn':
        original = warm.client.coordinator._send_tcp_request
        sent = []

        async def lose_first(address, op, payload, **kwargs):
            sent.append(payload)
            result = await original(address, op, payload, **kwargs)
            if len(sent) == 1:
                raise ConnectionResetError('injected lost committed-open reply')
            return result

        warm.client.coordinator._send_tcp_request = lose_first
        try:
            await warm.request('open')
            raise AssertionError('lost open reply was not injected')
        except ConnectionResetError:
            result, metrics = await warm.client.retry()
        assert result is None and metrics['model_step']['version'] == 1 and sent[0] == sent[1]
        warm.client.coordinator._send_tcp_request = original
    else:
        capabilities = await asyncio.to_thread(call, {'op': 'capabilities'})
        assert capabilities['committed_open_receipt'] == 'djinn.model-step-version-only/1'
        NATIVE_EPOCH = capabilities['worker_epoch']
        first_reply = await warm.request('open')
        replay = await warm.request('open')
        assert (replay['version'], replay['hit']) == (first_reply['version'], first_reply['hit'])
    emit('open_replay_verified', arm=arm)
    warm.opened = True
    await warm.request('answer')
    await warm.request('close')
    if arm != 'djinn':
        await asyncio.to_thread(call, {'op': 'reset'})
    for entry in PROTOCOL['episodes']:
        await episode(arm, entry, variant == 'concurrent')


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1:]))
