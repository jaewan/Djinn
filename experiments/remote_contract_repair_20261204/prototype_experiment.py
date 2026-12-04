"""Qualify a fixed layer interval and replay the frozen concurrent offers."""
import asyncio
import json
from pathlib import Path
import time

import dispatch_experiment as d
from djinn.wire.transport.protocol import MessageType
from wire import call, close, emit, rpc, step, step_client


async def flush(arm):
    if arm == 'djinn':
        await rpc(MessageType.RESOURCE_REPORT, {'flush_dispatch_trace': True})
    else:
        await asyncio.to_thread(call, {'op': 'reset'})


async def calibrate(arm, group):
    docs = d.DOC
    examples = sorted((len(question['suffix']), doc, q)
                      for doc, data in docs.items() for q, question in enumerate(data['questions']))
    oracle = {(row['doc'], row['q']): row['token']
              for row in json.loads(Path('inputs/isolation-scores.json').read_text())}
    # Exercise both suffix extremes as well as the longest resident prefix;
    # ProbeKV workspace depends on both the suffix and the retained context.
    longest = max(docs, key=lambda name: len(docs[name]['ids']))
    longest_case = max((item for item in examples if item[1] == longest))
    cases = list(dict.fromkeys((examples[0], examples[-1], longest_case)))
    for index, (length, doc, q) in enumerate(cases):
        cold_doc = next(name for name in docs if name != doc and
                        (index == 0 or name != next(n for n in docs if n != doc)))
        reader = d.Reader(arm, f'cal-{group}-{index}-reader', doc, q)
        opener = d.Reader(arm, f'cal-{group}-{index}-opener', cold_doc, 0)
        await asyncio.gather(reader.prepare(), opener.prepare())
        reader.deadline_ms = 2582
        await reader.request('open')
        reader.opened = True
        opener.deadline_ms = 2582
        open_start = time.monotonic()
        async def open_and_stamp():
            result = await opener.request('open')
            return result, time.monotonic()
        opening = asyncio.create_task(open_and_stamp())
        try:
            await asyncio.sleep(.25)
            reader.deadline_ms = 179
            read_start = time.monotonic()
            answer = await reader.request('answer')
            read_end = time.monotonic()
            opened, open_end = await opening
            opener.opened = True
            assert answer['token'] == oracle[doc, q] and answer['version'] == 1
            assert opened['version'] == 1 and not opened['hit']
            emit('calibration', arm=arm, group=int(group), suffix_tokens=length,
                 reader_doc=doc, prefix_tokens=len(docs[doc]['ids']), cold_doc=cold_doc, token=answer['token'],
                 reader_ms=1000 * (read_end - read_start), owner_ms=1000 * (open_end - open_start),
                 handoff_granted=answer['handoff_granted'], memory_peak_mb=answer['memory_peak_mb'],
                 reader_timing=answer.get('worker_timing'), owner_timing=opened.get('worker_timing'))
        finally:
            if not opening.done():
                await opening
                opener.opened = True
            for item in (reader, opener):
                if item.opened:
                    await item.request('close')
            await flush(arm)
    # A cold opener with a resident peer but no competing read still meets its
    # deadline and preserves the peer's exact answer.
    doc = examples[0][1]
    other = next(name for name in docs if name != doc)
    peer, owner = d.Reader(arm, f'alone-{group}-peer', doc, examples[0][2]), d.Reader(arm, f'alone-{group}-owner', other, 0)
    await asyncio.gather(peer.prepare(), owner.prepare())
    peer.deadline_ms = owner.deadline_ms = 2582
    await peer.request('open')
    start = time.monotonic()
    opened = await owner.request('open')
    owner_ms = 1000 * (time.monotonic() - start)
    peer.deadline_ms = 179
    answer = await peer.request('answer')
    assert answer['token'] == oracle[doc, examples[0][2]] and opened['version'] == 1
    await peer.request('close')
    await owner.request('close')
    await flush(arm)
    emit('owner_alone', arm=arm, group=int(group), owner_ms=owner_ms, peer_token=answer['token'])


async def writer_control(group):
    """A borrowed read must not consume another resident's real writer grant."""
    examples = sorted((len(question['suffix']), doc, q)
                      for doc, data in d.DOC.items() for q, question in enumerate(data['questions']))
    _, doc, q = examples[0]
    cold_doc = next(name for name in d.DOC if name != doc)
    suffix = d.DOC[doc]['questions'][q]['suffix']
    appended = (suffix * 256)[:256]
    oracle = {(row['doc'], row['q']): row['token']
              for row in json.loads(Path('inputs/isolation-scores.json').read_text())}
    reference = await step_client('handoff-writer-reference')
    await step(reference, d.DOC[doc]['ids'])
    expected = await step(reference, appended)
    await close(reference.session_id)

    reader = d.Reader('djinn', 'handoff-writer-reader', doc, q)
    opener = d.Reader('djinn', 'handoff-writer-opener', cold_doc, 0)
    writer = await step_client('handoff-protected-writer')
    await asyncio.gather(reader.prepare(), opener.prepare())
    reader.deadline_ms = opener.deadline_ms = 2582
    await reader.request('open')
    reader.opened = True
    await step(writer, d.DOC[doc]['ids'])
    # The writer's opening queues its renewal. Settle it at an ordinary guarded
    # boundary before capturing the grant that the handoff must preserve.
    peer = await rpc(MessageType.RESOURCE_REPORT, {'shared_state_peer': 64 << 20})
    assert peer['checksum'] == 17 * 64
    before = await rpc(MessageType.RESOURCE_REPORT, {'shared_state_observe': True})
    grant = before['owners'][writer.session_id]['grant']
    assert grant and grant[3] >= len(appended), grant
    opening = asyncio.create_task(opener.request('open'))
    try:
        await asyncio.sleep(.25)
        reader.deadline_ms = 179
        answer = await reader.request('answer')
        opened = await opening
        opener.opened = True
        assert answer['handoff_granted'] and answer['token'] == oracle[doc, q]
        assert opened['version'] == 1 and not opened['hit']
        after = await rpc(MessageType.RESOURCE_REPORT, {'shared_state_observe': True})
        assert after['owners'][writer.session_id]['grant'] == grant, (grant, after)
        actual = await step(writer, appended)
        assert actual['version'] == 2 and actual['digest'] == expected['digest']
        emit('protected_writer_control', group=int(group), grant_before=grant,
             grant_after=after['owners'][writer.session_id]['grant'], tokens=len(appended),
             version=actual['version'], digest=actual['digest'], handoff_granted=True)
    finally:
        if not opening.done():
            await opening
            opener.opened = True
        for item in (reader, opener):
            if item.opened:
                await item.request('close')
        await close(writer.session_id)
        await flush('djinn')


async def main(args):
    action, arm, _, group = args
    d.PROTOCOL = json.loads(Path('inputs/quality-power-protocol.json').read_text())
    if arm == 'hf':
        capabilities = await asyncio.to_thread(call, {'op': 'capabilities'})
        d.NATIVE_EPOCH = capabilities['worker_epoch']
        assert capabilities['committed_open_receipt'] == 'djinn.model-step-version-only/1'
    if action == 'calibration':
        await calibrate(arm, group)
    else:
        previous = d.USE_OFFER_DEADLINES
        d.USE_OFFER_DEADLINES = True
        try:
            if arm == 'djinn':
                await writer_control(group)
            await d.main(['dispatch', arm, '24', 'concurrent'])
        finally:
            d.USE_OFFER_DEADLINES = previous
