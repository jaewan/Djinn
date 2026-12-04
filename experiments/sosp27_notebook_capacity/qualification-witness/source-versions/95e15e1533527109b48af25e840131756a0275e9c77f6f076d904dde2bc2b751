"""Exercise shared-owner parking with real GPU state and request holds."""
import asyncio
import json
from pathlib import Path

from djinn.wire.transport.protocol import MessageType
from wire import close, emit, rpc, step, step_client

INPUT = json.loads(Path('inputs/witness.json').read_text())
CHOICES = json.loads(Path('inputs/quality-dev.json').read_text())['choice_ids']
PREFIX, PRIVATE = INPUT['prefixes']
READ = INPUT['writes'][1]
WRITER = (INPUT['writes'][3] * 256)[:256]


async def control(action, **kwargs):
    return await rpc(MessageType.RESOURCE_REPORT, {'contract_witness': {'action': action, **kwargs}})


async def reference(sid, prefix, suffix):
    client = await step_client(sid)
    await step(client, prefix)
    result = await step(client, suffix, CHOICES)
    await close(sid)
    return result


async def main(_args):
    read_ref = await reference('witness-ref-read', PREFIX, READ)
    writer_ref = await reference('witness-ref-writer', PRIVATE, WRITER)

    alice, bob, writer = [await step_client('active-' + role) for role in ('alice', 'bob', 'writer')]
    try:
        await step(alice, PREFIX)
        assert (await step(bob, PREFIX))['hit']
        await step(writer, PRIVATE)
        await control('arm', sessions=[alice.session_id, writer.session_id])
        read_task = asyncio.create_task(alice.read_choice('llama3-8b', 1, READ, CHOICES))
        writer_task = asyncio.create_task(step(writer, WRITER))
        try:
            await control('wait')
            observation = await control('pressure', members=[alice.session_id, bob.session_id],
                                        protected=[writer.session_id], require_entrant=False)
            assert any(row['event'] == 'skip_shared' and alice.session_id in row['ineligible']
                       for row in observation['decisions']), observation
            assert observation['peer']['bytes'] == 64 << 20
            assert observation['grants'][writer.session_id] is not None
            assert observation['grants'] == observation['grants_after']
            emit('active_skip', observation=observation)
        finally:
            await control('release')
        (token, metrics), written = await asyncio.gather(read_task, writer_task)
        assert 'ABCD'[CHOICES.index(token)] == read_ref['letter']
        assert metrics['kv_read']['version'] == 1
        assert written['digest'] == writer_ref['digest'] and written['version'] == 2
        emit('active_verified', token=token, version=metrics['kv_read']['version'],
             writer_digest=written['digest'], writer_version=written['version'])
    finally:
        for client in (alice, bob, writer):
            result = await close(client.session_id)
            assert result['status'] == 'success'
    emit('active_drained')

    clients = [await step_client(f'idle-{i}') for i in range(5)]
    try:
        for index, client in enumerate(clients):
            opened = await step(client, PREFIX)
            if index:
                assert opened['hit'], (index, opened)
        await control('arm', sessions=[])
        try:
            observation = await control('pressure', members=[client.session_id for client in clients],
                                        protected=[], require_entrant=True)
            assert all(observation['after_owners'][client.session_id]['parked'] for client in clients)
            assert observation['peer']['bytes'] == observation['seed']['bytes']
            emit('five_idle_entrant_admitted', observation=observation)
        finally:
            await control('release')
        for client in clients:
            token, metrics = await client.read_choice('llama3-8b', 1, READ, CHOICES)
            assert 'ABCD'[CHOICES.index(token)] == read_ref['letter'] and metrics['kv_read']['version'] == 1
            before = (await rpc(MessageType.RESOURCE_REPORT, {'shared_state_observe': True}))['owners'][client.session_id]
            continued = await step(client, READ)
            assert continued['version'] == 2 and continued['digest'] == read_ref['digest']
            after = (await rpc(MessageType.RESOURCE_REPORT, {'shared_state_observe': True}))['owners'][client.session_id]
            assert before['version'] == 1 and before['kv_length'] == len(PREFIX)
            assert after['version'] == 2 and after['kv_length'] == before['kv_length'] + len(READ)
            assert (await close(client.session_id))['status'] == 'success'
            emit('return_verified', sid=client.session_id, version=1, token=token,
                 append_version=continued['version'], append_digest=continued['digest'],
                 append_input_tokens=len(READ), kv_length_before=before['kv_length'],
                 kv_length_after=after['kv_length'])
    finally:
        for client in clients:
            await close(client.session_id)
    emit('five_idle_drained')
