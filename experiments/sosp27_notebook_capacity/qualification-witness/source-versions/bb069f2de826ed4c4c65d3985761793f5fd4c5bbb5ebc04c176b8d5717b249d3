"""Concurrent independent peer, resident Bob and a protected 256-token writer."""

import asyncio
import json
from pathlib import Path
import time

from djinn.wire.transport.protocol import MessageType
from wire import close, emit, rpc, step, step_client

INPUT = json.loads(Path("inputs/witness.json").read_text())
PREFIX, PRIVATE = INPUT["prefixes"]
BOB = INPUT["writes"][1]
WRITER = INPUT["writes"][3] * (256 // len(INPUT["writes"][3]))
CHOICES = json.loads(Path("inputs/quality-dev.json").read_text())["choice_ids"]


async def timed(role, seed, operation):
    start = time.monotonic()
    result = await operation()
    emit("guardrail", role=role, seed=seed, seconds=time.monotonic() - start, result=result)
    return result


async def reference(sid, prefix, ids):
    client = await step_client(sid)
    await step(client, prefix)
    result = await step(client, ids)
    await close(sid)
    return result


async def main(args):
    _, _, _, mode = args
    expected = {
        "bob": await reference("ref-bob", PREFIX, BOB),
        "writer": await reference("ref-writer", PRIVATE, WRITER),
    }
    wrong = [*PREFIX[:-1], (PREFIX[-1] + 1) % 128256]
    for seed in range(12):
        alice, bob, writer = [await step_client(f"guard-{seed}-{role}") for role in ("alice", "bob", "writer")]
        terminal = set()
        opened = None
        try:
            opened = await step(alice, wrong if seed % 4 == 3 else PREFIX)
            bob_open = await step(bob, PREFIX)
            await step(writer, PRIVATE)
            assert bob_open["hit"] == (seed % 4 != 3)
            placement = await rpc(MessageType.RESOURCE_REPORT, {"shared_state_observe": True})
            assert placement["owners"][writer.session_id]["grant"][3] >= len(WRITER)
            if seed % 4 == 0:
                parked = await rpc(MessageType.SIGNAL_PHASE, dict(
                    session_id=alice.session_id, epoch=1, phase="IO_WAIT"))
                assert parked["kv_placement"]["outcome"] == "moved" and parked["kv_placement"]["moved_bytes"] > 0
                restored = await rpc(MessageType.SIGNAL_PHASE, dict(
                    session_id=alice.session_id, epoch=1, phase="COMPUTE",
                    kv_ticket=parked["kv_placement"]["ticket"]))
                assert restored["kv_action"] == "restored"
                emit("explicit_park_verified", seed=seed, park=parked, restore=restored)
            if seed % 4 == 1:
                await close(alice.session_id)
                terminal.add(alice.session_id)
            elif seed % 4 == 2:
                moved = await step(alice, INPUT["writes"][0])
                assert moved["version"] == 2
            async def competing_answer():
                if alice.session_id in terminal:
                    return
                if mode == "answer-full":
                    await step(alice, INPUT["writes"][0], CHOICES)
                elif mode == "answer-compact":
                    await alice.read_choice("llama3-8b", alice.version, INPUT["writes"][0], CHOICES)

            peer, chat, append, _ = await asyncio.gather(
                timed("peer", seed, lambda: rpc(MessageType.RESOURCE_REPORT, {"shared_state_peer": 64 << 20})),
                timed("resident_chat", seed, lambda: step(bob, BOB)),
                timed("protected_writer", seed, lambda: step(writer, WRITER)),
                competing_answer(),
            )
            assert peer["checksum"] == 17 * 64
            assert chat["digest"] == expected["bob"]["digest"] and chat["version"] == 2
            assert append["digest"] == expected["writer"]["digest"] and append["version"] == 2
            emit("guardrail_verified", seed=seed, opens=opened, bob=chat, writer=append, tokens=len(WRITER))
        finally:
            for client in (alice, bob, writer):
                if client.session_id not in terminal:
                    await close(client.session_id)
        emit("guardrail_drained", seed=seed)
