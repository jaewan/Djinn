"""Real QuALITY document opens and private questions offered on the CPU host."""

import asyncio
import json
from pathlib import Path
import time
from wire import call, close, emit, step, step_client

DATA = json.loads(Path("inputs/quality-dev.json").read_text())
DOC = DATA["documents"]


class Reader:
    def __init__(self, arm, sid, doc, q):
        self.arm, self.sid, self.doc, self.q = arm, sid, doc, q
        self.client = None

    async def request(self, op):
        if self.arm != "djinn":
            packet = dict(op=op, sid=self.sid, doc=self.doc, q=self.q)
            if op == 'open':
                packet['ids'] = DOC[self.doc]['ids']
            elif op == 'answer':
                packet['suffix'] = DOC[self.doc]['questions'][self.q]['suffix']
            return await asyncio.to_thread(call, packet)
        if op == "close":
            return await close(self.sid)
        if op == "open":
            self.client = await step_client(self.sid)
            ids = DOC[self.doc]["ids"]
        else:
            ids = DOC[self.doc]["questions"][self.q]["suffix"]
        return await step(self.client, ids, DATA["choice_ids"])


async def due(at):
    await asyncio.sleep(max(0, at - time.monotonic()))


async def episode(arm, ep, protocol):
    base = time.monotonic() + 0.15
    for row in ep["offers"]:
        for op in ("open", "answer"):
            emit(
                "offer",
                episode=ep["id"],
                sid=row["sid"],
                doc=row["doc"],
                q=row["q"],
                op=op,
                intended=base + row[op],
                limit=protocol["deadline"][op],
            )

    async def run(row):
        reader = Reader(arm, row["sid"], row["doc"], row["q"])
        try:
            for op in ("open", "answer"):
                at = base + row[op]
                await due(at)
                result = await reader.request(op)
                emit(
                    "receipt",
                    episode=ep["id"],
                    sid=row["sid"],
                    op=op,
                    result=result,
                    received=time.monotonic(),
                )
        except Exception as e:
            emit("refused", episode=ep["id"], sid=row["sid"], op=op, error=repr(e))
        finally:
            close_result = {}
            try:
                close_result = await reader.request("close")
            except Exception as e:
                emit("close_error", episode=ep["id"], sid=row["sid"], error=repr(e))
            emit(
                "close",
                episode=ep["id"],
                sid=row["sid"],
                released_immutable_kv_bytes=close_result.get("released_immutable_kv_bytes"),
            )

    await asyncio.gather(*(run(row) for row in ep["offers"]))
    emit("drain", episode=ep["id"], started=base)
    if arm != "djinn":
        await asyncio.to_thread(call, {"op": "reset"})


async def main(args):
    action, arm, budget, variant = args
    # Warm with a development document, close, then reset before timed service.
    first = next(iter(DOC))
    reader = Reader(arm, "warm", first, 0)
    for op in ("open", "answer", "close"):
        await reader.request(op)
    if arm != "djinn":
        await asyncio.to_thread(call, {"op": "reset"})
    protocol = json.loads(Path("inputs/quality-protocol.json").read_text())
    for ep in protocol["episodes"]:
        await episode(arm, ep, protocol)
