"""Replay identical offers with paired execution and response treatments."""

import asyncio
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import sys
import time

from quality_client import DATA, DOC, Reader, due
from wire import call, call_answer, close, emit, step, step_client

VARIANTS = (("commit", "full"), ("commit", "compact"), ("read", "full"), ("read", "compact"))
CHOICES = DATA["choice_ids"]
FINGERPRINT = "llama3-8b"


class Dispatch:
    """Apply the native cold-open policy to the same admission boundary on both arms."""

    def __init__(self, window):
        self.window = window
        self.queue = asyncio.Queue()
        self.residents = Counter()
        self.worker = asyncio.create_task(self.run())

    async def submit(self, reader, op):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((reader, op, time.monotonic(), future))
        return await future

    async def run(self):
        backlog = deque()
        while True:
            buffered = bool(backlog)
            item = backlog.popleft() if buffered else await self.queue.get()
            reader, op, _, _ = item
            if (self.window and not buffered and op == "open"
                    and self.residents and not self.residents[reader.doc]):
                batch = [item]
                until = time.monotonic() + 0.035
                while until > time.monotonic():
                    try:
                        batch.append(await asyncio.wait_for(self.queue.get(), until - time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                batch.sort(key=lambda entry: entry[1] == "open")
                item, *remainder = batch
                backlog.extend(remainder)
            reader, op, queued, future = item
            dispatched = time.monotonic()
            try:
                result = await reader.request(op)
                if op == "open":
                    reader.opened = True
                    self.residents[reader.doc] += 1
                if op == "close" and reader.opened:
                    self.residents[reader.doc] -= 1
                    if not self.residents[reader.doc]:
                        del self.residents[reader.doc]
                future.set_result((result, dispatched, dispatched - queued))
            except Exception as error:
                future.set_exception(error)


def display(output, compact):
    if compact:
        token = output if isinstance(output, int) else output.item()
        return dict(token=token, letter="ABCD"[CHOICES.index(token)])
    vector = output.reshape(-1)
    assert vector.numel() == 128256
    scores = vector[CHOICES]
    return dict(token=CHOICES[scores.argmax().item()], letter="ABCD"[scores.argmax().item()],
                scores=scores.tolist(), digest=hashlib.sha256(vector.float().numpy().tobytes()).hexdigest())


class AnswerReader(Reader):
    def __init__(self, arm, sid, doc, q, variant):
        super().__init__(arm, sid, doc, q)
        self.execution, self.reply = variant
        self.opened = False
        self.qualify = False

    async def request(self, op):
        if op != "answer":
            return await super().request(op)
        compact = self.reply == "compact"
        commit = self.execution == "commit"
        if self.arm != "djinn":
            output, metrics, wire = await asyncio.to_thread(
                call_answer, dict(op=op, sid=self.sid, doc=self.doc, q=self.q,
                                  suffix=DOC[self.doc]["questions"][self.q]["suffix"],
                                  binary=True, compact=compact, commit=commit, qualify=self.qualify))
            version = metrics["version"]
        else:
            import torch

            ids = DOC[self.doc]["questions"][self.q]["suffix"]
            if commit:
                options = {"logits_reduction": "last_token"}
                if compact:
                    options["choice_ids"] = CHOICES
                output, metrics = await self.client.execute(
                    FINGERPRINT, {"input_ids": torch.tensor([ids])}, phase="prefill", options=options)
                version = self.client.version
            elif compact:
                output, metrics = await self.client.read_choice(FINGERPRINT, self.client.version, ids, CHOICES)
                version = metrics["kv_read"]["version"]
            else:
                output, metrics = await self.client.read_logits(FINGERPRINT, self.client.version, ids)
                version = metrics["kv_read"]["version"]
            wire = self.client.coordinator.response_bytes
        assert version == (2 if commit else 1), (self.sid, version)
        answer = display(output, compact)
        if self.qualify and self.arm != "djinn":
            assert answer.get("scores", metrics["scores"]) == metrics["scores"]
            answer["scores"] = metrics["scores"]
        return dict(**answer, version=version, wire_bytes=wire,
                    logits_d2h_bytes=metrics.get("logits_d2h_bytes"),
                    worker_queue_ms=metrics.get("queue_latency_ms", 0),
                    executor_ms=metrics.get("duration_ms"),
                    gpu_stream_ms=(metrics.get("timing_breakdown_ms") or {}).get("compute_stream_span"),
                    publication_ms=metrics.get("kv_publication_ms"))


async def episode(arm, entry, protocol, variant, policy):
    label = "-".join(variant)
    dispatch = Dispatch(policy == "window")
    base = time.monotonic() + 0.15

    async def run(row):
        sid = label + "-" + row["sid"]
        reader = AnswerReader(arm, sid, row["doc"], row["q"], variant)
        for op in ("open", "answer"):
            emit("offer", episode=entry["id"], sid=sid, doc=row["doc"], q=row["q"],
                 variant=label, op=op, intended=base + row[op], limit=protocol["deadline"][op])
        try:
            for op in ("open", "answer"):
                at = base + row[op]
                await due(at)
                result, dispatched, queued = await dispatch.submit(reader, op)
                emit("receipt", episode=entry["id"], sid=sid, variant=label, op=op,
                     received=time.monotonic(), dispatched=dispatched, queue_ms=queued * 1000, result=result)
        except Exception as exc:
            emit("refused", episode=entry["id"], sid=sid, variant=label, op=op, error=repr(exc))
            if isinstance(exc, AssertionError):
                raise
        finally:
            try:
                await dispatch.submit(reader, "close")
                emit("close", episode=entry["id"], sid=sid, variant=label)
            except Exception as exc:
                emit("close_error", episode=entry["id"], sid=sid, variant=label, error=repr(exc))

    try:
        await asyncio.gather(*(run(row) for row in entry["offers"]))
        emit("drain", episode=entry["id"], variant=label, started=base)
    finally:
        dispatch.worker.cancel()
        await asyncio.gather(dispatch.worker, return_exceptions=True)
    if arm != "djinn":
        await asyncio.to_thread(call, {"op": "reset"})


async def qualification(arm, limit):
    from djinn.core.model_step_client import ModelStepClientError

    for index, (doc, data) in enumerate(DOC.items()):
        anchor = await step_client(f'qualification-anchor-{index}')
        await step(anchor, data['ids'])
        try:
            for q, question in enumerate(data["questions"][:limit] if limit else data["questions"]):
                append = (question["suffix"] * 256)[:256]
                reference_sid = f"qual-{index}-{q}-isolated"
                reader = AnswerReader(arm, reference_sid, doc, q, ("commit", "full"))
                await reader.request("open")
                expected = await reader.request("answer")
                await close(reference_sid)
                assert expected["letter"] == PROTOCOL["reference"][question["id"]], (doc, q, expected)
                for variant in VARIANTS:
                    sid = f"qual-{index}-{q}-" + "-".join(variant)
                    reader = AnswerReader(arm, sid, doc, q, variant)
                    await reader.request("open")
                    result = await reader.request("answer")
                    assert result["token"] == expected["token"], (sid, expected, result)
                    if "scores" in result:
                        assert result["scores"] == expected["scores"], (sid, expected, result)
                    emit("qualified", doc=doc, q=q, sid=sid, variant="-".join(variant),
                         result=result, isolated=expected)
                    if variant == ("read", "compact"):
                        actual = await step(reader.client, append)
                        assert actual["version"] == 2
                        try:
                            await reader.client.read_choice(FINGERPRINT, 1, question["suffix"], CHOICES)
                        except ModelStepClientError as exc:
                            assert exc.code == "KV_READ_VERSION_CONFLICT", (sid, exc.code, exc)
                        else:
                            raise AssertionError("stale version was accepted")
                        await close(sid)
                        twin = await step_client(sid + "-append-reference")
                        await step(twin, data["ids"])
                        reference = await step(twin, append)
                        await close(twin.session_id)
                        assert reference["digest"] == actual["digest"], (sid, reference, actual)
                        emit("append_qualified", sid=sid, tokens=len(append), digest=actual["digest"], version=2)
                    else:
                        await close(sid)
        finally:
            await close(anchor.session_id)


async def qualify_native():
    async def finish(reader):
        await reader.request("close")

    for index, (doc, data) in enumerate(DOC.items()):
        references = []
        for q, question in enumerate(data["questions"]):
            reader = AnswerReader("hf", f"native-oracle-{index}-{q}", doc, q, ("commit", "full"))
            reader.qualify = True
            await reader.request("open")
            expected = await reader.request("answer")
            await finish(reader)
            assert expected["letter"] == PROTOCOL["reference"][question["id"]], (doc, q, expected)
            references.append(expected)
        anchor = AnswerReader("hf", f"native-anchor-{index}", doc, 0, ("read", "compact"))
        await anchor.request("open")
        try:
            for q, expected in enumerate(references):
                for mode in VARIANTS:
                    variant = "-".join(mode)
                    sid = f"native-qual-{index}-{q}-{variant}"
                    reader = AnswerReader("hf", sid, doc, q, mode)
                    reader.qualify = True
                    opened = await reader.request("open")
                    assert opened["hit"]
                    result = await reader.request("answer")
                    await finish(reader)
                    assert (result["token"], result["scores"]) == (expected["token"], expected["scores"]), sid
                    emit("qualified", doc=doc, q=q, variant=variant, sid=sid, result=result, isolated=expected)
        finally:
            await finish(anchor)
        await asyncio.to_thread(call, {"op": "reset"})


async def main(args):
    action, arm, budget, variant = args
    first = next(iter(DOC))
    warm = AnswerReader(arm, "warm", first, 0, ("commit", "full"))
    for op in ("open", "answer", "close"):
        await warm.request(op)
    if arm != "djinn":
        await asyncio.to_thread(call, {"op": "reset"})
    if action == "qualification":
        if arm == "djinn":
            await qualification(arm, int(variant or 0))
        else:
            await qualify_native()
        return
    if action == "power-dev":
        protocol = json.loads(Path("inputs/quality-power-protocol.json").read_text())
        for index, entry in enumerate(protocol["episodes"]):
            modes = (("commit", "full"), ("read", "compact")) if arm == "djinn" else (("read", "compact"),)
            for treatment in modes if index % 2 == 0 else modes[::-1]:
                await episode(arm, entry, protocol, treatment, variant)
        return
    episodes = PROTOCOL["episodes"][:8 if budget == "24" else 4]
    for index, entry in enumerate(episodes):
        order = VARIANTS[index % 4:] + VARIANTS[:index % 4]
        if (index // 4) % 2:
            order = order[::-1]
        for treatment in order:
            await episode(arm, entry, PROTOCOL, treatment, variant)


PROTOCOL = json.loads(Path("inputs/quality-protocol.json").read_text())


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
