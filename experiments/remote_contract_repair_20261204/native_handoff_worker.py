"""Native Llama owner with the same fenced, one-reader layer handoff."""
import asyncio
from contextvars import ContextVar
import json
import os
from pathlib import Path
import socketserver
import struct
import sys
import threading
import time
import traceback

import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.server.completion_safe_launch import (
    assert_gpu_completion_known, await_uninterruptibly, mark_gpu_completion_unknown,
)
from djinn.server.prefill_handoff import Window, owner_can_yield, physical_fit
from djinn.server.probe_kv import ProbeKV, prepare_probe_kv
from djinn.wire.transport.protocol import MessageType
from native_worker import Language

_opening = ContextVar('native_opening_overlay', default=None)
_reading = ContextVar('native_exact_reader', default=False)


class HandoffLanguage(Language):
    def generate(self, ids, cache=None, *, logits_reply=False, version_only=False):
        model = _opening.get() or self.model
        if _reading.get():
            past = prepare_probe_kv(self.model, cache, len(ids), device='cuda:0')
            if type(past) is not ProbeKV:
                raise RuntimeError('native handoff requires qualified read-only scratch')
        else:
            past = self.cache_class.from_legacy_cache(cache) if cache is not None else None
        result = model.model(input_ids=torch.tensor([ids], device='cuda'), use_cache=True,
                             past_key_values=past)
        logits = model.lm_head(result.last_hidden_state[:, -1, :])
        if logits_reply:
            return (None if _reading.get() else tuple(result.past_key_values)), logits.unsqueeze(1)
        if version_only:
            return tuple(result.past_key_values), None
        return tuple(result.past_key_values), 'ABCD'[logits[0, self.data['choice_ids']].argmax().item()]


class Controller:
    def __init__(self, language, out):
        self.language, self.out = language, out
        self.lock = asyncio.Lock()
        self.sessions = {}
        self.window = None
        self.trace = []

    def waiters(self):
        return any(not waiter.done() for waiter in (getattr(self.lock, '_waiters', None) or ()))

    def fenced(self, request):
        assert_gpu_completion_known()
        torch.cuda.set_device(0)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                result = self.language.one(request)
        finally:
            try:
                torch.cuda.synchronize()
            except BaseException as exc:
                mark_gpu_completion_unknown(exc, owners=(self, request))
        result['memory_peak_mb'] = max(0, torch.cuda.max_memory_allocated() - before) / 1024**2
        return result

    async def execute(self, request):
        return await await_uninterruptibly(asyncio.to_thread(self.fenced, request))

    async def dispatch(self, request):
        sid, op = request.get('sid'), request['op']
        lock = self.sessions.setdefault(sid, asyncio.Lock()) if sid else asyncio.Lock()
        async with lock:
            return await self.dispatch_owned(request, sid, op)

    async def dispatch_owned(self, request, sid, op):
        ingress = request['_arrived']
        deadline = ingress + float(request.get('deadline_ms') or 0) / 1000
        reader = (op == 'answer' and not request.get('commit') and request.get('compact')
                  and 0 < len(request.get('suffix', ())) <= 178
                  and 0 < (request.get('deadline_ms') or 0) <= 179
                  and request.get('expected_version') == 1
                  and request.get('worker_epoch') == self.language.worker_epoch)
        window = self.window
        granted = False
        if reader and window is not None and sid != window.session and not self.waiters():
            doc = self.language.refs.get(sid)
            image = self.language.images.get(doc)
            if image is not None and self.language.versions.get(sid) == 1:
                scratch = prepare_probe_kv(self.language.model, image, len(request['suffix']), device='cuda:0')
                if type(scratch) is ProbeKV:
                    def fits(attempt):
                        if (self.language.refs.get(sid) != doc or self.language.images.get(doc) is not image
                                or self.language.versions.get(sid) != 1 or self.waiters()):
                            return False
                        if not owner_can_yield(window, window.owner_deadline, attempt, .179):
                            return False
                        allowance = int(os.environ.get('DJINN_EXACT_HANDOFF_WORKSPACE_BYTES', '0'))
                        if allowance < 256 << 20:
                            return False
                        required = allowance + scratch.scratch_bytes()
                        attempt.update(reader_tokens=len(request['suffix']), scratch_bytes=scratch.scratch_bytes(),
                                       workspace_allowance=allowance)
                        # The launcher reserves the same 1 GiB with native ballast.
                        return physical_fit(0, required, 0, attempt)

                    async with window.borrow(sid, deadline, fits) as allowed:
                        if allowed:
                            granted = True
                            marker = _reading.set(True)
                            start = time.monotonic()
                            try:
                                reply = await self.execute(request)
                            finally:
                                _reading.reset(marker)
                            return self.finish(request, reply, start, granted)
        async with self.lock:
            start = time.monotonic()
            lang = self.language
            cold = (op == 'open' and request['doc'] not in lang.images
                    and len(request.get('ids', ())) >= 1024 and bool(lang.refs)
                    and (request.get('deadline_ms') or 0) > 0)
            window = (Window(sid, lang.model, torch.device('cuda:0'), '1', owner_deadline=deadline)
                      if cold else None)
            self.window = window
            try:
                if window is None:
                    reply = await self.execute(request)
                else:
                    with window.open():
                        marker = _opening.set(window.forward)
                        try:
                            reply = await self.execute(request)
                        finally:
                            _opening.reset(marker)
                    self.trace.append(dict(event='handoff_window', **window.record))
            finally:
                self.window = None
            result = self.finish(request, reply, start, False)
            if op == 'reset':
                path = self.out / 'native-handoff.jsonl'
                with path.open('a') as stream:
                    for row in self.trace:
                        stream.write(json.dumps(row) + '\n')
                self.trace.clear()
            return result

    @staticmethod
    def finish(request, reply, start, granted):
        now = time.monotonic()
        reply['queue_latency_ms'] = (start - request['_arrived']) * 1000
        reply['worker_timing'] = dict(ingress=request['_arrived'], gpu_start=start,
                                      gpu_complete=now, terminal=now)
        reply['handoff_granted'] = granted
        return reply


def serve():
    arm, out, _, snapshot = sys.argv[1:]
    assert arm == 'hf'
    out = Path(out)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    language = HandoffLanguage(snapshot)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    controller = Controller(language, out)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            line = self.rfile.readline()
            if not line:
                return
            request = json.loads(line)
            request['_arrived'] = time.monotonic()
            try:
                reply = asyncio.run_coroutine_threadsafe(controller.dispatch(request), loop).result()
            except Exception as error:
                traceback.print_exc()
                reply = {'error': repr(error)}
            if request.get('binary'):
                output = reply.get('_tensor')
                body = ModelExecutionSerializer.serialize_execute_response(
                    output, {key: value for key, value in reply.items() if key != '_tensor'},
                    status='error' if 'error' in reply else 'success', message=reply.get('error'))
                self.wfile.write(bytes([MessageType.EXECUTE_MODEL]) + struct.pack('>Q', len(body)) + body)
            else:
                self.wfile.write(json.dumps(reply, separators=(',', ':')).encode() + b'\n')

    class Service(socketserver.ThreadingTCPServer):
        daemon_threads = True

    with Service(('127.0.0.1', 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        (out / 'ready.json').write_text(json.dumps(dict(port=server.server_address[1],
                                                         gpu=torch.cuda.get_device_name(), engine=arm)))
        loop.run_forever()


if __name__ == '__main__':
    serve()
