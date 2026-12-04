"""Native application controls. CUDA ownership is serialized at a single worker."""

import json
import os
import resource
from pathlib import Path
import queue
import socketserver
import sys
import struct
import threading
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent


class Language:
    def __init__(self, snapshot):
        import torch
        from transformers import DynamicCache

        self.torch = torch
        self.cache_class = DynamicCache
        self.refs = {}
        self.versions = {}
        self.suffixes = {}
        self.images = {}
        self.open_receipts = {}
        self.worker_epoch = uuid.uuid4().hex
        self.data = json.loads((HERE / "inputs/quality-dev.json").read_text())
        from runners.hf import load_model

        self.model = load_model("llama3-8b", snapshot)
        self.image_sizes = {}

    def generate(self, ids, cache=None, *, logits_reply=False, version_only=False):
        torch = self.torch
        result = self.model.model(
            input_ids=torch.tensor([ids], device="cuda"),
            use_cache=True,
            past_key_values=self.cache_class.from_legacy_cache(cache) if cache is not None else None,
        )
        logits = self.model.lm_head(result.last_hidden_state[:, -1, :])
        if logits_reply:
            return tuple(result.past_key_values), logits.unsqueeze(1)
        if version_only:
            return tuple(result.past_key_values), None
        letter = "ABCD"[logits[0, self.data["choice_ids"]].argmax().item()]
        return tuple(result.past_key_values), letter

    def one(self, r):
        op = r["op"]
        if op == 'capabilities':
            return {'worker_epoch': self.worker_epoch,
                    'committed_open_receipt': 'djinn.model-step-version-only/1'}
        if r.get('worker_epoch') is not None and r['worker_epoch'] != self.worker_epoch:
            raise ValueError('worker epoch changed')
        if op == "reset":
            if self.refs or self.images:
                raise ValueError("unclosed owners at reset")
            self.torch.cuda.empty_cache()
            return {}
        if op == "close":
            self.open_receipts.pop(r['sid'], None)
            self.versions.pop(r["sid"], None)
            self.suffixes.pop(r["sid"], None)
            doc = self.refs.pop(r["sid"], None)
            released = 0
            if doc is not None and doc not in self.refs.values():
                self.images.pop(doc, None)
                released = self.image_sizes.pop(doc, 0)
            return {
                "remaining": len(self.refs),
                "released_immutable_kv_bytes": released,
                "held_immutable_kv_bytes": sum(self.image_sizes.values()),
            }
        d = self.data["documents"][r["doc"]]
        if op == "oracle":
            _, letter = self.generate(d["ids"] + d["questions"][r["q"]]["suffix"])
            return {"letter": letter}
        if op == "open":
            ids = r.get('ids', d['ids'])
            if ids != d['ids']:
                raise ValueError('public prefix differs from the development offer')
            if r['sid'] in self.open_receipts:
                previous_doc, previous_ids, previous_reply = self.open_receipts[r['sid']]
                if previous_doc != r['doc'] or previous_ids != ids or self.versions[r['sid']] != 1:
                    raise ValueError('open replay conflicts with the committed session')
                return dict(previous_reply)
            hit = r["doc"] in self.images
            if not hit:
                cache, _ = self.generate(ids, version_only=True)
                self.images[r["doc"]] = cache
                backing = {
                    t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for layer in cache
                    for t in layer
                }
                self.image_sizes[r["doc"]] = sum(backing.values())
            self.refs[r["sid"]] = r["doc"]
            self.versions[r["sid"]] = 1
            reply = {"hit": hit, "held_immutable_kv_bytes": sum(self.image_sizes.values()),
                     "version": 1, "worker_epoch": self.worker_epoch,
                     "model_step_receipt": "version_only"}
            self.open_receipts[r['sid']] = (r['doc'], ids, dict(reply))
            return reply
        if op != "answer" or self.refs[r["sid"]] != r["doc"]:
            raise ValueError("unknown owner")
        if r.get('expected_version') is not None and r['expected_version'] != self.versions[r['sid']]:
            raise ValueError('stale version')
        if r.get("binary"):
            sid = r["sid"]
            start = time.perf_counter()
            gpu_start = self.torch.cuda.Event(enable_timing=True)
            gpu_end = self.torch.cuda.Event(enable_timing=True)
            gpu_start.record()
            prefix = self.images[r["doc"]]
            if sid in self.suffixes:
                prefix = tuple(tuple(self.torch.cat((a, b), dim=-2) for a, b in zip(base, tail, strict=True))
                               for base, tail in zip(prefix, self.suffixes[sid], strict=True))
            suffix = r.get('suffix', d['questions'][r['q']]['suffix'])
            if suffix != d['questions'][r['q']]['suffix']:
                raise ValueError('private suffix differs from the development offer')
            cache, logits = self.generate(suffix, prefix, logits_reply=True)
            gpu_end.record()
            choices = self.data["choice_ids"]
            if r["compact"]:
                index = logits[0, -1, choices].argmax().reshape(1).cpu()
                output = self.torch.tensor([choices[index.item()]])
            else:
                output = logits.cpu()
            gpu_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            if r["commit"]:
                self.suffixes[sid] = tuple(tuple(t[..., len(d["ids"]):, :].clone() for t in pair)
                                           for pair in cache)
                self.torch.cuda.synchronize()
                self.versions[sid] += 1
            reply = dict(_tensor=output, version=self.versions[sid], worker_epoch=self.worker_epoch, duration_ms=gpu_ms,
                         timing_breakdown_ms={"compute_stream_span": gpu_start.elapsed_time(gpu_end)},
                         kv_publication_ms=(time.perf_counter() - start) * 1000)
            if r.get("qualify"):
                reply["scores"] = logits[0, -1, choices].tolist()
            return reply
        _, letter = self.generate(d["questions"][r["q"]]["suffix"], self.images[r["doc"]])
        return {"letter": letter}


def serve():
    import torch

    arm, path, _, snapshot = sys.argv[1:]
    dest = Path(path)
    if arm != "hf":
        raise ValueError("expected optimized PyTorch")
    model = Language(snapshot)
    work = queue.Queue()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            line = self.rfile.readline()
            if not line:
                return
            q = queue.Queue(1)
            request = json.loads(line)
            request["_arrived"] = time.monotonic()
            work.put((request, q))
            reply = q.get()
            if request.get("binary"):
                from djinn.core.model_execution_serializer import ModelExecutionSerializer
                from djinn.wire.transport.protocol import MessageType

                output = reply.get("_tensor")
                body = ModelExecutionSerializer.serialize_execute_response(
                    output, {key: value for key, value in reply.items() if key != "_tensor"},
                    status="error" if "error" in reply else "success", message=reply.get("error"))
                self.wfile.write(bytes([MessageType.EXECUTE_MODEL]) + struct.pack(">Q", len(body)) + body)
            else:
                self.wfile.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")

    class Service(socketserver.ThreadingTCPServer):
        daemon_threads = True

    with (
        Service(("127.0.0.1", 0), Handler) as srv,
        (dest / "operations.jsonl").open("x", buffering=1) as log,
    ):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        gpu_name = torch.cuda.get_device_name()
        (dest / "ready.json").write_text(
            json.dumps(
                dict(
                    port=srv.server_address[1],
                    gpu=gpu_name,
                    engine=arm,
                    memory_config=getattr(model, "memory_config", {}),
                )
            )
        )
        deferred = []
        while True:
            req, reply_queue = work.get()
            start = time.monotonic()
            try:
                with torch.inference_mode():
                    reply = model.one(req)
                    torch.cuda.synchronize()
            except Exception as error:
                traceback.print_exc()
                reply = {"error": repr(error)}
            reply["queue_latency_ms"] = (start - req["_arrived"]) * 1000
            reply['worker_timing'] = dict(ingress=req['_arrived'], gpu_start=start,
                                          gpu_complete=time.monotonic(), terminal=time.monotonic())
            trace = json.dumps(dict(
                op=req["op"], sid=req.get("sid"), doc=req.get("doc"), start=start, end=time.monotonic(),
                allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated(),
                free=torch.cuda.mem_get_info()[0], close_kv=reply.get("released_immutable_kv_bytes"),
                worker_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                error=reply.get("error"), metrics={key: value for key, value in reply.items() if key != "_tensor"},
            )) + "\n"
            if os.environ.get('DJINN_STUDY_DISPATCH') == '1':
                deferred.append(trace)
                if req['op'] == 'reset':
                    log.writelines(deferred)
                    deferred.clear()
            else:
                log.write(trace)
            reply_queue.put(reply)


if __name__ == "__main__":
    serve()
