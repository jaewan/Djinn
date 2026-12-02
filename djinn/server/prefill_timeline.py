"""Opt-in CUDA timing of shared decoder and output-head boundaries on one forward."""
from contextlib import ExitStack, contextmanager
import json
import time

import torch


class PrefillTimeline:
    def __init__(self, path, session, tokens):
        self.path, self.session, self.tokens = path, session, tokens
        self.marks = {}
        self.stream = None

    def mark(self, name):
        stream = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = stream
        if stream != self.stream or name in self.marks:
            raise RuntimeError("prefill timeline crossed streams or reused a marker")
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        self.marks[name] = (event, time.monotonic())

    @contextmanager
    def observe(self, model):
        with ExitStack() as hooks:
            def before(name):
                return lambda *_: self.mark(name)
            hooks.callback(model.model.register_forward_pre_hook(before("decoder_start")).remove)
            for i, layer in enumerate(model.model.layers,1):
                if i % 4 == 0:
                    hooks.callback(layer.register_forward_hook(before(f"layer_{i}")).remove)
            hooks.callback(model.model.register_forward_hook(before("decoder_end")).remove)
            hooks.callback(model.lm_head.register_forward_pre_hook(before("head_start")).remove)
            hooks.callback(model.lm_head.register_forward_hook(before("head_end")).remove)
            yield

    def write_after_completion(self):
        if not self.marks:  # A legal native prefix cache hit.
            return
        first = self.marks["decoder_start"][0]
        if not self.marks["head_end"][0].query():
            raise RuntimeError("prefill timeline read before the existing completion fence")
        row = dict(session=self.session, tokens=self.tokens, stream=self.stream.cuda_stream,
                   recorded=time.monotonic(),
                   cuda_ms={k:first.elapsed_time(e) for k,(e,_) in self.marks.items()},
                   host_s={k:t for k,(_,t) in self.marks.items()})
        with open(self.path, "a", encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
