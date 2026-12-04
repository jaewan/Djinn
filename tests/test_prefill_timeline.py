import json
from types import SimpleNamespace

import pytest
import torch

from djinn.server.prefill_timeline import PrefillTimeline


def test_matching_hooks_leave_graph_clean_and_require_completion(tmp_path, monkeypatch):
    stream = SimpleNamespace(cuda_stream=1)
    completed = False
    class Event:
        def __init__(self, **kwargs):
            assert kwargs == {"enable_timing": True}
        def record(self, current):
            assert current is stream
        def query(self):
            return completed
        def elapsed_time(self, other):
            return 1.
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda:stream)
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x
    m = SimpleNamespace(model=Decoder(),lm_head=torch.nn.Identity())
    trace = PrefillTimeline(tmp_path/"trace", "s", 8)
    with trace.observe(m):
        m.lm_head(m.model(torch.ones(1)))
    assert list(trace.marks) == ["decoder_start","layer_4","decoder_end","head_start","head_end"]
    with pytest.raises(RuntimeError,match="completion fence"):
        trace.write_after_completion()
    completed = True
    trace.write_after_completion()
    assert json.loads(trace.path.read_text())["tokens"] == 8
    with pytest.raises(ValueError):
        with trace.observe(m):
            raise ValueError()
    assert all(not mod._forward_hooks and not mod._forward_pre_hooks for mod in (*m.model.modules(),m.lm_head))
