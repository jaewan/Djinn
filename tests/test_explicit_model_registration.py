import asyncio

import torch.nn as nn

from djinn.frontend.core.model_loader_interceptor import DjinnModelWrapper


def test_explicit_registration_does_not_execute_a_forward(monkeypatch):
    calls = []

    class Manager:
        async def register_model(self, model, *, model_id):
            calls.append((model, model_id))
            return "fingerprint"

    monkeypatch.setattr(
        "djinn.core.enhanced_model_manager.get_model_manager",
        lambda: Manager(),
    )
    monkeypatch.setattr(
        "djinn.backend.runtime.blocking_async_bridge.run_coroutine_blocking",
        asyncio.run,
    )
    ghost = nn.Linear(1, 1, device="meta")
    wrapper = DjinnModelWrapper(ghost, "model/revision")

    assert wrapper.register() == "fingerprint"
    assert calls == [(ghost, "model/revision")]
