"""A live foreign listener cannot qualify the launched supervisor."""
import os
import socket
from types import SimpleNamespace

from OSDI_Evaluation.shared_tensor.serve import listener_owned_by
from OSDI_Evaluation.shared_tensor.serve import negotiated_profile
import pytest


def test_readiness_checks_listener_owner_and_running_process():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        own = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
        assert listener_owned_by(own, "127.0.0.1", port)
        foreign = SimpleNamespace(pid=os.getppid(), poll=lambda: None)
        assert not listener_owned_by(foreign, "127.0.0.1", port)
        exited = SimpleNamespace(pid=os.getpid(), poll=lambda: 1)
        assert not listener_owned_by(exited, "127.0.0.1", port)


@pytest.mark.parametrize("profile", ["compatibility", "model-v1", "managed-tensor-v1"])
def test_readiness_requires_negotiated_named_profile(monkeypatch, profile):
    import djinn.frontend.core.remote_tensor_rpc as rpc
    monkeypatch.setattr(rpc, "_exchange", lambda *a, **k:
                        (dict(status="success", deployment_profile=dict(name=profile)), 0, 0))
    if profile == "managed-tensor-v1":
        assert negotiated_profile("127.0.0.1", 1, 1)["name"] == profile
    else:
        with pytest.raises(RuntimeError, match="negotiate"):
            negotiated_profile("127.0.0.1", 1, 1)
