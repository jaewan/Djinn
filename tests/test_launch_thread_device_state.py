"""Launch-thread default-device handling without a per-op TorchFunctionMode."""
import threading

import pytest
import torch
from torch.overrides import _get_current_function_mode_stack

import djinn.server.completion_safe_launch as launches


def _in_thread(body):
    result = {}

    def run():
        try:
            result["value"] = body()
        except BaseException as error:  # noqa: BLE001 - reported to the test
            result["error"] = error
        result["after"] = (torch.get_default_device(), len(_get_current_function_mode_stack()))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    return result


def test_plain_cpu_default_installs_no_function_mode(monkeypatch):
    monkeypatch.delenv("DJINN_LAUNCH_DEVICE_MODE", raising=False)
    state = launches._TorchThreadState.capture(None)

    def body():
        with state.activate(None):
            return len(_get_current_function_mode_stack()), torch.empty(1).device

    result = _in_thread(body)
    assert result["value"] == (0, torch.device("cpu"))
    assert result["after"] == (torch.device("cpu"), 0)


def test_changed_thread_default_is_restored_and_refused(monkeypatch):
    monkeypatch.delenv("DJINN_LAUNCH_DEVICE_MODE", raising=False)
    state = launches._TorchThreadState.capture(None)

    def body():
        with pytest.raises(launches.LaunchThreadStateChanged):
            with state.activate(None):
                torch.set_default_device("meta")
        with state.activate(None):        # the same thread is clean again
            return torch.empty(1).device

    result = _in_thread(body)
    assert "error" not in result, result.get("error")
    assert result["value"] == torch.device("cpu")
    assert result["after"] == (torch.device("cpu"), 0)


def test_device_mode_policy_can_be_restored(monkeypatch):
    monkeypatch.setenv("DJINN_LAUNCH_DEVICE_MODE", "1")
    state = launches._TorchThreadState.capture(None)

    def body():
        with state.activate(None):
            return len(_get_current_function_mode_stack())

    assert _in_thread(body)["value"] == 1
