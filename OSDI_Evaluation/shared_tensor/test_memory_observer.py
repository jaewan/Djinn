import json
import os

from OSDI_Evaluation.shared_tensor.memory_observer import observe_process_memory


def test_memory_observer_records_owned_root_without_claiming_admission(tmp_path):
    output = tmp_path / "rss.json"
    with observe_process_memory(output, os.getpid(), descendants=False, period=.01):
        value = bytearray(1024 * 1024)
        assert value[0] == 0
    result = json.loads(output.read_text())
    assert result["root_pid"] == os.getpid()
    assert result["descendants"] is False
    assert result["samples"]
    assert result["peak_rss_bytes"] > 0
    assert "observation only" in result["semantics"]
