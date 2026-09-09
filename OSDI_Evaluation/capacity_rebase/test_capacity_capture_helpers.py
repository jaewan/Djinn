"""CPU checks for the conversion verifier and process ownership reducer."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import capacity_campaign as campaign
from flexgen_supplied_ids import verify_conversion


@pytest.fixture()
def converted(tmp_path, monkeypatch):
    import huggingface_hub
    snapshot = tmp_path/'pinned-revision'
    snapshot.mkdir()
    (snapshot/'config.json').write_text(json.dumps({'num_hidden_layers': 2}))
    names = ['decoder.embed_tokens.weight', 'decoder.embed_positions.weight',
             'decoder.final_layer_norm.weight', 'decoder.final_layer_norm.bias',
             'decoder.layers.0.self_attn.q_proj.weight', 'decoder.layers.1.fc1.weight',
             'decoder.layers.1.fc2.weight', 'decoder.layers.1.self_attn.out_proj.weight']
    state = {n: torch.arange(16, dtype=torch.float16).reshape(4, 4) for n in names}
    torch.save(state, snapshot/'pytorch_model.bin')
    root = tmp_path/'converted'
    target = root/'opt-toy-np'
    target.mkdir(parents=True)
    for name, tensor in state.items():
        name = name.replace('decoder.final_layer_norm', 'decoder.layer_norm')
        with (target/name).open('wb') as f:
            np.save(f, tensor.numpy())
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda *a, **kw: str(snapshot))
    return {'model': 'facebook/opt-toy', 'revision': snapshot.name}, root, snapshot, target


def test_conversion_checks_eight_complete_tensors(converted):
    ref, root, _, _ = converted
    _, checks = verify_conversion(ref, root)
    assert len(checks) == 8 and all(c['equal'] for c in checks)


def test_conversion_verifier_rejects_changed_value(converted):
    ref, root, _, target = converted
    name = target/'decoder.layers.1.fc1.weight'
    array = np.load(name)
    array[-1, -1] += 1
    with name.open('wb') as f:
        np.save(f, array)
    with pytest.raises(AssertionError, match='fc1.weight'):
        verify_conversion(ref, root)


def test_conversion_verifier_rejects_missing_source_tensor(converted):
    ref, root, snapshot, _ = converted
    path = snapshot/'pytorch_model.bin'
    state = torch.load(path, weights_only=True)
    del state['decoder.layers.1.fc2.weight']
    torch.save(state, path)
    with pytest.raises(AssertionError, match='missing conversion checks'):
        verify_conversion(ref, root)


def test_conversion_verifier_rejects_wrong_revision(converted):
    ref, root, _, _ = converted
    with pytest.raises(AssertionError, match='differs from pin'):
        verify_conversion({**ref, 'revision': 'other-revision'}, root)


def test_process_tree_includes_descendants_not_unrelated_processes(monkeypatch):
    monkeypatch.setattr(campaign.subprocess, 'check_output', lambda *a, **kw:
                        '100 1\n200 100\n300 200\n400 1\n')
    assert campaign.process_tree(100) == {100, 200, 300}


def test_process_observer_rejects_foreign_gpu_pid_and_counts_resources(monkeypatch):
    monkeypatch.setattr(campaign, 'process_tree', lambda root: {100, 200})
    monkeypatch.setattr(campaign, 'process_start', lambda pid: str(pid*10))
    monkeypatch.setattr(campaign.subprocess, 'check_output', lambda *a, **kw:
                        '200, 5 MiB\n300, 1 MiB')
    original = Path.read_text
    def read(path, *a, **kw):
        if str(path).startswith('/proc/'):
            return ('VmRSS: 2 kB\nVmHWM: 3 kB\n' if path.name=='status'
                    else 'read_bytes: 7\n')
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'read_text', read)
    row = campaign.observe(100, {})
    assert row['unexpected_gpu_pids'] == [300]
    assert row['host_rss_sum'] == 4096
    assert row['gpu_bytes_sum'] == 5*2**20


def test_process_observer_does_not_accept_reused_pid(monkeypatch):
    monkeypatch.setattr(campaign, 'process_tree', lambda root: {100})
    monkeypatch.setattr(campaign, 'process_start', lambda pid: 'new-start')
    monkeypatch.setattr(campaign.subprocess, 'check_output', lambda *a, **kw: '200, 5 MiB')
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **kw:
                        'VmRSS: 0 kB\n' if path.name=='status' else 'read_bytes: 0\n')
    row = campaign.observe(100, {200: 'old-start'})
    assert row['unexpected_gpu_pids'] == [200]


def test_child_cleanup_refuses_foreign_process_group(monkeypatch):
    from types import SimpleNamespace
    proc = SimpleNamespace(pid=100, poll=lambda: None)
    signals = []
    monkeypatch.setattr(campaign.os, 'getpgid', lambda pid: 99)
    monkeypatch.setattr(campaign.os, 'killpg', lambda *args: signals.append(args))
    with pytest.raises(RuntimeError, match='not owned'):
        campaign.stop_owned_child(proc)
    assert not signals


def test_child_cleanup_signals_only_its_owned_group(monkeypatch):
    from types import SimpleNamespace
    waits, signals = [], []
    proc = SimpleNamespace(pid=100, poll=lambda: None, wait=lambda **kw: waits.append(kw))
    monkeypatch.setattr(campaign.os, 'getpgid', lambda pid: 100)
    monkeypatch.setattr(campaign.os, 'killpg', lambda *args: signals.append(args))
    campaign.stop_owned_child(proc)
    assert signals == [(100, campaign.signal.SIGTERM)]
    assert waits == [{'timeout': 30}]


def test_optional_io_refusal_preserves_required_memory_observation(monkeypatch):
    monkeypatch.setattr(campaign, 'process_tree', lambda root: {100})
    monkeypatch.setattr(campaign, 'process_start', lambda pid: 'same-start')
    monkeypatch.setattr(campaign.subprocess, 'check_output', lambda *a, **kw: '100, 5 MiB')
    def read(path, *args, **kwargs):
        if path.name == 'io':
            raise PermissionError('short-lived helper')
        return 'Name: helper\nState: R (running)\nVmRSS: 2 kB\nVmHWM: 3 kB\n'
    monkeypatch.setattr(Path, 'read_text', read)
    row = campaign.observe(100, {})
    assert row['host_rss_sum'] == 2048
    assert row['gpu_bytes_sum'] == 5*2**20
    assert not row['unexpected_gpu_pids']
    assert row['processes'][0]['read_bytes'] is None
    assert 'PermissionError' in row['processes'][0]['io_observation_error']


def test_required_rss_refusal_still_stops_the_observer(monkeypatch):
    monkeypatch.setattr(campaign, 'process_tree', lambda root: {100})
    monkeypatch.setattr(campaign, 'process_start', lambda pid: 'same-start')
    def read(path, *args, **kwargs):
        raise PermissionError('required status unavailable')
    monkeypatch.setattr(Path, 'read_text', read)
    with pytest.raises(PermissionError, match='required status'):
        campaign.observe(100, {})


def test_missing_live_rss_is_not_counted_as_zero(monkeypatch):
    monkeypatch.setattr(campaign, 'process_tree', lambda root: {100})
    monkeypatch.setattr(campaign, 'process_start', lambda pid: 'same-start')
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **kw: 'State: R (running)\n')
    with pytest.raises(RuntimeError, match='required RSS unavailable'):
        campaign.observe(100, {})
