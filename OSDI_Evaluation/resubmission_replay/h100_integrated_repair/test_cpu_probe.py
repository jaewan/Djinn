"""Tiny CPU fixtures only; these tests never launch the 250 MiB acquisition."""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.h100_integrated_repair import cpu_probe as probe


def independent_fixture(shape):
    return torch.tensor([(index % 65521-32760)/128
                         for index in range(__import__('math').prod(shape))],
                        dtype=torch.float32).reshape(shape)


def test_real_tiny_separate_process_pair_owns_all_outputs_through_close(monkeypatch, tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.delenv('DJINN_TRAFFIC_RECEIPTS_PATH',raising=False)
    shape = (1,8,32)
    episodes = [{'name':'tiny_A','variant':'A','warmup':False},
                {'name':'tiny_B','variant':'B','warmup':False}]
    out = tmp_path/'capture'
    assert probe.acquire(out,shape=shape,tiny_episodes=episodes) == 0
    report = json.loads((out/'report.json').read_text())
    assert report['completed'] and report['all_owned_children_reaped']
    assert all(row['exit_code']==0 and not row['terminated'] for row in report['cleanup'])
    workers = json.loads((out/'workers.json').read_text())
    sender_pid = workers['sender']['worker']['resources']['pid']
    client_pid = workers['client']['worker']['resources']['pid']
    assert sender_pid != client_pid and sender_pid != __import__('os').getpid()
    expected = independent_fixture(shape)
    for episode in report['episodes']:
        assert episode['client']['five_outputs_live_after_close']
        assert episode['validation']['complete_values_compared'] == 5*expected.numel()
        assert episode['validation']['complete_values_equal']
        assert episode['validation']['independent_storage']
        assert len(episode['client']['rows']) == len(episode['sender']['rows']) == 5
        assert episode['client']['ended_ns'] < episode['validation']['persistence_finished_ns']
        for row in episode['client']['rows']:
            assert sum(row['partition_ms'].values()) == pytest.approx(row['client_total_ms'])
            assert row['resources_after']['pid'] == client_pid
        for row in episode['sender']['rows']:
            assert row['prepare_serialize_ms']+row['bounded_send_ms']+row['connection_close_ms'] == pytest.approx(row['sender_total_ms'])
            assert row['resources_after']['pid'] == sender_pid
            assert row['transport']['bytes'] == row['body_bytes']+9
        loaded = [torch.load(out/episode['episode']['name']/row['file'],weights_only=True)
                  for row in episode['validation']['outputs']]
        assert len(loaded)==5 and all(torch.equal(value,expected) for value in loaded)
        loaded[0].zero_()
        assert all(torch.equal(value,expected) for value in loaded[1:])
    assert report['episodes'][0]['client']['rows'][0]['body_bytes'] == report['episodes'][1]['client']['rows'][0]['body_bytes']
    probe.evidence.verify(out)


def test_fixture_and_real_codec_bytes_are_exact():
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    value = probe.make_fixture((1,8,32))
    assert torch.equal(value,independent_fixture(value.shape))
    legacy = Codec.serialize_execute_response(value,probe.METRICS)
    segments = Codec.serialize_execute_response_segments(value,probe.METRICS)
    assert b''.join(segments.parts) == legacy
    actual, metrics, status, message = Codec.deserialize_execute_response(legacy)
    assert torch.equal(actual,value) and metrics==probe.METRICS and status=='success' and message is None
    assert actual.data_ptr() != value.data_ptr()


def test_failed_numerical_validation_preserves_all_full_outputs(tmp_path):
    shape = (1,2,3)
    outputs = [probe.make_fixture(shape) for _ in range(5)]
    outputs[-1].reshape(-1)[-1] += 1
    with pytest.raises(ValueError,match='complete result differs'):
        probe.validate_and_persist(outputs,shape,tmp_path)
    assert len(list(tmp_path.glob('client_output_*.pt'))) == 5
    assert torch.equal(torch.load(tmp_path/'client_output_4.pt',weights_only=True),outputs[-1])


def test_full_shape_and_prospective_order_cannot_be_weakened(tmp_path):
    assert [row['variant'] for row in probe.EPISODES if row['warmup']] == ['A','B']
    assert [row['variant'] for row in probe.EPISODES if not row['warmup']] == ['A','B','B','A']
    assert probe.RESPONSES==5
    with pytest.raises(ValueError,match='tiny geometry'):
        probe.acquire(tmp_path/'too_big',shape=probe.FULL_SHAPE)
    with pytest.raises(ValueError,match='fixed shape'):
        probe.acquire(tmp_path/'wrong_full',full_size=True,shape=(1,2,3))
    with pytest.raises(ValueError,match='cannot be changed'):
        probe.acquire(tmp_path/'wrong_order',full_size=True,tiny_episodes=[])


def test_full_acquisition_refuses_dirty_commit_before_starting_workers(monkeypatch,tmp_path):
    repository = tmp_path/'repo'; repository.mkdir()
    subprocess.run(['git','init','-q'],cwd=repository,check=True)
    (repository/'fixture').write_text('original')
    subprocess.run(['git','add','fixture'],cwd=repository,check=True)
    subprocess.run(['git','-c','user.name=CPU probe test','-c','user.email=cpu-probe@example.invalid',
                    'commit','-qm','fixture'],cwd=repository,check=True)
    original = probe.source_identity
    assert original(require_clean=True,repo=repository)['clean']
    (repository/'fixture').write_text('modified')
    assert not original(require_clean=False,repo=repository)['clean']
    monkeypatch.setattr(probe,'source_identity',lambda *,require_clean: original(require_clean=require_clean,repo=repository))
    out = tmp_path/'must_not_start'
    with pytest.raises(RuntimeError,match='clean committed HEAD'):
        probe.acquire(out,full_size=True)
    assert not out.exists()


def test_owned_stalled_child_is_reaped_with_bounded_cleanup():
    child = subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
    started = time.monotonic()
    try:
        result = probe.stop_owned_process(child,grace=.2)
        assert result['terminated'] and result['exit_code'] is not None
        assert child.poll() is not None and time.monotonic()-started < 1
    finally:
        if child.poll() is None:
            child.kill(); child.wait(timeout=1)


def test_cpu_isolation_gate_detects_unexpected_busy_process():
    before = {'at':1.,'processes':{8:{'pid':8,'name':'busy','created':10.,'cpu_seconds':2.}}}
    after = {'at':2.,'processes':{8:{'pid':8,'name':'busy','created':10.,'cpu_seconds':2.5}}}
    assert probe.active_cpu_jobs(before,after,excluded=set())[0]['pid']==8
    assert probe.active_cpu_jobs(before,after,excluded={8})==[]


def test_enabled_receipts_refuse_before_capture(monkeypatch,tmp_path):
    monkeypatch.setenv('DJINN_TRAFFIC_RECEIPTS_PATH','test-only')
    with pytest.raises(RuntimeError,match='disabled traffic receipts'):
        probe.acquire(tmp_path/'refused')
    assert not (tmp_path/'refused').exists()
