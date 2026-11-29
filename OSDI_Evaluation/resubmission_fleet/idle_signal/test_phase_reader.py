import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_phase_profile import attribute


def fixture():
    client, spans = [], []
    for cycle in range(3):
        for agent in ('s000', 's001'):
            for phase in ('IO_WAIT', 'COMPUTE'):
                t = len(client)*1000
                client.append(dict(cycle=cycle, agent=agent, phase=phase, session_id=agent,
                    begin_ns=t, ack_ns=t+100, observation_end_ns=t+200))
                names = ['DjinnServer._handle_signal_phase',
                    'KVSessionManager.' + ('evict_kv_to_host' if phase == 'IO_WAIT' else 'restore_kv_from_host'),
                    'HostSwapPool.' + ('allocate_and_swap' if phase == 'IO_WAIT' else 'restore_and_copy')]
                for i, name in enumerate(names):
                    spans.append(dict(name=name, session_id=agent, phase=phase, success=True,
                        start_ns=t+10+i*10, end_ns=t+90-i*10, returned_bytes=8193*57344))
    return client, spans


@pytest.mark.parametrize('fault', [None, 'missing_client', 'missing_span', 'duplicate', 'bytes', 'phase', 'nesting', 'failed'])
def test_attribution_controls(fault):
    client, spans = fixture()
    if fault == 'missing_client': client.pop()
    elif fault == 'missing_span': spans.pop()
    elif fault == 'duplicate': spans.append(spans[0])
    elif fault == 'bytes': spans[1]['returned_bytes'] = 0
    elif fault == 'phase': spans[0]['phase'] = 'other'
    elif fault == 'nesting': spans[2]['end_ns'] = 99
    elif fault == 'failed': spans[2]['success'] = False
    if fault:
        with pytest.raises(ValueError): attribute(client, spans)
    else:
        rows = attribute(client, spans)
        assert len(rows) == 12 and sum(not r['warmup'] for r in rows) == 8
        assert rows[0]['server_ms'] < rows[0]['client_ack_ms']


@pytest.mark.parametrize('fault', [None, 'missing_fence', 'wrong_session', 'escaped_join'])
def test_fence_attribution(fault):
    client, spans = fixture()
    for i, r in enumerate(client):
        t = i * 1000
        for name, begin, end in [('owned_thread.join', 21, 79),
            ('cuda.device_fence' if r['phase'] == 'IO_WAIT' else 'cuda.event_fence', 71, 75),
            ('gpu.guard_acquire', 11, 12)]:
            spans.append(dict(name=name, session_id=r['session_id'], start_ns=t+begin,
                end_ns=t+end, success=True))
    target = next(s for s in spans if s['name'] == 'cuda.device_fence')
    if fault == 'missing_fence': spans.remove(target)
    elif fault == 'wrong_session': target['session_id'] = 'unrelated'
    elif fault == 'escaped_join': target['end_ns'] = 85
    if fault:
        with pytest.raises(ValueError): attribute(client, spans, fences=True)
    else:
        rows = attribute(client, spans, fences=True)
        assert rows[0]['after_fence_to_join_ms'] == 4/1e6
