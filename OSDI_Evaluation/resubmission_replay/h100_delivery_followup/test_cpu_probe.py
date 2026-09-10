"""Tiny separate-process and instrumentation regressions; no full acquisition."""
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from OSDI_Evaluation.resubmission_replay.h100_delivery_followup import cpu_probe as probe
from OSDI_Evaluation.resubmission_replay.h100_integrated_repair import cpu_probe as original


def test_prospective_matrix_and_bounds():
    assert [e['variant'] for e in probe.EPISODES if e['warmup']] == list('BSMP')
    assert [e['variant'] for e in probe.EPISODES if not e['warmup']] == list('BSMPPMSB')
    assert len(probe.EPISODES)*original.RESPONSES == 60
    assert probe.VARIANTS['S']['chunk_bytes'] == 65536
    assert probe.VARIANTS['S']['low_bytes'] == 16384
    payload = 1*2048*32000*4
    assert payload//probe.VARIANTS['S']['chunk_bytes'] == 4000 > 2048
    assert probe.MAX_WRITES > 4000+32
    for policy in probe.VARIANTS.values():
        assert policy['max_queue_bytes'] == policy['high_bytes']+policy['chunk_bytes']+9


def test_protocol_globals_restore_even_on_failure():
    before = {key:getattr(original,key) for key in
              ('MODULE','SCHEMA','EPISODES','ObservedWriter','owned_request','usage','SOURCES')}
    with pytest.raises(ValueError,match='sentinel'):
        with probe.configured_protocol():
            assert original.MODULE == probe.MODULE
            with pytest.raises(RuntimeError,match='already configured'):
                with probe.configured_protocol():
                    pass
            raise ValueError('sentinel')
    assert all(getattr(original,key) is value for key,value in before.items())


def test_sender_policy_restores_on_error():
    from djinn.wire import response_framing as framing
    before = (framing.RESPONSE_CHUNK_BYTES,framing.RESPONSE_WRITE_HIGH_WATER,
              framing.RESPONSE_WRITE_LOW_WATER,framing.RESPONSE_MAX_QUEUED_BYTES)
    with pytest.raises(ValueError,match='sentinel'):
        with probe.prepare_variant('S','sender') as record:
            assert framing.RESPONSE_CHUNK_BYTES == 65536
            assert framing.RESPONSE_MAX_QUEUED_BYTES == 131081
            raise ValueError('sentinel')
    assert record['restored'] and not record['foreign_change']
    assert before == (framing.RESPONSE_CHUNK_BYTES,framing.RESPONSE_WRITE_HIGH_WATER,
                      framing.RESPONSE_WRITE_LOW_WATER,framing.RESPONSE_MAX_QUEUED_BYTES)


@pytest.mark.parametrize('size', [1,4096,4097,8192,8193])
def test_sparse_touch_covers_real_unaligned_pages_and_last_byte(size):
    raw = np.full(size+113,127,dtype=np.uint8)
    view = memoryview(raw)[37:37+size]
    address = raw.ctypes.data+37
    record = probe.touch_pages(view,address)
    touched = set(range(0,size,4096)) | {size-1}
    assert record['logical_touch_writes'] == len(touched)
    assert record['last_payload_byte_touched']
    assert set(np.flatnonzero(raw[37:37+size] == 0)) == touched
    expected_pages = set(range(address//4096,(address+size-1)//4096+1))
    assert {(address+offset)//4096 for offset in touched} == expected_pages
    assert record['intersected_os_pages'] == len(expected_pages)
    assert np.all(raw[:37] == 127) and np.all(raw[37+size:] == 127)


def test_failed_request_drops_unpublished_buffer_and_restores_helpers(monkeypatch):
    from djinn.wire import owned_response
    before = (owned_response.allocate_tensor_buffer,owned_response.receive_into)
    async def failed(address,request):
        owned_response.allocate_tensor_buffer((1,8,32),torch.float32)
        raise EOFError('deliberate incomplete response')
    monkeypatch.setattr(probe,'_ORIGINAL_OWNED_REQUEST',failed)
    with probe.prepare_variant('P','client') as policy:
        with pytest.raises(EOFError,match='incomplete response'):
            asyncio.run(probe.owned_request('unused',b'{}'))
        assert probe._ACTIVE_CLIENT['buffer'] is None
    assert probe._ACTIVE_CLIENT is None
    assert before == (owned_response.allocate_tensor_buffer,owned_response.receive_into)
    assert policy['restored'] and not policy['foreign_change']


def test_real_all_variants_keep_final_outputs_and_nested_prefault_timing(monkeypatch,tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.delenv('DJINN_TRAFFIC_RECEIPTS_PATH',raising=False)
    # All four warmups and both ordered observations run at tiny geometry.
    out = tmp_path/'capture'
    # 260 KiB is below the 1 MiB development cap and exercises a final partial
    # chunk for both S and M, instead of making every policy send one tiny view.
    shape = (1,65,1024)
    assert probe.acquire(out,shape=shape,tiny_episodes=list(probe.EPISODES)) == 0
    report = json.loads((out/'report.json').read_text())
    config = json.loads((out/'configuration.json').read_text())
    assert config['schema'] == probe.SCHEMA and config['episodes'] == list(probe.EPISODES)
    assert config['variant_descriptions'] == probe.DESCRIPTIONS
    assert report['completed'] and report['all_owned_children_reaped']
    assert all(row['exit_code']==0 and not row['terminated'] for row in report['cleanup'])
    elements = 65*1024
    payload_bytes = elements*4
    expected = torch.tensor([(index%65521-32760)/128 for index in range(elements)],dtype=torch.float32).reshape(shape)
    observed_write_counts = {}
    assert len(report['episodes']) == 12
    for episode in report['episodes']:
        variant = episode['episode']['variant']
        client, sender = episode['client'],episode['sender']
        pointers = client['storage_pointers_before_close']
        assert len(set(pointers)) == 5 and pointers == client['storage_pointers_after_close']
        assert [row['geometry']['storage_pointer'] for row in client['rows']] == pointers
        assert client['five_outputs_live_after_close']
        for side in (client,sender):
            assert side['variant_policy']['variant'] == variant
            assert side['variant_policy']['restored'] and not side['variant_policy']['foreign_change']
        for row in client['rows']:
            phases = row['phase_observations']
            allocation, receive, touch = phases['allocation'],phases['payload_receive'],phases['prefault']
            assert allocation['payload_bytes'] == receive['payload_bytes'] == payload_bytes
            assert row['started_ns'] <= allocation['started_ns'] < allocation['ended_ns'] <= receive['started_ns'] < receive['ended_ns'] <= row['ended_ns']
            assert row['partition_ms']['final_tensor_allocation'] >= allocation['wall_ms']
            assert sum(row['partition_ms'].values()) == pytest.approx(row['client_total_ms'])
            assert ('voluntary_context_switches' in receive['resource_delta'])
            if variant == 'P':
                assert allocation['started_ns'] <= touch['started_ns'] < touch['ended_ns'] <= allocation['ended_ns']
                assert touch['last_payload_byte_touched'] and row['page_touch_ms'] > 0
                assert row['page_touch_writes'] == 66
            else:
                assert touch is None and row['page_touch_ms'] == 0 and row['page_touch_writes'] == 0
        for row in sender['rows']+[sender['close']]:
            observed = row['transport']
            assert observed['policy'] == probe.VARIANTS[variant]
            assert observed['bytes'] == row['body_bytes']+9
            assert observed['logical_transport_appended_bytes']+observed['direct_attempt_accepted_bytes'] == observed['bytes']
            assert observed['drains'] == observed['writes']+2
            assert observed['peak_queue_bytes'] <= probe.VARIANTS[variant]['max_queue_bytes']
            assert observed['write_wall_ns'] >= 0 and observed['drain_process_cpu_ns'] >= 0
            assert observed['max_writes'] == 16384
            assert 'voluntary_context_switches' in row['resource_delta']
        observed_write_counts[variant] = sender['rows'][0]['transport']['writes']
        assert all(value is None for value in client['close']['phase_observations'].values())
        outputs = [torch.load(out/episode['episode']['name']/entry['file'],weights_only=True)
                   for entry in episode['validation']['outputs']]
        assert len(outputs)==5 and all(torch.equal(value,expected) for value in outputs)
        outputs[0].zero_()
        assert all(torch.equal(value,expected) for value in outputs[1:])
    assert observed_write_counts['S'] > observed_write_counts['M'] > observed_write_counts['B']
    assert observed_write_counts['B'] == observed_write_counts['P']
    assert original.EPISODES != probe.EPISODES


def test_full_plan_and_source_gate_cannot_be_bypassed(monkeypatch,tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError,match='cannot be changed'):
        probe.acquire(tmp_path/'wrong_order',full_size=True,tiny_episodes=[])
    monkeypatch.setattr(probe,'_ORIGINAL_SOURCE_IDENTITY',lambda **kw: (_ for _ in ()).throw(RuntimeError('dirty frozen source')))
    with pytest.raises(RuntimeError,match='dirty frozen source'):
        probe.acquire(tmp_path/'dirty',full_size=True)
    assert not (tmp_path/'dirty').exists()


def test_recorded_asyncio_sources_are_actual_files():
    value = probe.source_identity(require_clean=False)
    modules = value['asyncio_implementation']
    assert {row['module'] for row in modules} == {'asyncio.selector_events','asyncio.streams'}
    assert all(Path(row['file']).is_file() and len(row['sha256'])==64 for row in modules)
