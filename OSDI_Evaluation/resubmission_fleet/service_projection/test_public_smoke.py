"""CPU structural checks of the actual acquisition sequence and decoder tap."""
import asyncio
import copy
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_smoke as smoke


class FakeIO:
    """Transport responses only; no model, generation, or GPU implementation."""
    def __init__(self, bad_park=False):
        self.active_sessions = set()
        self.sessions, self.host = {}, {}
        self.calls, self.events = [], []
        self.bad_park = bad_park

    async def request(self, label, sid, sent, full, hints, **metadata):
        if len(self.active_sessions) != 1:
            raise AssertionError('more than one session alive')
        self.calls.append(dict(label=label, sid=sid, sent=sent, full=full, hints=hints, **metadata))
        self.events.append(('request', label))
        generated = [101, 102] if metadata['kind'] == 'long' else [42]
        self.sessions[sid] = dict(cache_len=len(full) + len(generated) - 1,
            device_bytes=(len(full) + len(generated) - 1) * smoke.KV_BYTES_PER_TOKEN,
            kv_resident=True, is_swapped=False)
        return {'metrics': {'generation': {'generated_ids': generated, 'pending_suffix': generated[-1:],
            'cached_generated_tokens': len(generated) - 1,
            'stop_reason': 'eos' if metadata['kind'] == 'eos' else 'max_new_tokens'}}}

    async def observe(self, tag):
        self.events.append(('observe', tag))
        result = copy.deepcopy({'sessions': self.sessions, 'host_mappings': self.host})
        if tag.endswith(':parked') and self.bad_park:
            next(iter(result['sessions'].values()))['device_bytes'] = 1
        return result

    async def phase(self, sid, phase):
        self.events.append(('phase', phase))
        session = self.sessions[sid]
        if phase == 'IO_WAIT':
            self.host[sid] = session['device_bytes']
            session.update(cache_len=None, device_bytes=0, kv_resident=False, is_swapped=True)
        else:
            size = self.host.pop(sid)
            session.update(cache_len=size // smoke.KV_BYTES_PER_TOKEN, device_bytes=size,
                           kv_resident=True, is_swapped=False)

    async def close(self, sid):
        self.events.append(('close', sid))
        self.sessions.pop(sid, None)
        self.host.pop(sid, None)
        self.active_sessions.discard(sid)
        await self.observe(sid + ':closed')


class PublicSmokeTests(unittest.TestCase):
    def test_fixed_ten_calls_use_received_pending_token_and_explicit_optin(self):
        io = FakeIO()
        case = {'id': 'r9r-s000', 'prompt_ids': list(range(8192)), 'tool_ids': list(range(8))}
        asyncio.run(smoke.acquire(io, case, 'cpu'))
        self.assertEqual([row['label'] for row in io.calls], list(smoke.CALL_LABELS))
        self.assertEqual(io.active_sessions, set())
        self.assertEqual(len({row['sid'] for row in io.calls}), 8)
        for row in io.calls:
            if row['arm'] == 'optin':
                self.assertEqual(row['hints']['generation_projection'], smoke.MODE)
            else:
                self.assertNotIn('generation_projection', row['hints'])
            if row['kind'] == 'long' and row['visit'] == 1:
                self.assertEqual(row['sent'], [102] + case['tool_ids'])
                self.assertEqual(row['full'], case['prompt_ids'] + [101, 102] + case['tool_ids'])
            if row['kind'] == 'eos':
                self.assertEqual(row['hints']['eos_token_id'], 42)
                self.assertEqual(row['hints']['max_new_tokens'], 2)
                self.assertIs(row['hints']['stop_on_eos'], True)
            if row['kind'] == 'forward':
                self.assertNotIn('use_generate', row['hints'])
                self.assertNotIn('generation_response', row['hints'])
                self.assertEqual(len(row['sent']), 32)
        first_end = io.events.index(('close', 'r9u-cpu-ordinary'))
        self.assertLess(first_end, io.events.index(('request', 'optin_v0')))
        self.assertEqual(io.events[:9], [('request', 'ordinary_v0'), ('observe', 'r9u-cpu-ordinary:first'),
            ('phase', 'IO_WAIT'), ('observe', 'r9u-cpu-ordinary:parked'), ('phase', 'COMPUTE'),
            ('observe', 'r9u-cpu-ordinary:restored'), ('request', 'ordinary_v1'),
            ('observe', 'r9u-cpu-ordinary:continued'), ('close', 'r9u-cpu-ordinary')])

    def test_bad_observed_park_stops_before_restore_or_next_arm_and_closes(self):
        io = FakeIO(bad_park=True)
        case = {'prompt_ids': list(range(8192)), 'tool_ids': list(range(8))}
        with self.assertRaisesRegex(RuntimeError, 'placement/boundary'):
            asyncio.run(smoke.acquire(io, case, 'cpu'))
        self.assertEqual([row['label'] for row in io.calls], ['ordinary_v0'])
        self.assertIn(('observe', 'r9u-cpu-ordinary:parked'), io.events)
        self.assertNotIn(('phase', 'COMPUTE'), io.events)
        self.assertEqual(io.active_sessions, set())

    def test_decoder_tap_saves_complete_original_tuple_and_restores_method(self):
        import torch
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as serializer
        with tempfile.TemporaryDirectory(prefix='r9u-decode-cpu-') as directory:
            out = Path(directory)
            capture = smoke.DecodedCapture(out, smoke.Journal(out / 'events.jsonl'))
            descriptor = serializer.__dict__['deserialize_execute_response']
            tensor = torch.arange(6).reshape(1, 2, 3)
            metrics = {'nested': {'past_key_values': 'must-be-found'}, 'generation': {'generated_ids': [1, 2]}}
            wire = serializer.serialize_execute_response(tensor, metrics, status='success', message='retained-message')
            with capture.installed():
                capture.active_label = 'cpu'
                decoded = serializer.deserialize_execute_response(wire)
            self.assertIs(serializer.__dict__['deserialize_execute_response'], descriptor)
            self.assertEqual(len(capture.records), 1)
            record = capture.records[0]
            self.assertEqual(record['kv_hits'], ['/1/nested/past_key_values'])
            saved = torch.load(out / record['file'], weights_only=True, map_location='cpu')
            self.assertTrue(torch.equal(saved[0], tensor))
            self.assertEqual(saved[1:], (metrics, 'success', 'retained-message'))
            self.assertTrue(torch.equal(decoded[0], tensor))

    def test_missing_decoder_observation_cannot_be_clean_even_with_public_tensor(self):
        import torch
        class Manager:
            async def execute_model(self, *args, **kwargs):
                return torch.ones(1, 2, 3), {}
        with tempfile.TemporaryDirectory(prefix='r9u-response-cpu-') as directory:
            out = Path(directory)
            capture = smoke.DecodedCapture(out, smoke.Journal(out / 'events.jsonl'))
            client = smoke.PublicClient(out, types.SimpleNamespace(config=types.SimpleNamespace(vocab_size=3)),
                                         Manager(), None, capture)
            with patch.object(smoke, 'emit_child_event'):
                with self.assertRaisesRegex(RuntimeError, 'exactly one observed binary response'):
                    asyncio.run(client.request('cpu', 'r9u-cpu', [1, 2], [1, 2], {},
                                                kind='forward', arm='ordinary', visit=0))
            row = client.report['rows'][0]
            self.assertTrue(row['response_received'])
            self.assertEqual(row['decoded_responses'], [])
            self.assertTrue((out / row['returned_tensor']).is_file())
            self.assertIn('error', row)


if __name__ == '__main__':
    unittest.main()
