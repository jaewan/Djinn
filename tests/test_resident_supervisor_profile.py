"""Supervisor observer preserves wire objects, descriptors, and bounded capture."""
import asyncio
import inspect
import json

import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.resident_profile import Observer


@pytest.mark.parametrize('descriptor', [staticmethod, classmethod])
def test_supervisor_observer_preserves_payload_and_descriptor(tmp_path, descriptor):
    payload = b'opaque response'
    class Supervisor:
        async def _read_standard_reply(self, reader):
            return payload
        @descriptor
        def _fatal_cuda_response(*args):
            assert args[-1] is payload
            return False
        async def _handle_connection(self, reader, writer):
            result = await self._read_standard_reply(reader)
            assert self._fatal_cuda_response(result) is False
            writer.write(result)
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        async def close(self):
            return 'closed'
    class Writer:
        def write(self, value):
            assert value is payload
        async def drain(self):
            return None
        def close(self):
            pass
        async def wait_closed(self):
            pass
    path = tmp_path / 'supervisor.json'
    observer = Observer(path).install_supervisor(Supervisor)
    assert isinstance(inspect.getattr_static(Supervisor, '_fatal_cuda_response'), descriptor)
    async def run():
        instance = Supervisor()
        await instance._handle_connection(None, Writer())
        assert not path.exists(), 'request must not dump spans'
        assert await instance.close() == 'closed'
    asyncio.run(run())
    report = json.loads(path.read_text())
    assert report['dropped'] == 0
    spans = {row['name']: row for row in report['rows']}
    assert spans['supervisor.backend_reply']['bytes'] == len(payload)
    assert spans['supervisor.public_write']['bytes'] == len(payload)
    assert all(row['end_ns'] >= row['start_ns'] for row in spans.values())
    parent = spans['supervisor.connection']['id']
    assert all(row['parent'] == parent for name, row in spans.items()
               if name != 'supervisor.connection')
    assert observer.parent.get() is None


def test_supervisor_observer_bounded_on_failure(tmp_path):
    class Supervisor:
        async def _read_standard_reply(self, reader):
            raise ValueError('injected failure')
        @staticmethod
        def _fatal_cuda_response(reply):
            return False
        async def _handle_connection(self, reader, writer):
            await self._read_standard_reply(reader)
        async def close(self):
            pass
    observer = Observer(tmp_path/'spans.json', limit=1).install_supervisor(Supervisor)
    async def run():
        with pytest.raises(ValueError, match='injected failure'):
            await Supervisor()._handle_connection(None, None)
        await Supervisor().close()
    asyncio.run(run())
    assert len(observer.rows) == 1 and observer.dropped == 1
    assert observer.rows[0]['end_ns'] is not None
    assert observer.parent.get() is None
