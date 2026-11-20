"""Large worker frames are assembled once, without whole-body read copies."""
import asyncio
import struct
import pytest
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.response_framing import RESPONSE_CHUNK_BYTES as CHUNK

@pytest.mark.asyncio
async def test_large_read_uses_bounded_chunks_and_one_owned_frame():
    body=b'x'*(3*CHUNK+17);frame=b'\x06'+struct.pack('>Q',len(body))+body
    class Reader:
        offset=0
        async def readexactly(self,n):
            assert n<=CHUNK,'whole-body temporary requested'
            out=frame[self.offset:self.offset+n];self.offset+=n
            return out
    server=WorkerSupervisor(public_host='127.0.0.1',public_port=0,child_arguments=[])
    result=await server._read_standard_reply(Reader())
    assert isinstance(result,bytearray) and result==frame

@pytest.mark.asyncio
async def test_large_truncated_frame_never_returns():
    reader=asyncio.StreamReader();reader.feed_data(b'\x06'+struct.pack('>Q',2*CHUNK)+b'x'*CHUNK);reader.feed_eof()
    server=WorkerSupervisor(public_host='127.0.0.1',public_port=0,child_arguments=[])
    with pytest.raises(asyncio.IncompleteReadError):await server._read_standard_reply(reader)

@pytest.mark.asyncio
async def test_oversize_frame_rejected_before_body_read():
    class Reader:
        calls=0
        async def readexactly(self,n):
            self.calls+=1
            assert self.calls==1
            return b'\x06'+struct.pack('>Q',1024**3+1)
    server=WorkerSupervisor(public_host='127.0.0.1',public_port=0,child_arguments=[])
    with pytest.raises(RuntimeError,match='invalid response length'):await server._read_standard_reply(Reader())
