"""CPU virtual-clock characterization of the real parked-KV expiry path."""
import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from native_quality import REPO, prepare, write
from opportunity_screen import digest


async def probe():
    import torch
    from djinn.server.multi_tenant.kv_session_manager import KVSession, KVSessionManager
    from djinn.server.host_swap_pool_v2 import HostSwapPool, SwapMapping
    if torch.cuda.is_available():
        raise RuntimeError('run this CPU control with CUDA_VISIBLE_DEVICES empty')
    observations=[]
    for age,refresh in ((59,False),(60,False),(61,False),(61,True)):
        # Host-budget registration is not the subject of this test. No device,
        # pinned allocation, background task, or real elapsed idle is claimed.
        with patch('djinn.backend.runtime.unified_vmu.get_vmu',return_value=MagicMock()):
            pool=HostSwapPool(pool_size_gb=.001)
        manager=KVSessionManager();sid='parked-cpu-fixture';now=10000.0
        manager._sessions[sid]=KVSession(session_id=sid,gpu_id=0,kv_cache=None,
                                        last_access=now-age,bytes_used=16,is_swapped=True)
        pool.swapped_sessions[sid]=SwapMapping(session_id=sid,cpu_data=torch.zeros(4),
                                              size_bytes=16,gpu_device=0,timestamp=now-age)
        pool.stats['current_swapped_mb']=16/2**20
        with patch('djinn.server.host_swap_pool_v2.get_swap_pool',return_value=pool), \
             patch('djinn.server.multi_tenant.kv_session_manager.time.time',return_value=now):
            if refresh:await manager.get_or_create(sid,0)
            await manager._cleanup_idle_sessions()
        present=sid in manager._sessions;host_present=sid in pool.swapped_sessions
        expected=age<=60 or refresh
        if present!=expected or host_present!=expected:
            raise AssertionError((age,refresh,present,host_present,expected))
        observations.append(dict(age_seconds=age,refresh=refresh,session_present=present,
                                 host_image_present=host_present,cleanup_evictions=manager.stats['cleanup_evictions']))
    if torch.cuda.is_initialized():raise AssertionError('CPU probe initialized CUDA')
    return observations


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    result=prepare(a.out)
    try:
        result['observations']=asyncio.run(probe())
        paths=['djinn/server/multi_tenant/kv_session_manager.py','djinn/server/host_swap_pool_v2.py',
               'djinn/handlers/agent_handler.py','djinn/server/server.py']
        result['source']={}
        for relative in paths:
            path=REPO/relative;target=a.out/'executed_source'/relative
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
            result['source'][relative]=digest(path)
        result.update(completed=True,scope='real cleanup bodies, virtual time, CPU surrogate host tensor; no wire/placement claim')
    except BaseException as exc:
        result.update(completed=False,error=repr(exc));write(a.out,result);raise
    write(a.out,result);print(json.dumps(result['observations'],indent=2))


if __name__=='__main__':main()
