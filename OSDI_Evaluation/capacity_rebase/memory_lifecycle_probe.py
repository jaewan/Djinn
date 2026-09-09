#!/usr/bin/env python3
"""Request-boundary memory probe layered on the qualified public ring harness.

Pass the normal ring_layout_pilot arguments. --fresh-streams is a diagnostic
counterfactual: select a pool stream before each real executor call, retaining
the current production ordering rules. It is NOT a reconstruction of old HEAD.
Default is unchanged production stream reuse. No per-request cache clearing.
For small models set GENIE_VMU_RING_THRESHOLD=0.001 explicitly to force the
streaming route; a small ring size alone does not select that route.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import ring_layout_pilot as pilot

PROBE = r'''
import os, threading
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.server import DjinnServer
_real_execute = HybridExecutor.execute_with_lazy_outputs
_real_close = DjinnServer._close_session_resources
_last_stream = None

def _memory(stage, sid, stream=None, **extra):
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    row = dict(stage=stage, session_id=sid, monotonic=time.monotonic(),
               thread=threading.get_ident(), native_stream=stream,
               allocated=torch.cuda.memory_allocated(),
               reserved=torch.cuda.memory_reserved(), free=free, total=total,
               active=stats.get('active_bytes.all.current'),
               inactive_split=stats.get('inactive_split_bytes.all.current'),
               segments=stats.get('segment.all.current'),
               alloc_retries=stats.get('num_alloc_retries'),
               oom_count=stats.get('num_ooms'), **extra)
    print('LIFECYCLE_MEMORY=' + json.dumps(row), flush=True)

async def _execute(self, model, inputs, session_id=None, **kwargs):
    global _last_stream
    if FRESH_STREAMS:
        self.stream_compute = torch.cuda.Stream()
    _last_stream = int(self.stream_compute.cuda_stream)
    _memory('before_execute', session_id, _last_stream)
    result = await _real_execute(self, model, inputs, session_id=session_id, **kwargs)
    _memory('after_execute', session_id, _last_stream)
    return result

async def _close(self, session_id):
    _memory('before_close', session_id, _last_stream)
    result = await _real_close(self, session_id)
    from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
    present = session_id in get_kv_session_manager()._sessions
    _memory('after_close', session_id, _last_stream,
            kv_session_present=present, close_result=result)
    return result

HybridExecutor.execute_with_lazy_outputs = _execute
DjinnServer._close_session_resources = _close
print('MEMORY_PROBE_CONFIG=' + json.dumps(dict(
    fresh_streams=FRESH_STREAMS, torch_version=torch.__version__,
    workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
    ring_threshold=os.environ.get('GENIE_VMU_RING_THRESHOLD'),
    allocator_config=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
    boundaries_synchronized=True, no_per_request_empty_cache=True)), flush=True)
'''


def main():
    fresh = '--fresh-streams' in sys.argv
    if fresh:
        sys.argv.remove('--fresh-streams')
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    original_capture = pilot.capture_source

    def capture(target):
        hashes = original_capture(target)
        src = Path(__file__).resolve()
        rel = src.relative_to(pilot.REPO)
        dst = target / 'executed_source' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        hashes[str(rel)] = pilot.digest(src)
        return hashes

    pilot.capture_source = capture
    pilot.WORKER_PROBE += '\nFRESH_STREAMS = ' + repr(fresh) + '\n' + PROBE
    result = pilot.main()
    # Keep raw worker observations. A summary is descriptive, not a leak proof.
    manifest = json.loads((out / 'manifest.json').read_text())
    logs = list((out / 'logs').rglob('*worker*.log'))
    rows = []
    for log in logs:
        rows.extend(json.loads(line.split('LIFECYCLE_MEMORY=', 1)[1])
                    for line in log.read_text().splitlines() if 'LIFECYCLE_MEMORY=' in line)
    if not rows:
        raise RuntimeError('missing lifecycle observations')
    closed = [r for r in rows if r['stage'] == 'after_close']
    calls = json.loads((out / 'calls.json').read_text())
    expected = {c['request']['session_id'] for c in calls}
    observed = {r['session_id'] for r in closed}
    if not expected <= observed or any(r['kv_session_present'] for r in closed):
        raise RuntimeError('missing close observation or remaining KV session')
    summary = dict(
        status=manifest['status'], fresh_streams=fresh,
        note='Descriptive finite run; does not prove absence of all leaks.',
        execution_count=sum(r['stage'] == 'before_execute' for r in rows),
        native_stream_count=len({r['native_stream'] for r in rows if r['native_stream'] is not None}),
        close_count=len(closed),
        after_close_allocated=[r['allocated'] for r in closed],
        after_close_reserved=[r['reserved'] for r in closed],
        after_close_free=[r['free'] for r in closed],
    )
    (out / 'lifecycle_memory.json').write_text(json.dumps(rows, indent=2))
    (out / 'memory_summary.json').write_text(json.dumps(summary, indent=2))
    hashes = {str(p.relative_to(out)): pilot.digest(p) for p in out.rglob('*')
              if p.is_file() and p.name != 'SHA256.json'}
    (out / 'SHA256.json').write_text(json.dumps(hashes, indent=2, sort_keys=True))
    print(json.dumps(summary))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
