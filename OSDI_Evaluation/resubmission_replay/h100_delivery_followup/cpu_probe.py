"""Four fixed, experiment-local variants of production owning result delivery.

The existing integrated harness owns processes, timing endpoints, persistence,
validation and exclusion. This module changes only declared worker-local
policies and adds bounded scalar observations. It never changes runtime files.
"""
from __future__ import annotations

from contextlib import contextmanager
import asyncio
import hashlib
import inspect
import os
from pathlib import Path
import resource
import threading
import time

from OSDI_Evaluation.resubmission_replay.h100_integrated_repair import cpu_probe as base

MODULE = 'OSDI_Evaluation.resubmission_replay.h100_delivery_followup.cpu_probe'
SCHEMA = 'h100-delivery-followup-cpu-probe/1'
PAGE_STRIDE = 4096
MAX_WRITES = 16384
EPISODES = tuple(
    [{'name':'warmup_'+variant, 'variant':variant, 'warmup':True} for variant in 'BSMP']
    + [{'name':f'observed_{index}_{variant}', 'variant':variant, 'warmup':False}
       for index, variant in enumerate(('B','S','M','P','P','M','S','B'), 1)]
)
VARIANTS = {
    'B': {'chunk_bytes':1024**2, 'high_bytes':1024**2, 'low_bytes':256*1024, 'page_touch':False},
    'S': {'chunk_bytes':64*1024, 'high_bytes':64*1024, 'low_bytes':16*1024, 'page_touch':False},
    'M': {'chunk_bytes':256*1024, 'high_bytes':256*1024, 'low_bytes':64*1024, 'page_touch':False},
    'P': {'chunk_bytes':1024**2, 'high_bytes':1024**2, 'low_bytes':256*1024, 'page_touch':True},
}
for _policy in VARIANTS.values():
    _policy.update(max_queue_bytes=_policy['high_bytes']+_policy['chunk_bytes']+9,
                   max_writes=MAX_WRITES, page_touch_stride_bytes=PAGE_STRIDE)
DESCRIPTIONS = {
    name: {'algorithm':'production segments + bounded writer + final owning receipt', **policy}
    for name, policy in VARIANTS.items()
}
SOURCES = base.SOURCES + (
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/__init__.py',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/cpu_probe.py',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/test_cpu_probe.py',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/CPU_PROBE.md',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/PLAN.md',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/MECHANISM_REVIEW.md',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/audit.py',
    'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/test_audit.py',
)
_ORIGINAL_OWNED_REQUEST = base.owned_request
_ORIGINAL_SOURCE_IDENTITY = base.source_identity
_ORIGINAL_USAGE = base.usage
_ORIGINAL_USAGE_DELTA = base.usage_delta
_PROTOCOL_LOCK = threading.Lock()
_ACTIVE_CLIENT = None
_ACTIVE_SENDER = None


def usage():
    """Constant-size process counters; context switches are OS observations."""
    value = resource.getrusage(resource.RUSAGE_SELF)
    return {'user_seconds':value.ru_utime, 'system_seconds':value.ru_stime,
            'minor_faults':value.ru_minflt, 'major_faults':value.ru_majflt,
            'voluntary_context_switches':value.ru_nvcsw,
            'involuntary_context_switches':value.ru_nivcsw}


def complete_usage():
    values = _ORIGINAL_USAGE()
    current = resource.getrusage(resource.RUSAGE_SELF)
    values.update(voluntary_context_switches=current.ru_nvcsw,
                  involuntary_context_switches=current.ru_nivcsw)
    return values


def complete_usage_delta(before, after):
    values = _ORIGINAL_USAGE_DELTA(before,after)
    values.update({key:after[key]-before[key] for key in
                   ('voluntary_context_switches','involuntary_context_switches')})
    return values


def interval(started, before):
    after = usage()
    ended = time.perf_counter_ns()
    return {'started_ns':started, 'ended_ns':ended, 'wall_ms':(ended-started)/1e6,
            'resources_before':before, 'resources_after':after,
            'resource_delta':{key:after[key]-before[key] for key in before}}


def source_identity(*, require_clean, repo=base.REPO):
    value = _ORIGINAL_SOURCE_IDENTITY(require_clean=require_clean, repo=repo)
    # These two small implementation files establish what the synchronous
    # transport-buffer delta observes. No model/cache scan is performed.
    from asyncio import selector_events, streams
    value['asyncio_implementation'] = [
        {'module':module.__name__, 'file':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        for module in (selector_events, streams)
        for path in (Path(inspect.getsourcefile(module)).resolve(),)
    ]
    return value


def touch_pages(buffer, storage_address, *, stride=PAGE_STRIDE):
    """Write every intersected page without allocating a payload-sized helper."""
    import numpy as np
    if stride != PAGE_STRIDE or os.sysconf('SC_PAGE_SIZE') != PAGE_STRIDE:
        raise RuntimeError('the prospective page-touch diagnostic requires 4096-byte OS pages')
    raw = np.frombuffer(buffer, dtype=np.uint8)
    size = raw.size
    if size:
        raw[::stride] = 0
        extra = int((size-1) % stride != 0)
        if extra:
            raw[-1] = 0
        writes = (size-1)//stride+1+extra
        pages = (storage_address % stride+size+stride-1)//stride
    else:
        writes = pages = 0
    return {'payload_bytes':size, 'logical_touch_writes':writes,
            'intersected_os_pages':pages, 'storage_address_mod_page':storage_address % stride,
            'page_touch_stride_bytes':stride, 'os_page_size_bytes':stride,
            'last_payload_byte_touched':bool(size)}


@contextmanager
def prepare_variant(variant, role):
    """Bound changes to one serialized episode in an owned child process."""
    global _ACTIVE_CLIENT, _ACTIVE_SENDER
    if variant not in VARIANTS or role not in ('sender', 'client'):
        raise ValueError('unregistered delivery variant or role')
    policy = {'variant':variant, 'role':role, 'configured':dict(VARIANTS[variant]),
              'restored':False, 'foreign_change':False}
    if role == 'sender':
        from djinn.wire import response_framing as framing
        if _ACTIVE_SENDER is not None:
            raise RuntimeError('delivery sender variant already active')
        names = ('RESPONSE_CHUNK_BYTES', 'RESPONSE_WRITE_HIGH_WATER',
                 'RESPONSE_WRITE_LOW_WATER', 'RESPONSE_MAX_QUEUED_BYTES')
        original = {name:getattr(framing,name) for name in names}
        wanted = dict(zip(names, (VARIANTS[variant][key] for key in
                                  ('chunk_bytes','high_bytes','low_bytes','max_queue_bytes'))))
        policy['original'] = original
        try:
            for name, value in wanted.items():
                setattr(framing,name,value)
            _ACTIVE_SENDER = variant
            yield policy
        finally:
            policy['foreign_change'] = any(getattr(framing,name) != value for name,value in wanted.items())
            for name, value in original.items():
                setattr(framing,name,value)
            _ACTIVE_SENDER = None
            policy['restored'] = all(getattr(framing,name) == value for name,value in original.items())
            if policy['foreign_change'] or not policy['restored']:
                raise RuntimeError('delivery sender policy was modified during an episode')
        return

    import numpy  # prepare imports before the timed endpoint, never final storage
    from djinn.wire import owned_response
    if _ACTIVE_CLIENT is not None:
        raise RuntimeError('delivery client variant already active')
    original_allocate, original_receive = owned_response.allocate_tensor_buffer, owned_response.receive_into
    state = {'variant':variant, 'allocation':None, 'prefault':None, 'payload_receive':None, 'buffer':None}

    def allocated(shape, dtype):
        if state['allocation'] is not None:
            raise RuntimeError('one independent final allocation per component response required')
        started, before = time.perf_counter_ns(), usage()
        tensor, buffer = original_allocate(shape,dtype)
        size, address = len(buffer), tensor.untyped_storage().data_ptr()
        if VARIANTS[variant]['page_touch']:
            touch_start, touch_before = time.perf_counter_ns(), usage()
            touched = touch_pages(buffer,address)
            state['prefault'] = {**interval(touch_start,touch_before), **touched}
        page = os.sysconf('SC_PAGE_SIZE')
        state['allocation'] = {
            **interval(started,before), 'payload_bytes':size,
            'storage_address_mod_page':address % page, 'os_page_size_bytes':page,
            'intersected_os_pages':(address % page+size+page-1)//page if size else 0,
            'logical_touch_writes':0 if state['prefault'] is None else state['prefault']['logical_touch_writes'],
            'page_touch_stride_bytes':PAGE_STRIDE,
        }
        state['buffer'] = buffer
        return tensor, buffer

    async def received(loop, sock, destination, *, digest=None):
        if destination is not state['buffer']:
            return await original_receive(loop,sock,destination,digest=digest)
        if state['payload_receive'] is not None:
            raise RuntimeError('component payload receipt repeated')
        started, before = time.perf_counter_ns(), usage()
        await original_receive(loop,sock,destination,digest=digest)
        state['payload_receive'] = {**interval(started,before), 'payload_bytes':len(destination)}

    try:
        owned_response.allocate_tensor_buffer = allocated
        owned_response.receive_into = received
        _ACTIVE_CLIENT = state
        yield policy
    finally:
        policy['foreign_change'] = (owned_response.allocate_tensor_buffer is not allocated
                                    or owned_response.receive_into is not received)
        owned_response.allocate_tensor_buffer, owned_response.receive_into = original_allocate, original_receive
        state['buffer'] = None
        _ACTIVE_CLIENT = None
        policy['restored'] = (owned_response.allocate_tensor_buffer is original_allocate
                              and owned_response.receive_into is original_receive)
        if policy['foreign_change'] or not policy['restored']:
            raise RuntimeError('delivery client policy was modified during an episode')


async def owned_request(address, request):
    if _ACTIVE_CLIENT is None:
        raise RuntimeError('component client variant is not installed')
    state = _ACTIVE_CLIENT
    for key in ('allocation','prefault','payload_receive','buffer'):
        state[key] = None
    started, before = time.perf_counter_ns(), usage()
    try:
        result, metrics, status, message, row = await _ORIGINAL_OWNED_REQUEST(address,request)
        row['request_usage'] = interval(started,before)
        row['phase_observations'] = {key:state[key] for key in ('allocation','prefault','payload_receive')}
        row['variant'] = state['variant']
        # The phase's time and faults are nested in final allocation and full
        # request timing. They are not an extra additive client partition.
        row['page_touch_ms'] = 0.0 if state['prefault'] is None else state['prefault']['wall_ms']
        row['page_touch_writes'] = 0 if state['prefault'] is None else state['prefault']['logical_touch_writes']
        return result, metrics, status, message, row
    finally:
        state['buffer'] = None


class ObservedWriter(base.ObservedWriter):
    """Bounded aggregate diagnostics; no per-chunk records or tensor retention."""
    def __init__(self, writer):
        super().__init__(writer)
        if _ACTIVE_SENDER is None:
            raise RuntimeError('component sender variant is not installed')
        self.variant = _ACTIVE_SENDER
        self.policy = dict(VARIANTS[self.variant])
        cls = type(self.transport)
        self.transport_class = cls.__module__+'.'+cls.__qualname__
        if self.transport_class != 'asyncio.selector_events._SelectorSocketTransport':
            raise RuntimeError('logical buffer-append observation requires the recorded CPython selector transport')
        self.drains = 0
        self.logical_transport_appended_bytes = self.direct_attempt_accepted_bytes = 0
        self.write_wall_ns = self.write_process_cpu_ns = self.drain_wall_ns = self.drain_process_cpu_ns = 0
        self.max_writes = MAX_WRITES
        self.max_drains = MAX_WRITES+2

    def write(self, data):
        if self.writes >= self.max_writes:
            raise RuntimeError('response exceeded prospective follow-up write count')
        started, cpu = time.perf_counter_ns(), time.process_time_ns()
        before = self.transport.get_write_buffer_size()
        self.writer.write(data)
        after = self.transport.get_write_buffer_size()
        self.write_process_cpu_ns += time.process_time_ns()-cpu
        self.write_wall_ns += time.perf_counter_ns()-started
        appended = after-before
        if not 0 <= appended <= len(data):
            raise RuntimeError('synchronous transport append-byte accounting differs')
        self.writes += 1
        self.bytes += len(data)
        self.max_write_bytes = max(self.max_write_bytes,len(data))
        self.peak_queue_bytes = max(self.peak_queue_bytes,after)
        self.logical_transport_appended_bytes += appended
        self.direct_attempt_accepted_bytes += len(data)-appended
        if self.peak_queue_bytes > self.policy['max_queue_bytes']:
            raise RuntimeError('observed follow-up queue exceeded declared bound')

    async def drain(self):
        if self.drains >= self.max_drains:
            raise RuntimeError('response exceeded prospective follow-up drain count')
        started, cpu = time.perf_counter_ns(), time.process_time_ns()
        try:
            return await self.writer.drain()
        finally:
            self.drains += 1
            self.drain_process_cpu_ns += time.process_time_ns()-cpu
            self.drain_wall_ns += time.perf_counter_ns()-started


@contextmanager
def configured_protocol():
    """Install only this CLI's harness adapters; restore shared test processes."""
    if not _PROTOCOL_LOCK.acquire(blocking=False):
        raise RuntimeError('delivery protocol is already configured')
    replacements = {'MODULE':MODULE, 'SCHEMA':SCHEMA, 'EPISODES':EPISODES,
                    'VARIANT_DESCRIPTIONS':DESCRIPTIONS, 'SOURCES':SOURCES,
                    'prepare_variant':prepare_variant, 'ObservedWriter':ObservedWriter,
                    'owned_request':owned_request, 'source_identity':source_identity,
                    'usage':complete_usage, 'usage_delta':complete_usage_delta}
    original = {key:getattr(base,key) for key in replacements}
    try:
        for key,value in replacements.items():
            setattr(base,key,value)
        yield
    finally:
        for key,value in original.items():
            setattr(base,key,value)
        _PROTOCOL_LOCK.release()


def acquire(out, *, full_size=False, shape=None, tiny_episodes=None):
    with configured_protocol():
        return base.acquire(out,full_size=full_size,shape=shape,tiny_episodes=tiny_episodes)


def main(argv=None):
    with configured_protocol():
        return base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
