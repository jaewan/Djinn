"""Opt-in, scalar-only comparative profiling; delegates original operations.

Lightweight mode adds no CUDA synchronization, tensor copying or payload hashing.
Explicit kernel_owner enables a separate heavy Kineto diagnostic that may synchronize. Wall spans
are inclusive host intervals, not CUDA kernel durations. Existing baseline
metadata separates host model return from blocking CPU materialization. Djinn
outer-frame assembly remains an adjacent-span residual including logging and
accounting; it is deliberately not labelled exact assembly time.
"""
from contextlib import contextmanager, ExitStack
import functools
import json
from pathlib import Path
import threading
import time

from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import (
    Recorder as BaseRecorder, component_tracing, _identity, _source,
)
from OSDI_Evaluation.resubmission_replay.response_attribution.service_tracing import service_tracing

_LOCK = threading.Lock()


class Recorder(BaseRecorder):
    """Existing bounded/source-custodied recorder plus CPU-clock observations.

    Process CPU includes all threads. Thread CPU covers the entering OS thread;
    async spans can include unrelated tasks on that thread. Neither is additive
    across nested spans or a measure of GPU execution time.
    """
    def __init__(self, role, max_events=4096, kernel_owner=None):
        super().__init__(role, max_events=max_events)
        if kernel_owner is not None and (type(kernel_owner) is not str or not kernel_owner
                                         or len(kernel_owner) > 1024):
            raise ValueError('bounded explicit kernel owner required')
        self.kernel_owner = kernel_owner
        self._kernel_calls = 0
        self._kernel_profiler = None
        self._kernel_selection = None
        self._kernel_completed = False
        self._kernel_exported = False

    @contextmanager
    def span(self, name, **fields):
        selected = False
        if (self.kernel_owner is not None and fields.get('owner') == self.kernel_owner
                and name in {'baseline_execute_cpu_completed', 'executor_cpu_completed'}):
            ordinal = self._kernel_calls
            self._kernel_calls += 1
            selected = ordinal == 2
            if selected:
                if self._kernel_profiler is not None:
                    raise RuntimeError('only one kernel capture is allowed')
                # Import/initialize only for the selected heavy worker call.
                import torch.profiler
                self._kernel_profiler = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False, profile_memory=False, with_stack=False,
                    with_flops=False, with_modules=False)
                self._kernel_selection = dict(owner=self.kernel_owner, ordinal=ordinal,
                                              ordinal_base=0, stage='identity', span=name)
        with super().span(name, **fields) as handle:
            process_start, thread_start = time.process_time_ns(), time.thread_time_ns()
            thread = threading.get_ident()
            try:
                if selected:
                    handle.set(heavy_kernel_profile=True, kernel_ordinal=2)
                    with self._kernel_profiler:
                        yield handle
                    self._kernel_completed = True
                else:
                    yield handle
            finally:
                handle.set(process_cpu_start_ns=process_start,
                           process_cpu_end_ns=time.process_time_ns(),
                           thread_cpu_start_ns=thread_start,
                           thread_cpu_end_ns=time.thread_time_ns(),
                           thread_id=thread, thread_id_end=threading.get_ident())

    def export_kernel_profile(self, out):
        """Export only after worker stop and profile_tracing restoration.

        Kineto may synchronize and retain event records; this mode is never a
        timing comparison. Duration sums can overlap and are not elapsed time.
        No tensor inputs, shapes, stacks or memory allocations are captured.
        """
        if self.kernel_owner is None:
            return None
        if self.active_spans or _LOCK.locked():
            raise RuntimeError('kernel export requires quiescence and tracing restoration')
        if not self._kernel_completed or self._kernel_profiler is None:
            raise RuntimeError('requested kernel capture never completed')
        if self._kernel_exported:
            raise RuntimeError('kernel profile already exported')
        out = Path(out)
        trace_path, summary_path = out/'kernel_trace.json', out/'kernel_profile.json'
        if trace_path.exists() or summary_path.exists():
            raise FileExistsError('fresh kernel artifacts required')
        out.mkdir(parents=True, exist_ok=True)
        operations, devices, kinds = {}, {}, {}
        for event in self._kernel_profiler.events():
            device = str(event.device_type)
            index = int(event.device_index)
            name = str(event.name)
            duration = float(event.time_range.elapsed_us())
            device_key = device+':'+str(index)
            devices[device_key] = devices.get(device_key, 0)+1
            lower = name.lower()
            kind = ('memcpy' if 'memcpy' in lower else 'memset' if 'memset' in lower
                    else 'cuda_kernel_or_device_event') if 'CUDA' in device.upper() else 'cpu_event'
            bucket = kinds.setdefault(kind, dict(events=0, inclusive_duration_us=0.0))
            bucket['events'] += 1
            bucket['inclusive_duration_us'] += duration
            key = (device, index, name)
            row = operations.setdefault(key, dict(name=name, device_type=device, device_index=index,
                                                  events=0, inclusive_duration_us=0.0))
            row['events'] += 1
            row['inclusive_duration_us'] += duration
        summary = dict(schema='h100-kernel-profile/1', role=self.role,
                       selection=self._kernel_selection, completed=True,
                       matching_owner_calls=self._kernel_calls,
                       activities_requested=['CPU', 'CUDA'], record_shapes=False,
                       profile_memory=False, with_stack=False, with_flops=False, with_modules=False,
                       heavy_diagnostic=True, performance_comparison=False,
                       profiler_may_synchronize=True, devices_observed=devices,
                       event_kinds=kinds, operations=list(operations.values()),
                       trace_file=trace_path.name,
                       duration_contract='inclusive event sums may overlap; not wall time or an uninstrumented timing')
        self._kernel_profiler.export_chrome_trace(str(trace_path))
        with summary_path.open('x') as stream:
            json.dump(summary, stream, indent=2)
        self._kernel_exported = True
        self._kernel_profiler = None
        return summary


def _bytes(value):
    if isinstance(value, memoryview):
        return value.nbytes
    return len(value) if isinstance(value, (bytes, bytearray)) else None


class SocketProxy:
    """No buffering or payload conversion; the socket sees the exact objects."""
    def __init__(self, sock, recorder, role):
        self._socket, self._recorder, self._role = sock, recorder, role
        self._recv_totals = dict(recv_calls=0, recv_bytes=0, recv_wall_ns=0,
                                 recv_process_cpu_ns=0, recv_thread_cpu_ns=0)

    def __getattr__(self, name):
        return getattr(self._socket, name)

    def sendall(self, data, *args, **kwargs):
        fields = {'bytes': _bytes(data)} if _bytes(data) is not None else {}
        with self._recorder.span(self._role + '_socket_sendall', **fields):
            return self._socket.sendall(data, *args, **kwargs)

    def recv_into(self, buffer, *args, **kwargs):
        # Fixed scalar counters: event count is independent of TCP chunking.
        wall = time.monotonic_ns()
        process, thread = time.process_time_ns(), time.thread_time_ns()
        try:
            result = self._socket.recv_into(buffer, *args, **kwargs)
            if type(result) is int and result >= 0:
                self._recv_totals['recv_bytes'] += result
            return result
        finally:
            self._recv_totals['recv_calls'] += 1
            self._recv_totals['recv_wall_ns'] += time.monotonic_ns() - wall
            self._recv_totals['recv_process_cpu_ns'] += time.process_time_ns() - process
            self._recv_totals['recv_thread_cpu_ns'] += time.thread_time_ns() - thread


def _wrapper(recorder, role, name, original, socket=False):
    @functools.wraps(original)
    def measured(*args, **kwargs):
        if socket:
            raw = args[0] if args else kwargs['sock']
            if isinstance(raw, SocketProxy):
                if raw._recorder is not recorder or raw._role != role:
                    raise RuntimeError('foreign socket tracing proxy')
                proxy = raw
            else:
                proxy = SocketProxy(raw, recorder, role)
            if args:
                args = (proxy,) + args[1:]
            else:
                kwargs = dict(kwargs, sock=proxy)
        fields, before, observed_socket = {}, None, None
        if name == 'baseline_execute_cpu_completed':
            owner = args[1] if len(args) > 1 else kwargs.get('owner')
            if type(owner) is str:
                fields['owner'] = owner
            for source, target in (('op', 'op'), ('cut', 'cut'), ('role', 'request_role')):
                value = kwargs.get(source)
                if type(value) in (str, int, bool):
                    fields[target] = value
        if name.endswith('_wire_read_into'):
            observed_socket = args[0] if args else kwargs.get('sock')
            buffer = args[1] if len(args) > 1 else kwargs.get('buffer')
            size = _bytes(buffer)
            if size is not None:
                fields['requested_bytes'] = size
            if isinstance(observed_socket, SocketProxy):
                before = dict(observed_socket._recv_totals)
        with recorder.span(name, **fields) as span:
            try:
                result = original(*args, **kwargs)
                if name == 'baseline_execute_cpu_completed':
                    # Original scalar clocks only: do not inspect/retain result[0].
                    metadata = result[1]
                    for field in ('worker_start_ns', 'model_returned_ns', 'cpu_materialized_ns',
                                  'output_d2h_payload_bytes', 'model_returned_boundary',
                                  'raw_output_dtype', 'output_materialization'):
                        if field in metadata and type(metadata[field]) in (str, int, bool, float):
                            span.set(**{field: metadata[field]})
                return result
            finally:
                if before is not None:
                    span.set(**{key: observed_socket._recv_totals[key] - value
                                for key, value in before.items()})
    measured._h100_profile_wrapper = True
    return measured


@contextmanager
def _baseline_tracing(recorder, role):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire, retained
    definitions = [(wire, 'send_packet', role+'_wire_send_packet', True),
                   (wire, 'recv_packet', role+'_wire_recv_packet', True),
                   (wire, '_read_into', role+'_wire_read_into', False)]
    if role == 'worker':
        definitions += [(retained.Service, '_execute_timing', 'baseline_execute_cpu_completed', False),
                        (retained.Service, '_core', 'baseline_model_host_return', False),
                        (retained.RetainedLlama, 'capture', 'retained_capture_host_return', False),
                        (retained.RetainedLlama, 'resume', 'retained_resume_fp32_host_return', False),
                        (retained.RecomputeLlama, '_forward', 'recompute_forward_fp32_host_return', False)]
    installed, failure, hashes = [], None, {}
    try:
        prepared = []
        for owner, attribute, name, socket in definitions:
            original = vars(owner)[attribute]
            if getattr(original, '_h100_profile_wrapper', False):
                raise RuntimeError('refusing already wrapped baseline')
            target = owner.__name__ if owner is wire else owner.__module__+'.'+owner.__qualname__
            source = _source(name, target+'.'+attribute, original, hashes)
            source['instrumentation'] = 'delegating_profile_wrapper'
            replacement = _wrapper(recorder, role, name, original, socket)
            prepared.append((owner, attribute, original, replacement, source))
        for owner, attribute, original, replacement, source in prepared:
            setattr(owner, attribute, replacement)
            installed.append((owner, attribute, original, replacement, source))
            source.update({'installed_'+k: v for k, v in _identity(replacement).items()})
            recorder.sources.append(source)
        yield recorder
    except BaseException as exc:
        failure = exc
        raise
    finally:
        foreign = False
        for owner, attribute, original, replacement, source in reversed(installed):
            observed = vars(owner).get(attribute)
            changed = observed is not replacement
            foreign |= changed
            setattr(owner, attribute, original)
            after = vars(owner)[attribute]
            recorder.restoration.append({'name': source['name'], 'target': source['target'],
                **{'before_'+k: v for k, v in _identity(original).items()},
                **{'installed_'+k: v for k, v in _identity(replacement).items()},
                **{'observed_exit_'+k: v for k, v in _identity(observed).items()},
                **{'restored_'+k: v for k, v in _identity(after).items()},
                'foreign_change': changed, 'exact_original_restored': after is original})
        if (foreign or recorder.active_spans) and failure is None:
            raise RuntimeError('baseline tracing state changed during acquisition')


@contextmanager
def profile_tracing(recorder, role, arm):
    """Install outside timed spans in an isolated diagnostic process.

    Arms are djinn/retained/recompute; roles client/worker. Djinn composes the
    existing service and component instrumentation. Baseline packet wrappers
    include framing/decode; socket sends and aggregated read_into counters
    isolate transfer calls without per-recv events; baseline has
    no payload hash. No interpretation treats enqueue as network delivery.
    """
    if not isinstance(recorder, BaseRecorder) or recorder.active_spans:
        raise RuntimeError('profile tracing requires a quiescent Recorder')
    if role not in {'worker', 'client'} or arm not in {'djinn', 'retained', 'recompute'}:
        raise ValueError('explicit known role and arm required')
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('profile tracing already installed')
    try:
        with ExitStack() as stack:
            if arm == 'djinn':
                stack.enter_context(component_tracing(recorder))
                stack.enter_context(service_tracing(recorder, role))
            else:
                stack.enter_context(_baseline_tracing(recorder, role))
            yield recorder
    finally:
        _LOCK.release()
