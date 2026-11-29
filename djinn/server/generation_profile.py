"""Opt-in generation observer. No extra CUDA waits; event queries only at dump.

CUDA elapsed intervals include idle stream gaps, not just kernel execution.
CPU thread time and wall time distinguish host work from blocking/descheduling.
No tensors or model outputs are retained by the observer.
"""
import functools
import gc
import json
import os
import resource
import threading
import time
from pathlib import Path


class GenerationProfile:
    def __init__(self, path, *, detail=True):
        self.detail = detail
        self.path = Path(path)
        self.rows = []
        self.pending = []
        self.active = threading.local()
        self.dropped = 0

    @staticmethod
    def scheduling():
        tid=threading.get_native_id()
        base=Path(f'/proc/self/task/{tid}')
        stat=(base/'stat').read_text()
        fields=stat[stat.rfind(')')+2:].split()
        run_ns,wait_ns,slices=map(int,(base/'schedstat').read_text().split())
        usage=resource.getrusage(resource.RUSAGE_THREAD)
        return dict(tid=tid,cpu=int(fields[36]),run_ns=run_ns,wait_ns=wait_ns,
                    slices=slices,voluntary=usage.ru_nvcsw,involuntary=usage.ru_nivcsw)

    def wrap(self, function):
        @functools.wraps(function)
        def run(model, inputs, params):
            import torch
            if len(self.rows) >= 10000:
                self.dropped += 1
                return function(model, inputs, params)
            scheduling_start=self.scheduling()
            row = dict(scheduling_start=scheduling_start,start_ns=time.monotonic_ns(), thread_start_ns=time.thread_time_ns(),
                       input_tokens=int(inputs['input_ids'].shape[-1]), forwards=[], gc_wall_ns=0)
            self.rows.append(row)
            enabled = inputs['input_ids'].device.type == 'cuda'
            stack = []
            def before(_model, args, kwargs):
                entry = dict(start_ns=time.monotonic_ns(), thread_start_ns=time.thread_time_ns(),
                             input_tokens=int(kwargs['input_ids'].shape[-1]))
                pair = (torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) if enabled else None
                if pair: pair[0].record()
                stack.append((entry,pair));row['forwards'].append(entry)
            def after(_model, args, kwargs, output):
                entry,pair=stack.pop()
                if pair:
                    pair[1].record();self.pending.append((entry,pair))
                entry['wall_ns']=time.monotonic_ns()-entry['start_ns']
                entry['thread_ns']=time.thread_time_ns()-entry.pop('thread_start_ns')
            hooks=[]
            self.active.row=row
            try:
                if self.detail:
                    hooks.append(model.register_forward_pre_hook(before,with_kwargs=True))
                    hooks.append(model.register_forward_hook(after,with_kwargs=True,always_call=True))
                return function(model, inputs, params)
            finally:
                for hook in hooks: hook.remove()
                row['wall_ns']=time.monotonic_ns()-row['start_ns']
                row['thread_ns']=time.thread_time_ns()-row.pop('thread_start_ns')
                row['scheduling_end']=self.scheduling()
                self.active.row=None
        return run

    def gc_callback(self, phase, info):
        row=getattr(self.active,'row',None)
        if row is None: return
        if phase=='start': self.active.gc_start=time.monotonic_ns()
        elif hasattr(self.active,'gc_start'):
            row['gc_wall_ns']+=time.monotonic_ns()-self.active.gc_start
            del self.active.gc_start

    def dump(self):
        outstanding=[]
        for entry,pair in self.pending:
            if pair[1].query(): entry['cuda_stream_ms']=pair[0].elapsed_time(pair[1])
            else: outstanding.append((entry,pair))
        self.pending=outstanding
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.path.write_text(json.dumps(dict(rows=self.rows,dropped=self.dropped,
            pending_events=len(self.pending),scope=__doc__),indent=2))


def install(path):
    from djinn.server import hybrid_executor
    profile=GenerationProfile(str(path)+'.generation.json', detail=os.environ.get('DJINN_GENERATION_PROFILE')!='timers')
    hybrid_executor.run_generation_loop=profile.wrap(hybrid_executor.run_generation_loop)
    if os.environ.get('DJINN_GENERATION_TIMELINE') == '1':
        hybrid_executor.run_generation_loop = timeline_wrap(hybrid_executor.run_generation_loop)
        if os.environ.get('DJINN_TRACE_QWEN_REPEAT_KV') == '1':
            # Attribution only: keep the original backend math and storage.
            from transformers.models.qwen2 import modeling_qwen2
            import torch
            original = modeling_qwen2.repeat_kv
            @functools.wraps(original)
            def repeated(*args, **kwargs):
                torch.cuda.nvtx.range_push('qwen_repeat_kv')
                try:
                    return original(*args, **kwargs)
                finally:
                    torch.cuda.nvtx.range_pop()
            modeling_qwen2.repeat_kv = repeated
    gc.callbacks.append(profile.gc_callback)
    return profile


def timeline_wrap(function):
    """Evaluation-only bounded Nsight capture; defaults to nine 8A+B resumes.

    Optional forward NVTX hooks support CUDA launch-correlation attribution.
    No tensor retention or added per-request synchronization. Start/stop
    overhead belongs to this diagnostic, never headline timings.
    """
    calls = 0
    first = int(os.environ.get('DJINN_TIMELINE_FIRST', '9'))
    last = int(os.environ.get('DJINN_TIMELINE_LAST', '17'))
    if not 0 <= first <= last < 10000:
        raise ValueError('invalid generation timeline bounds')
    @functools.wraps(function)
    def run(model, inputs, params):
        nonlocal calls
        import torch
        index = calls
        calls += 1
        if index < first or index > last:
            return function(model, inputs, params)
        if index == first:
            torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(f'djinn_generation_{index}')
        hooks = []
        step = 0
        def before(*args):
            nonlocal step
            torch.cuda.nvtx.range_push(f'djinn_forward_{index}_{step}')
            step += 1
        def after(*args):
            torch.cuda.nvtx.range_pop()
        try:
            if os.environ.get('DJINN_TIMELINE_FORWARD_RANGES') == '1':
                hooks.append(model.register_forward_pre_hook(before))
                hooks.append(model.register_forward_hook(after, always_call=True))
            return function(model, inputs, params)
        finally:
            for hook in hooks:
                hook.remove()
            torch.cuda.nvtx.range_pop()
            if index == last:
                torch.cuda.profiler.stop()
    return run
