"""Bounded immutable copy markers in distinct, versioned evidence streams.

Only copy_begin/copy_return persistence moves. Storage watching, phase fences,
other shutdown events and actual cleanup remain unchanged. No crash-durability
claim is made before flush; the owning worker must fail if flush fails.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

LIMIT_BYTES = 2 * 1024 * 1024
LIMIT_MARKS = 1024
COPY_EVENTS = ('copy_begin', 'copy_return')
FILES = ('deferred_copy_marks.jsonl', 'deferred_copy_child_events.jsonl')


def encode(value):
    return (json.dumps(value, allow_nan=False) + '\n').encode()


class DeferredMarks:
    def __init__(self, out, *, byte_limit=LIMIT_BYTES, mark_limit=LIMIT_MARKS):
        if type(byte_limit) is not int or byte_limit <= 0 or type(mark_limit) is not int or mark_limit <= 0:
            raise ValueError('positive explicit bounds required')
        self.out, self.byte_limit, self.mark_limit = Path(out), byte_limit, mark_limit
        self.records, self.bytes = [], 0
        self.state = 'recording'

    def record(self, gate, event, values):
        # The real ShutdownGate lock serializes marks and its in-memory report.
        with gate.lock:
            if self.state != 'recording':
                raise RuntimeError('copy marker after terminal sink state')
            stamp = time.monotonic_ns()
            local = dict(event=event, monotonic_ns=stamp, pid=os.getpid(), **values)
            child_stamp = time.monotonic_ns()
            anchor = int(os.environ['DJINN_MONITOR_ANCHOR_NS'])
            child = dict(event='shutdown_' + event, local_monotonic_ns=stamp,
                pid=os.getpid(), monotonic_ns=child_stamp, t=child_stamp / 1e9,
                elapsed_s=(child_stamp-anchor)/1e9, **values)
            pair = encode(local), encode(child)
            count = sum(map(len, pair))
            if len(self.records) >= self.mark_limit or self.bytes + count > self.byte_limit:
                self.state = 'failed'
                raise RuntimeError('copy marker buffer bound exceeded')
            self.records.append(pair)
            self.bytes += count
            gate.report['events'].append(local)
            return stamp

    @contextmanager
    def install(self):
        from OSDI_Evaluation.resubmission_fleet.public_resource_gate.shutdown import ShutdownGate
        # The worker imports the same file by its short module name.
        import shutdown as worker_shutdown
        classes = set((ShutdownGate, worker_shutdown.ShutdownGate))
        from contextlib import ExitStack
        def replacement(original):
            def mark(gate, event, **values):
                if event in COPY_EVENTS:
                    return self.record(gate, event, values)
                return original(gate, event, **values)
            return mark
        with ExitStack() as stack:
            for cls in classes:
                stack.enter_context(patch.object(cls, '_mark', replacement(cls._mark)))
            yield self

    def flush(self):
        if self.state != 'recording':
            raise RuntimeError('failed or already flushed copy sink')
        self.state = 'flushing'
        start = time.monotonic_ns()
        streams = []
        try:
            for index, name in enumerate(FILES):
                digest = hashlib.sha256()
                size = 0
                with (self.out / name).open('xb') as stream:
                    for pair in self.records:
                        body = pair[index]
                        if stream.write(body) != len(body):
                            raise OSError('short copy evidence write')
                        digest.update(body); size += len(body)
                    stream.flush(); os.fsync(stream.fileno())
                streams.append(dict(file=name, bytes=size, sha256=digest.hexdigest()))
            fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
            self.state = 'durable'
        except BaseException:
            self.state = 'failed'
            raise
        return dict(schema='deferred-copy-marks/1', state=self.state,
            worker_body_completed_ns=start, copy_evidence_durable_ns=time.monotonic_ns(),
            count=len(self.records), bytes=self.bytes, byte_limit=self.byte_limit,
            mark_limit=self.mark_limit, streams=streams,
            scope='payload bytes and record count bounded; Python/container overhead additional; no pre-flush crash durability')
