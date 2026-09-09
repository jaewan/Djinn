"""R9-Y client-only persistence ablation over the unchanged X public worker.

No generation, parking, restoration, publication, admission, or shutdown code
is copied or replaced. Scoped bindings affect this separate client process's
harness artifact sinks only. The launcher still owns the original Popen/wait
logic; the worker role delegates to the original X entry point.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from small_matched import public_arm as shared
from evidence_buffering.sink import MAX_BYTES, Sink
import public_smoke as smoke

CLIENT_JOURNAL = 'client_evidence.jsonl'
REQUEST_JOURNAL = 'client_request_events.jsonl'
PREFLUSH_REPORT = 'client_report_preflush.json'
SINK_RECEIPT = 'buffering_receipt.json'
COHORT_FIELDS = ('cohort_started_ns', 'cohort_started', 'cohort_ended_ns', 'cohort_ended', 'cohort_s')


@contextmanager
def bindings(module, **changes):
    originals = {name: getattr(module, name) for name in changes}
    try:
        for name, value in changes.items():
            setattr(module, name, value)
        yield
    finally:
        unexpected = [name for name, value in changes.items() if getattr(module, name) is not value]
        for name, value in originals.items():
            setattr(module, name, value)
        if unexpected:
            raise RuntimeError('owned harness binding changed unexpectedly: ' + repr(unexpected))


def durable_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class BufferedJournal:
    def __init__(self, out, sink, original_journal):
        self.out, self.sink = Path(out), sink
        # This separate file cannot append to/change a spooled file's hash.
        self.after = original_journal(self.out / 'client_events.jsonl')

    def emit(self, event, **values):
        if not self.sink.accepting:
            return self.after.emit(event, **values)
        stamp = time.monotonic_ns()
        if event == 'cohort_end':
            event = 'acquisition_loop_end'
        row = dict(values, event=event, monotonic_ns=stamp, t=stamp / 1e9)
        if 'DJINN_MONITOR_ANCHOR_NS' in os.environ:
            row['elapsed_s'] = (stamp - int(os.environ['DJINN_MONITOR_ANCHOR_NS'])) / 1e9
        return self.sink.record(CLIENT_JOURNAL, row, observed_ns=stamp)


def buffered_request_event(sink, original, event, **values):
    if event not in ('public_request_begin', 'public_request_end'):
        return original(event, **values)
    stamp = time.monotonic_ns()
    anchor = int(os.environ['DJINN_MONITOR_ANCHOR_NS'])
    row = dict(values, event=event, pid=os.getpid(), monotonic_ns=stamp,
               t=stamp / 1e9, elapsed_s=(stamp - anchor) / 1e9)
    if not sink.accepting:
        # No model work is legal after completion. On a failed acquisition,
        # preserve the actual final error event using the original live sink.
        if sink.state == 'failed':
            return original(event, **values)
        raise RuntimeError('model request event after evidence flush')
    return sink.record(REQUEST_JOURNAL, row, observed_ns=stamp)


async def buffered_cohort(io, cases, *, sink, acquire, emit):
    await acquire(io, cases)
    # Preserve the old helper's observations under an explicitly different
    # name; do not rewrite an already observed end timestamp to look durable.
    loop_timing = {key: io.report.pop(key) for key in COHORT_FIELDS}
    io.report['acquisition_loop_timing'] = loop_timing
    io.report['evidence_buffering'] = dict(schema='r9y-public-evidence/1', limit_bytes=MAX_BYTES,
        client_journal=CLIENT_JOURNAL, request_journal=REQUEST_JOURNAL,
        core_receipt=PREFLUSH_REPORT, worker_evidence_remains_durable=True,
        scope='client immutable CPU byte persistence only; worker/runtime/observations unchanged')
    io.report['timing_policy'] = ('service_complete includes immutable CPU snapshots and all real '
        'requests/phases/closes/observations; cohort_* remains evidence-durable; episode includes flush and teardown')
    sink.record(PREFLUSH_REPORT, io.report, jsonl=False, observed_ns=time.monotonic_ns())
    service_end = time.monotonic_ns()
    service_start = loop_timing['cohort_started_ns']
    service = dict(started_monotonic_ns=service_start, ended_monotonic_ns=service_end,
                   duration_s=(service_end - service_start) / 1e9)
    emit('service_complete', role='public_client', service_complete_ns=service_end,
         completed=len(io.report['rows']), valid=io.report.get('acquisition_complete') is True)
    receipt = sink.flush(service_complete_ns=service_end)
    durable_json(io.out / SINK_RECEIPT, receipt)
    emit('public_evidence_durable', role='public_client', receipt_file=SINK_RECEIPT)
    durable_end = time.monotonic_ns()
    io.report['service_complete'] = service
    io.report['evidence_durable'] = dict(monotonic_ns=durable_end, receipt_file=SINK_RECEIPT,
        receipt_sha256=shared.digest(io.out / SINK_RECEIPT))
    io.report.update(cohort_started_ns=service_start, cohort_started=service_start / 1e9,
        cohort_ended_ns=durable_end, cohort_ended=durable_end / 1e9,
        cohort_s=(durable_end - service_start) / 1e9)
    io.journal.emit('cohort_end', **{key: io.report[key] for key in COHORT_FIELDS})
    emit('public_cohort_end', stage='full80_projected')


async def client(out):
    """Use X's real client, decoder, coordinator and full160 orchestration."""
    out = Path(out)
    sink = Sink(out, limit_bytes=MAX_BYTES)
    original_journal, acquire = shared.Journal, shared.acquire_cohort
    emit, request_emit = shared.emit_child_event, smoke.emit_child_event
    journal = BufferedJournal(out, sink, original_journal)

    def journal_factory(path):
        if Path(path) != out / 'client_events.jsonl':
            raise RuntimeError('unexpected shared-client journal path')
        return journal

    def save(path, value):
        path = Path(path)
        if path.parent != out:
            raise RuntimeError('unexpected tensor artifact path')
        return sink.tensor_tree(path.name, value, observed_ns=time.monotonic_ns())

    def client_event(event, **values):
        # X's early helper-end is an actual observation, not durable completion.
        if event == 'public_cohort_end':
            event = 'public_acquisition_loop_end'
        return emit(event, **values)

    async def acquire_buffered(io, cases):
        return await buffered_cohort(io, cases, sink=sink, acquire=acquire, emit=emit)

    def request_event(event, **values):
        return buffered_request_event(sink, request_emit, event, **values)

    try:
        with bindings(shared, Journal=journal_factory, acquire_cohort=acquire_buffered,
                      emit_child_event=client_event), \
             bindings(smoke, save_tensor_tree=save, emit_child_event=request_event):
            await shared.client(out)
    except BaseException as exc:
        shared.write_json(out / 'buffering_failure.json', dict(error=repr(exc), sink=sink.describe(),
            unflushed_client_bytes_may_be_lost=True,
            scope='failed capture; missing durable evidence never qualifies service cost'))
        raise


def run(out, reference, oracle):
    """Reuse the original owned child launch/wait/cleanup with explicit routing."""
    original_write = shared.write_json
    source, wrapper = Path(shared.__file__).resolve(), Path(__file__).resolve()

    def write(path, value):
        if Path(path).name == 'input.json':
            original_write(Path(path).parent / 'evidence_buffering_protocol.json', dict(
                schema='r9y-public-buffered/1', client_byte_limit=MAX_BYTES,
                client_journal=CLIENT_JOURNAL, request_journal=REQUEST_JOURNAL,
                preflush_report=PREFLUSH_REPORT, buffering_receipt=SINK_RECEIPT,
                new_endpoints=['service_complete', 'evidence_durable'],
                cohort_fields_retain_durable_meaning=True,
                shared_worker_source=str(source), shared_worker_source_sha256=shared.digest(source),
                worker_implementation='unchanged small_matched.public_arm.main worker branch',
                unchanged=['CohortExtension', 'decoder', 'model manager', 'execution', 'placement',
                           'admission', 'worker evidence', 'shutdown', 'external monitor'],
                scope='client persistence ablation; not identical instrumentation to X'))
        return original_write(path, value)

    with bindings(shared, __file__=str(wrapper), write_json=write):
        return shared.driver(out, reference, oracle)


def worker(out):
    # Delegate the exact X worker entry point without changing any of its
    # module bindings. This temporary argv belongs to this worker process only.
    with bindings(sys, argv=[str(shared.__file__), 'worker', '--out', str(out)]):
        return shared.main()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if args.role == 'run':
        if args.reference is None or args.oracle is None:
            parser.error('run requires --reference and --oracle')
        return run(out, args.reference.resolve(), args.oracle.resolve())
    if args.role == 'worker':
        return worker(out)
    asyncio.run(client(out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
