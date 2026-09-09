"""R9-Y LMCache arm: change client evidence persistence, not the shared worker.

The X launcher/client are reused with scoped, restored module bindings. The
spawned worker calls X's original worker function without any binding changes.
All worker, lifecycle, numerical, batching and external monitor policies remain
unchanged. Only immutable client evidence bytes wait until service completes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from small_matched import incumbent as shared

LIMIT_BYTES = 512 * 2**20
CLIENT_JOURNAL = 'client_evidence.jsonl'
SINK_RECEIPT = 'buffering_receipt.json'
worker = shared.worker


@contextmanager
def bindings(module, **changes):
    """Single-process launcher/client seam; restore globals on every exit."""
    original = {name: getattr(module, name) for name in changes}
    try:
        for name, value in changes.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(module, name, value)


def complete_protocol(out, fixture, connector, request):
    from evidence_buffering.sink import Sink
    shared.require(connector == 'lmcache', 'R9-Y selects only the capable LMCache baseline')
    start = time.monotonic_ns()
    shared.emit_child_event('cohort_started', role='incumbent_client', sessions=len(fixture['rows']))
    sink = Sink(out, limit_bytes=LIMIT_BYTES)
    try:
        report = shared.base.run_protocol(fixture, connector, shared.MODE, request,
            lambda row: sink.record(CLIENT_JOURNAL, row, observed_ns=time.monotonic_ns()))
        report['request_release_policy'] = 'engine-finished request ownership; retained APC/LMCache entries permitted'
        post = report.get('phase_observations', {}).get('visit1', {}).get('after', {})
        report['all_requests_finished'] = post.get('resource_observation', {}).get('unfinished_requests') == 0
        if not report['all_requests_finished']:
            report['acquisition_valid'] = False
        # Capture the same core report X persisted, before any new endpoints or
        # post-client shutdown fields are attached. Bytes are immutable now.
        sink.record('complete_receipt.json', report, jsonl=False, observed_ns=time.monotonic_ns())
        service_end = time.monotonic_ns()
        shared.emit_child_event('service_complete', role='incumbent_client', service_complete_ns=service_end,
            completed=report.get('completed_session_outputs'), valid=report['acquisition_valid'])
        receipt = sink.flush(service_complete_ns=service_end)
        shared.durable_json(out / SINK_RECEIPT, receipt)
        # The sink's directory fsync preceded creation of this metadata file.
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        shared.emit_child_event('cohort_receipt_durable', role='incumbent_client',
            completed=report.get('completed_session_outputs'), valid=report['acquisition_valid'])
        durable_end = time.monotonic_ns()
        report['service_complete'] = {'started_monotonic_ns': start,
            'ended_monotonic_ns': service_end, 'duration_s': (service_end - start) / 1e9}
        report['evidence_durable'] = {'monotonic_ns': durable_end, 'receipt_file': SINK_RECEIPT,
            'receipt_sha256': shared.digest(out / SINK_RECEIPT)}
        report['evidence_buffering'] = {'schema': 'r9y-incumbent-evidence/1', 'limit_bytes': LIMIT_BYTES,
            'client_journal': CLIENT_JOURNAL, 'core_receipt': 'complete_receipt.json',
            'worker_events_remain_durable': True, 'serving_worker_source': str(Path(shared.__file__).resolve()),
            'scope': 'same capable worker and all responses/metrics; client immutable-byte persistence deferred'}
        # Preserve X's legacy DURABLE meaning. The new comparison uses the
        # explicitly named service endpoint; this field is never silently sped up.
        report['complete_cohort'] = {'started_monotonic_ns': start, 'ended_monotonic_ns': durable_end,
            'duration_s': (durable_end - start) / 1e9, 'receipt_file': 'complete_receipt.json',
            'receipt_sha256': shared.digest(out / 'complete_receipt.json'),
            'includes': 'two dependent ready-batched visits, observations, byte snapshots, durable flush and finished-request check',
            'excludes': 'setup, disjoint warmup, worker shutdown, independent offline numerical scoring'}
        return report
    except BaseException as exc:
        # A failed spool must not silently fall back to ordinary writes or grant
        # a completion endpoint. X's client still stops its worker and reports2.
        shared.write_json(out / 'buffering_failure.json', {'error': repr(exc),
            'unflushed_client_bytes_may_be_lost': True, 'scope': 'failed capture; no service-cost qualification'})
        raise


def client(out, fixture, connector):
    with bindings(shared, complete_protocol=complete_protocol):
        return shared.client(out, fixture, connector)


def run(out, fixture_path, fixture, connector):
    shared.require(connector == 'lmcache', 'R9-Y selects only the capable LMCache baseline')
    original_capture = shared.capture
    source = Path(shared.__file__).resolve()
    wrapper = Path(__file__).resolve()
    def capture_with_policy(path, extra=()):
        captured = original_capture(path, extra=[*extra, source, wrapper,
            HERE / 'test_incumbent.py', HERE / 'sink.py'])
        shared.write_json(captured / 'evidence_buffering_protocol.json', {
            'schema': 'r9y-incumbent-buffered/1', 'client_byte_limit': LIMIT_BYTES,
            'deferred_files': [CLIENT_JOURNAL, 'complete_receipt.json'],
            'new_endpoints': ['service_complete', 'evidence_durable'],
            'complete_cohort_retains_durable_meaning': True,
            'shared_worker_source': str(source), 'shared_worker_source_sha256': shared.digest(source),
            'worker_implementation': 'direct call of unchanged small_matched.incumbent.worker',
            'unchanged': ['engine_config', 'sampling', 'warmup', 'batching', 'APC', 'LMCache',
                          'worker events', 'managed cleanup', 'external monitor'],
            'scope': 'client persistence ablation, not a new serving implementation'})
        return captured
    # The original launcher still owns both actual Popen objects and both waits.
    # Its only routing change sends child roles to this wrapper's CLI. The worker
    # role below delegates directly; only the separate client role changes a seam.
    with bindings(shared, __file__=str(wrapper), capture=capture_with_policy):
        return shared.run(out, fixture_path, fixture, connector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--connector', choices=('lmcache',), default='lmcache')
    args = parser.parse_args()
    fixture = shared.strict_fixture(json.loads(args.fixture.read_text()))
    out = args.out.resolve()
    if args.role == 'run':
        return run(out, args.fixture.resolve(), fixture, args.connector)
    if args.role == 'worker':
        return worker(out, fixture, args.connector)
    return client(out, fixture, args.connector)


if __name__ == '__main__':
    raise SystemExit(main())
