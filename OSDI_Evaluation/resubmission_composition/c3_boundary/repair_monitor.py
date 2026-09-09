"""Independent lifecycle reader for the unchanged bounded monitor's raw records.

This checks the direct child's actual exit receipt and observed cleanup, not
invented exit codes for descendants or a new physical-memory/performance claim.
The caller owns source manifests and the acquisition capture's outer seal.
"""
from __future__ import annotations

import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError('repair monitor: ' + message)


def _positive_int(value):
    return type(value) is int and value > 0


def _one(events, name):
    rows = [row for row in events if row.get('event') == name]
    require(len(rows) == 1, 'missing or duplicate ' + name)
    return rows[0]


def qualify_records(status, events, expected_command):
    """Recompute the small qualification from raw JSON, raising on any unknown."""
    require(isinstance(expected_command, list) and expected_command
            and all(isinstance(value, str) and value for value in expected_command),
            'explicit command required')
    require(isinstance(status, dict) and status.get('schema') == 'r9t-bounded-monitor/1',
            'wrong status schema')
    require(status.get('command') == expected_command, 'status command differs')
    require(status.get('valid_capture') is True and status.get('failure') is None
            and status.get('failures') == [], 'status reports failure or unknown')
    require(type(status.get('returncode')) is int and status['returncode'] == 0,
            'direct child did not exit zero')
    cleanup = status.get('owned_process_cleanup')
    require(isinstance(cleanup, dict) and isinstance(cleanup.get('before'), list)
            and cleanup.get('after') == [] and status.get('census_processes_remaining') == []
            and status.get('final_gpu_census') == [], 'cleanup or final GPU census not empty')
    require(isinstance(events, list) and events and all(isinstance(row, dict) for row in events),
            'raw event inventory missing')
    stamps = [row.get('monotonic_ns') for row in events]
    require(all(_positive_int(stamp) for stamp in stamps) and stamps == sorted(stamps),
            'event clocks missing or out of order')
    start, launched, exited, cleaning, cleaned, end = [
        _one(events, name) for name in ('monitor_start', 'driver_start', 'driver_exit',
                                      'cleanup_start', 'cleanup_end', 'monitor_end')]
    require(events[0] == start and events[-1] == end, 'incomplete monitor endpoints')
    anchor = start.get('anchor_monotonic_ns')
    require(_positive_int(anchor) and anchor == status.get('anchor_monotonic_ns')
            and anchor <= stamps[0] and start.get('command') == expected_command
            and start.get('bounds') == status.get('bounds'), 'raw launch/status binding differs')
    require(start['monotonic_ns'] <= launched['monotonic_ns'] < exited['monotonic_ns']
            <= cleaning['monotonic_ns'] <= cleaned['monotonic_ns'] <= end['monotonic_ns'],
            'driver/cleanup ordering differs')
    identity = launched.get('identity')
    require(isinstance(identity, dict) and _positive_int(identity.get('pid'))
            and _positive_int(identity.get('start_ticks')) and exited.get('identity') == identity,
            'exit not bound to the actual launched process identity')
    require(type(exited.get('returncode')) is int and exited['returncode'] == status['returncode'],
            'raw direct-child exit differs')
    require(cleaning.get('processes') == cleanup['before'] and cleaned.get('processes') == [],
            'raw cleanup differs')
    require(end.get('valid_capture') is True and end.get('failures') == [],
            'raw monitor end did not qualify')
    forbidden = {'safety_failure', 'cleanup_signal', 'census_signal',
                 'census_query_error', 'census_cleanup_error'}
    require(not any(row.get('event') in forbidden for row in events),
            'raw safety failure or forced cleanup recorded')
    require(all(row.get('foreign') == [] and row.get('unresolved') == []
                for row in events if row.get('event') == 'census_ownership'),
            'foreign or unresolved GPU ownership')

    # Bind the summary's entire query ledger to raw endpoints, not a PASS flag.
    query_starts = [row for row in events if row.get('event') == 'census_query_start']
    query_ends = [row for row in events if row.get('event') == 'census_query_end']
    common = {'event', 'monotonic_ns', 't', 'elapsed_s'}
    queries = [{key: value for key, value in row.items() if key not in common} for row in query_ends]
    require(queries and queries == status.get('queries') and len(query_starts) == len(queries),
            'raw query ledger differs from status')
    require([row.get('query') for row in queries] == list(range(1, len(queries) + 1))
            and [row.get('query') for row in query_starts] == list(range(1, len(queries) + 1)),
            'query inventory is incomplete or duplicated')
    require([row.get('phase') for row in queries].count('preflight') == 1
            and [row.get('phase') for row in queries].count('final') == 1
            and queries[0].get('phase') == 'preflight' and queries[-1].get('phase') == 'final',
            'preflight/final queries missing')
    for query, began in zip(queries, query_starts):
        require(query.get('status') == 'ok' and query.get('error') is None
                and isinstance(query.get('processes'), list), 'query failed or unknown')
        require(query.get('phase') in ('preflight', 'during', 'final')
                and query.get('phase') == began.get('phase')
                and _positive_int(query.get('started_monotonic_ns'))
                and query.get('started_monotonic_ns') == began.get('started_monotonic_ns')
                and _positive_int(query.get('ended_monotonic_ns'))
                and query['started_monotonic_ns'] <= began['monotonic_ns']
                    <= query['ended_monotonic_ns'], 'query endpoint binding differs')
    require(queries[0]['processes'] == [] and queries[-1]['processes'] == []
            and queries[0]['ended_monotonic_ns'] <= launched['monotonic_ns']
            and exited['monotonic_ns'] <= queries[-1]['started_monotonic_ns']
            and queries[-1]['ended_monotonic_ns'] <= cleaned['monotonic_ns'],
            'empty preflight/final census not bracketed around child lifetime')
    return dict(schema='c3-repair-monitor/1', qualified=True,
                driver_identity={key: identity[key] for key in ('pid', 'start_ticks')},
                returncode=0, query_count=len(queries),
                checks=dict(exact_command=True, actual_driver_exit=True,
                            raw_cleanup_empty=True, raw_censuses_bound=True,
                            no_reported_safety_failure=True))


def qualify(log_path, expected_command):
    path = Path(log_path)
    status = json.loads(path.with_suffix('.status.json').read_text())
    events = [json.loads(line) for line in path.with_suffix('.events.jsonl').read_text().splitlines()]
    return qualify_records(status, events, expected_command)
