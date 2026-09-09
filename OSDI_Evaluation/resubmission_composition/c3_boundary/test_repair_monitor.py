"""CPU mutations of an actual sealed R9-Z monitor recording; no GPU or writes."""
import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import pytest

from . import repair_monitor as reader

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / 'artifacts/resubmission/20260909_r9z/lmcache_v1/worker.log'
FIXTURE_HASHES = {
    '.status.json': '4ad520dd2a780b3b65ab84c17971b08c49fd90d6a45d71fafca93393eb055d34',
    '.events.jsonl': '4a3c19a4e778efdacde53e46fb91d128e2c31f2f80e3ad62232c18a06c20aad9',
}


@lru_cache(maxsize=1)
def actual():
    values = {}
    for suffix, sha in FIXTURE_HASHES.items():
        data = FIXTURE.with_suffix(suffix).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha, 'actual source fixture drift'
        values[suffix] = data
    return (json.loads(values['.status.json']),
            [json.loads(line) for line in values['.events.jsonl'].splitlines()])


def event(rows, name):
    return next(row for row in rows if row['event'] == name)


def test_actual_recorded_status_and_events_qualify_without_process_inspection():
    status, _ = actual()
    result = reader.qualify(FIXTURE, status['command'])
    assert result['qualified'] and result['query_count'] == 199
    assert result['driver_identity'] == {'pid': 1781457, 'start_ticks': 2862626547}


@pytest.mark.parametrize('mutation', [
    lambda s,e:s.update(valid_capture=False),
    lambda s,e:s.update(returncode=1),
    lambda s,e:s.update(returncode=False),
    lambda s,e:s.update(failure='actual failure'),
    lambda s,e:s.update(failures=['actual failure']),
    lambda s,e:s.update(final_gpu_census=[{'pid': 123}]),
    lambda s,e:s['owned_process_cleanup'].update(after=[{'pid': 123}]),
    lambda s,e:s.update(census_processes_remaining=[{'pid': 123}]),
    lambda s,e:s.update(command=['wrong-command']),
    lambda s,e:event(e,'monitor_start').update(command=['wrong-command']),
    lambda s,e:event(e,'monitor_start').update(anchor_monotonic_ns=1),
    lambda s,e:e.remove(event(e,'driver_exit')),
    lambda s,e:e.insert(e.index(event(e,'driver_exit')),copy.deepcopy(event(e,'driver_exit'))),
    lambda s,e:event(e,'driver_exit').update(returncode=-9),
    lambda s,e:event(e,'driver_exit')['identity'].update(start_ticks=1),
    lambda s,e:event(e,'cleanup_end').update(processes=[{'pid': 123}]),
    lambda s,e:event(e,'monitor_end').update(valid_capture=False),
    lambda s,e:event(e,'monitor_end').update(failures=['raw failure']),
    lambda s,e:e.insert(-1,dict(event='safety_failure',monotonic_ns=e[-2]['monotonic_ns'])),
    lambda s,e:event(e,'census_ownership').update(foreign=[{'pid': 123}]),
    lambda s,e:s['queries'][-1].update(processes=[{'pid': 123}]),
    lambda s,e:event(e,'census_query_end').update(status='unknown'),
    lambda s,e:e.remove(event(e,'census_query_start')),
    lambda s,e:event(e,'driver_exit').update(monotonic_ns=1),
])
def test_raw_and_summary_counterexamples_refuse(mutation):
    status, events = copy.deepcopy(actual())
    expected = list(status['command'])
    mutation(status, events)
    with pytest.raises(ValueError):
        reader.qualify_records(status, events, expected)


def test_consistently_rewritten_exit_cannot_be_laundered_by_valid_capture():
    status, events = copy.deepcopy(actual())
    status['returncode'] = 1
    event(events, 'driver_exit')['returncode'] = 1
    with pytest.raises(ValueError, match='did not exit zero'):
        reader.qualify_records(status, events, status['command'])


def test_no_exact_exit_code_is_fabricated_for_observed_descendant_disappearance():
    status, events = actual()
    unknown = [row for row in events if row['event'] == 'process_exit_observed'
               and row.get('returncode') is None]
    assert unknown
    assert reader.qualify_records(status, events, status['command'])['qualified']
