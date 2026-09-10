from copy import deepcopy
import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.deferred_marks import LIMIT_BYTES, LIMIT_MARKS
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_deferred_profile import check_streams


@pytest.mark.parametrize('fault', [None, 'missing', 'payload', 'order', 'child_time', 'child_payload', 'limit', 'completion', 'state'])
def test_stream_mutations(fault):
    local = [dict(event='copy_begin', monotonic_ns=10, pid=1, index=0),
        dict(event='copy_return', monotonic_ns=20, pid=1, index=0)]
    expected = deepcopy(local)
    child = [dict(event='shutdown_' + r['event'], local_monotonic_ns=r['monotonic_ns'],
        monotonic_ns=r['monotonic_ns'] + 1, pid=1, index=0) for r in local]
    receipt = dict(schema='deferred-copy-marks/1', state='durable', byte_limit=LIMIT_BYTES,
        mark_limit=LIMIT_MARKS, count=2, bytes=1000, worker_body_completed_ns=30, copy_evidence_durable_ns=40)
    scope = dict(copy_evidence='deferred-copy-marks/1', copy_evidence_byte_limit=LIMIT_BYTES,
        copy_evidence_mark_limit=LIMIT_MARKS)
    if fault == 'missing': local.pop()
    elif fault == 'payload': local[0]['index'] = 9
    elif fault == 'order': local.reverse()
    elif fault == 'child_time': child[0]['monotonic_ns'] = 100
    elif fault == 'child_payload': child[0]['index'] = 9
    elif fault == 'limit': receipt['bytes'] = LIMIT_BYTES + 1
    elif fault == 'completion': receipt['copy_evidence_durable_ns'] = 1
    elif fault == 'state': receipt['state'] = 'flushing'
    if fault:
        with pytest.raises(ValueError): check_streams(receipt, local, child, expected, scope)
    else:
        check_streams(receipt, local, child, expected, scope)
