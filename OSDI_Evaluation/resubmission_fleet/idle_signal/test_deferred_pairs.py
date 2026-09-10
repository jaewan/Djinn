from copy import deepcopy
import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_deferred_profile_v2 import check_pairs


@pytest.mark.parametrize('fault', [None, 'missing', 'index', 'pid', 'session', 'phase', 'failed', 'outside', 'duplicate'])
def test_actual_return_schema_and_pair_mutations(fault):
    events = [dict(event='copy_begin', pid=1, index=0, session_id='a',
                   direction='allocate_and_swap', monotonic_ns=10),
              dict(event='copy_return', pid=1, index=0, success=True, monotonic_ns=20)]
    spans = [dict(name='DjinnServer._handle_signal_phase', session_id='a',
                  start_ns=5, end_ns=25, phase='IO_WAIT', success=True)]
    if fault == 'missing': events.pop()
    elif fault == 'index': events[1]['index'] = 1
    elif fault == 'pid': events[1]['pid'] = 2
    elif fault == 'session': events[0]['session_id'] = 'b'
    elif fault == 'phase': spans[0]['phase'] = 'COMPUTE'
    elif fault == 'failed': events[1]['success'] = False
    elif fault == 'outside': events[1]['monotonic_ns'] = 30
    elif fault == 'duplicate': events += deepcopy(events)
    if fault:
        with pytest.raises(ValueError): check_pairs(events, spans)
    else:
        check_pairs(events, spans)
