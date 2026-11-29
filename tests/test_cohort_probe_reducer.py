import copy
import hashlib
import numpy as np
import pytest
from OSDI_Evaluation.resubmission_replay.dormancy.reduce_cohort_wire_probe import compare


def packet(tmp_path):
    a=np.array([1.,2.,3.],dtype=np.float32)
    path=tmp_path/'logits.npy';np.save(path,a)
    return dict(arguments=dict(sizes='1',turns=1,steps=2,projection='full',suffix_tokens=8),
                fixture_sha256='fixture',slo_seconds=5.,environment={},teardown={'reaped_clean':True},
                cells=[dict(sessions=1,turns=[dict(turn=0,responses=[dict(status='success',seconds=6.,
                    metrics={'generation':{'generated_ids':[1,2]}},logits_path=str(path),
                    logits_sha256=hashlib.sha256(a.tobytes()).hexdigest())])])])


def test_complete_matching_outputs_do_not_turn_slo_failure_into_success(tmp_path):
    ref=packet(tmp_path)
    result=compare(ref,ref)
    assert result['numerical_gate']
    assert not result['cells'][0]['meets_slo']


@pytest.mark.parametrize('bad',['missing','tokens','fixture','nan','environment','teardown','logits'])
def test_corrupted_or_unmatched_evidence_is_refused(tmp_path,bad):
    ref=packet(tmp_path);candidate=copy.deepcopy(ref)
    row=candidate['cells'][0]['turns'][0]['responses'][0]
    if bad=='missing':candidate['cells'][0]['turns']=[]
    elif bad=='tokens':row['metrics']['generation']['generated_ids']=[1,9]
    elif bad=='fixture':candidate['fixture_sha256']='other'
    elif bad=='nan':row['seconds']=float('nan')
    elif bad=='environment':candidate['environment']['GENIE_VMU_TEXT_CAP_GB']='16'
    elif bad=='teardown':candidate['teardown']['reaped_clean']=False
    elif bad=='logits':row['logits_sha256']='bad'
    if bad=='tokens':assert not compare(ref,candidate)['numerical_gate']
    else:
        with pytest.raises(ValueError):compare(ref,candidate)
