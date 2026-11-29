"""Mutation controls for the fixed-budget evidence reducer, without GPU work."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/'artifacts/framework_integrated_followup_20260916/step4/reduce.py'
SPEC=importlib.util.spec_from_file_location('pressure_reducer',PATH)
reducer=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(reducer)
GIB=1024**3


def cell(directory,arm):
    directory.mkdir()
    budget=dict(pid=100,budget_bytes=32*GIB,lifetime_peak_allocated_bytes=30*GIB,
                lifetime_peak_reserved_bytes=31*GIB)
    report=dict(schema='framework-fixed-budget/1',kind='activation',arm=arm,policy='offload',
        allocator_budget_bytes=32*GIB,allocator_final=copy.deepcopy(budget),completed=True,
        source_start={'source':'sha'},source_end={'source':'sha'},input_sha256='fixture',spec={'kind':'activation'},
        teardown={'reaped_clean':True},planned_requests=4,stages=[],samples=[])
    for owner in ['A0','B']:
        for op in ['initial','resume']:
            array=np.array([1,2],dtype=np.float32);filename=f'{owner}_{op}.npy';np.save(directory/filename,array)
            report['stages'].append(dict(owner=owner,op=op,status='success',offered=True,seconds=.1,
                full_logits_file=filename,full_logits_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                shape=[2],dtype='float32',generated=None))
    for i,label in enumerate(['before_setup','after_setup','before_teardown']):
        sample=dict(label=label,owned_tree_rss_sample_bytes=GIB,host_available_sample_bytes=20*GIB)
        if i:
            if arm=='native':sample['evaluation_allocator_budget']=copy.deepcopy(budget)
            else:sample['resource']=dict(evaluation_allocator_budget=copy.deepcopy(budget),
                worker_process_epoch='epoch',generation=i,pinned_host=dict(capacity_bytes=8*GIB,used_bytes=12*1024**2))
        report['samples'].append(sample)
    (directory/'report.json').write_text(json.dumps(report))
    return report


def test_complete_matched_packet_qualifies(tmp_path):
    native=tmp_path/'native';public=tmp_path/'public';cell(native,'native');cell(public,'public')
    result=reducer.reduce([native,public])
    assert all(row['qualified'] for row in result['cells'])
    assert all(row['exact_reference_matches']==4 for row in result['cells'])


@pytest.mark.parametrize('mutation', ['pid','epoch','cap','missing_final','source','host_cap','missing_row','generation','wrong_owner','invalid_omission'])
def test_missing_or_changed_resource_evidence_refuses(tmp_path,mutation):
    native=tmp_path/'native';public=tmp_path/'public';cell(native,'native');report=cell(public,'public')
    sample=report['samples'][-1]
    if mutation=='pid':sample['resource']['evaluation_allocator_budget']['pid']=101
    elif mutation=='epoch':sample['resource']['worker_process_epoch']='replacement'
    elif mutation=='cap':sample['resource']['evaluation_allocator_budget']['budget_bytes']=33*GIB
    elif mutation=='missing_final':report['samples'].pop()
    elif mutation=='source':report['source_end']={'source':'changed'}
    elif mutation=='host_cap':sample['resource']['pinned_host']['capacity_bytes']=32*GIB
    elif mutation=='missing_row':report['stages'].pop()
    elif mutation=='generation':sample['resource']['generation']=1
    elif mutation=='wrong_owner':report['stages'][0]['owner']='wrong'
    elif mutation=='invalid_omission':report['stages'][1].update(status='not_offered',offered=False)
    (public/'report.json').write_text(json.dumps(report))
    result=reducer.reduce([native,public])
    assert not result['cells'][1]['qualified']
    assert result['cells'][1]['issues']
