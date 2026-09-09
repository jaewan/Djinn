import copy
import json
from pathlib import Path

import pytest
import torch

from adaptive_probe import candidates, decide, schedules
from fixtures import tiny_model
from head_patching_reference import capture, full_replay
from head_patching_screen import native_patch


def protocol():
    return json.loads(Path(__file__).with_name('adaptive_protocol.json').read_text())


def test_candidates_depend_on_previous_selection():
    assert candidates(2,2,[[1,0]])==[[0,0],[0,1],[1,1]]
    with pytest.raises(ValueError): candidates(2,2,[[1,0],[1,0]])


def test_target_stops_without_manufacturing_extra_waves():
    row=decide(protocol(),[[0,0],[1,0]],torch.tensor([[[1.,0.],[0.,0.]]]),
        torch.tensor([[1.,0.]]),torch.tensor([[-1.,0.]]),-1.)
    assert row['selected']==[0,0] and row['stop_reason']=='target'
    assert row['recovery']==1 and row['selection_resolved']


def test_joint_not_individual_ranking_drives_followup():
    p=protocol(); base=torch.tensor([[-1.,0.]]); clean=torch.tensor([[10.,0.]])
    first=decide(p,[[0,0],[1,0]],torch.tensor([[[1.,0.],[0.,0.]]]),clean,base,-1.)
    next_row=decide(p,[[1,0],[1,1]],torch.tensor([[[1.1,0.],[2.,0.]]]),clean,base,first['mean_margin'])
    assert next_row['selected']==[1,1] and next_row['stop_reason'] is None


def test_ties_are_deterministic_but_not_scientifically_resolved():
    r=decide(protocol(),[[1,0],[0,0]],torch.zeros(1,2,2),torch.tensor([[1.,0.]]),
        torch.tensor([[-1.,0.]]),0.)
    assert r['selected']==[0,0] and not r['selection_resolved']
    assert r['stop_reason']=='insufficient_increment'


@pytest.mark.parametrize('mutation',['nan','shape','duplicate'])
def test_incomplete_nonfinite_maps_refuse(mutation):
    scores=torch.zeros(2,2,2); sites=[[0,0],[1,0]]
    if mutation=='nan': scores[0,0,0]=float('nan')
    elif mutation=='shape': scores=scores[:1]
    else: sites[1]=sites[0]
    with pytest.raises(ValueError): decide(protocol(),sites,scores,torch.ones(2,2),torch.zeros(2,2),0.)


def test_early_candidates_defeat_shared_deep_reuse():
    sites=candidates(12,12,[[8,10]])
    trace=schedules([[8,10]],sites,12)
    assert trace['shared_batch_start']==0
    assert trace['shared_batch_suffix_block_rows']==trace['full_candidate_block_rows']
    assert trace['grouped_suffix_block_rows']<trace['full_candidate_block_rows']
    assert trace['grouped_launch_waves']==9 and not trace['measured_latency']


def test_cold_batch_joint_patches_match_serial_reference():
    model=tiny_model('gpt2',60909)
    clean=torch.tensor([[4,7,11,6]]); corrupt=torch.tensor([[4,7,11,8]])
    _,_,donors=capture(model,clean,score_ids=[20,21])
    _,prefixes,_=capture(model,corrupt,score_ids=[20,21])
    before=copy.deepcopy(prefixes)
    patches=[[[2,1],[0,0]],[[2,1],[1,2]],[[2,1],[2,3]]]
    batched=full_replay(model,corrupt,prefixes,donors,patches,score_ids=[20,21])
    for i,patch in enumerate(patches):
        native=native_patch(model,corrupt,donors,patch)[0,-1,[20,21]]
        torch.testing.assert_close(batched[i],native,rtol=0,atol=1e-6)
    assert all(torch.equal(t,before[k]) for k,t in prefixes.items())
