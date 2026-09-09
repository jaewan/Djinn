"""Main scope/resource checks; no GPU, downloads, or implicit tiny-to13B promotion."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol as p
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support


def test_small_scope_declared_contract():
    scope=p.small_scope()
    p.validate_scope(scope,require_files=False)
    assert len(scope["inputs"]["recipient_ids"])==128
    assert scope["expected_output_shape"]==[1,128,128]
    assert scope["expected_saved_output_count"]==15
    assert p.expected_cases(scope)==["cut-10"]
    assert scope["numerical"]["atol"]==scope["numerical"]["rtol"]==0
    assert p.small_scope(cuts=p.CUTS)["expected_saved_output_count"]==75


def test_shared_scope_separate():
    scope=p.small_scope(shared=True)
    p.validate_scope(scope,require_files=False)
    assert scope["launch"]["execution_profile"]=="shared_functional"
    assert scope["performance_comparison"] is False


def test_unavailable_actual_refuses():
    with pytest.raises(ValueError): p.validate_scope(p.actual_scope())
    with pytest.raises(ValueError): support.load_model(p.actual_scope())


@pytest.mark.parametrize("path,value",[("sequence_length",2048),("profile","actual13b"),
    ("expected_saved_output_count",75),("actual_model_qualified",True),("performance_comparison",True)])
def test_changed_small_contract_refuses(path,value):
    scope=p.small_scope(); p.validate_scope(scope,require_files=False)
    scope[path]=value
    with pytest.raises(ValueError): p.validate_scope(scope,require_files=False)


@pytest.mark.parametrize("cut",[[1],[10,39],[],[True]])
def test_unselected_cut_scope_refuses(cut):
    scope=p.small_scope(cuts=cut)
    with pytest.raises(ValueError): p.validate_scope(scope,require_files=False)


def test_changed_ids_or_numerical_policy_refuses():
    for key in ("ids","tolerance","resources"):
        scope=p.small_scope();p.validate_scope(scope,require_files=False)
        if key=="ids":scope["inputs"]["recipient_ids"][0]=True
        elif key=="tolerance":scope["numerical"]["atol"]=1e-3
        else:scope["resources"]["device_limit_bytes"]*=10
        with pytest.raises(ValueError):p.validate_scope(scope,require_files=False)


def test_vmu_policy_idle_and_shared_are_bounds_not_fit():
    for free in (44*p.GIB,28*p.GIB):
        scope=p.small_scope(shared=True)
        r=p.vmu_policy(scope,total_bytes=44*p.GIB,initial_free_bytes=free,
            registration_free_bytes=free-128*p.MIB,weight_bytes=800000)
        assert r["text_capacity_bytes"]==128*p.MIB and r["registration_ring_check"]
        assert not r["observed_fit"]


def test_vmu_postreservation_ring_predicate_and_headroom():
    scope=p.small_scope()
    assert p.vmu_policy(scope,total_bytes=44*p.GIB,initial_free_bytes=40*p.GIB)
    with pytest.raises(ValueError,match="primary registration"):
        p.vmu_policy(scope,total_bytes=44*p.GIB,initial_free_bytes=40*p.GIB,
            registration_free_bytes=100,weight_bytes=800000)
    with pytest.raises(ValueError):
        p.vmu_policy(scope,total_bytes=44*p.GIB,initial_free_bytes=3*p.GIB)
    scope["launch"]["worker_env"]["GENIE_VMU_TEXT_CAP_GB"]="50"
    with pytest.raises(ValueError,match="budgets"):
        p.vmu_policy(scope,total_bytes=44*p.GIB,initial_free_bytes=40*p.GIB)


def test_strict_json(tmp_path):
    target=tmp_path/"scope.json"
    target.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError,match="duplicate"): support.read_json(target)
    target.write_text('{"x":NaN}')
    with pytest.raises(ValueError,match="nonfinite"): support.read_json(target)


def test_checkpoint_metadata_identity_and_config(tmp_path):
    scope=p.small_scope(tmp_path)
    m=scope["model"]
    config={"model_type":"llama","num_hidden_layers":40,"hidden_size":32,"intermediate_size":64,
        "num_attention_heads":4,"num_key_value_heads":4,"vocab_size":128,"pretraining_tp":1,
        "torch_dtype":"float16","tie_word_embeddings":False,"max_position_embeddings":4096}
    (tmp_path/"config.json").write_text(json.dumps(config))
    (tmp_path/"model.safetensors").write_bytes(b"metadata-only-test-not-a-model")
    scope["checkpoint_manifest"]=p.checkpoint_inventory(tmp_path)
    p.validate_scope(scope)
    support.validate_config(scope)
    (tmp_path/"model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError,match="identity"):p.validate_scope(scope)


def test_wrong_config_refuses_before_torch_load(tmp_path):
    scope=p.small_scope(tmp_path)
    (tmp_path/"config.json").write_text('{"model_type":"opt"}')
    with pytest.raises(ValueError,match="config differs"):support.validate_config(scope)
