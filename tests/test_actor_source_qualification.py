import hashlib
import json
import pytest
from OSDI_Evaluation.actor_substitution.contract import capture_source_manifest, EvidenceFailure


def test_new_source_requires_explicit_exact_qualification(tmp_path,monkeypatch):
    source=tmp_path/'runtime.py';source.write_text('old')
    parent={'runtime.py':hashlib.sha256(source.read_bytes()).hexdigest()}
    path=tmp_path/'artifacts/integrated_redteam_round2_20260926/SOURCE_MANIFEST.json'
    path.parent.mkdir(parents=True);path.write_text(json.dumps(parent))
    monkeypatch.delenv('DJINN_ACTOR_SOURCE_QUALIFICATION',raising=False)
    assert capture_source_manifest(tmp_path)==parent
    source.write_text('candidate')
    with pytest.raises(EvidenceFailure,match='source changed'):capture_source_manifest(tmp_path)
    declared=dict(schema='djinn.actor_source_qualification/v1',parent=parent,overrides={'runtime.py':hashlib.sha256(source.read_bytes()).hexdigest()})
    q=tmp_path/'qualification.json';q.write_text(json.dumps(declared))
    monkeypatch.setenv('DJINN_ACTOR_SOURCE_QUALIFICATION',str(q))
    assert capture_source_manifest(tmp_path)==declared['overrides']
    source.write_text('undeclared edit')
    with pytest.raises(EvidenceFailure,match='source changed'):capture_source_manifest(tmp_path)
    declared['parent']={};q.write_text(json.dumps(declared))
    with pytest.raises(EvidenceFailure,match='parent drift'):capture_source_manifest(tmp_path)
    declared['parent']=parent;declared['overrides']={'foreign.py':'x'};q.write_text(json.dumps(declared))
    with pytest.raises(EvidenceFailure,match='membership'):capture_source_manifest(tmp_path)
