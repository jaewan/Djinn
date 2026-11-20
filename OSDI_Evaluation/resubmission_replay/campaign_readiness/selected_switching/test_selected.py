"""CPU controls for new selection/binding. No fixture qualifies a GPU comparison."""
import copy
import os
from pathlib import Path
import sys
from unittest.mock import patch
import pytest
from OSDI_Evaluation.resubmission_continuation.evidence import write_json,seal
from ..retirement.test_protocol import scope_fixture
from . import protocol as p
from . import service,reduce,prepare


def sources():
    return {name:'a'*64 for name in ('djinn/server/model_cache_v23.py',*[str(Path(p.__file__).relative_to(p.REPO).parent/name)
        for name in ('protocol.py','service.py','reduce.py')])}


def fixture(tmp_path,stage='control12'):
    gate=None if stage=='control12' else dict(reduction=str(tmp_path/'control12/reduction'),
        experiment=str(tmp_path/'control12/experiment.json'),source_sha256=p.fingerprint(sources()))
    return p.make_scope(scope_fixture(tmp_path,'reuse_image'),stage,sources(),gate)


def test_original_trace_caps_reference_endpoint_and_capable_backing(tmp_path):
    control,full=fixture(tmp_path),fixture(tmp_path,'full200pilot')
    for value,n,seconds in ((control,12,1800),(full,200,6000)):
        original=p.switching.fixed_fields(value['stage'])
        assert len(value['trace'])==n and value['trace']==original['trace']
        assert value['deadline_s']==seconds
        for key in ('host_budget_bytes','device_limit_bytes','gpu_weight_budget_bytes','public_endpoint','baseline_endpoint'):
            assert value[key]==original[key]
        prediction=p.predictions(value)
        assert prediction['public']['trace_weight_d2h_bytes']==prediction['baseline']['trace_weight_d2h_bytes']==0
        assert prediction['public']['candidate_trace_weight_d2h_bytes']>0
        assert prediction['public']['unique_parameter_image_bytes']==33519663104
    assert {key:full['trace'].count(key) for key in p.KEYS}==dict(llama7b=125,mistral7b=44,phi2=31)
    assert full['ambient_removed']==['DJINN_HOST_PAYLOAD_LIMIT_BYTES']


@pytest.mark.parametrize('fault',['trace','deadline','budget','source_missing','source_traversal','source_digest',
    'mode','host_policy','aux','input','readiness','historical_readiness'])
def test_selection_mutations_refuse(tmp_path,fault):
    value=fixture(tmp_path,'full200pilot')
    if fault=='trace':value['trace'][199]='phi2' if value['trace'][199]!='phi2' else 'llama7b'
    elif fault=='deadline':value['deadline_s']=7000
    elif fault=='budget':value['host_budget_bytes']+=1
    elif fault=='source_missing':del value['prospective_sources']['djinn/server/model_cache_v23.py']
    elif fault=='source_traversal':value['prospective_sources']['../source']='a'*64
    elif fault=='source_digest':value['source_sha256']='b'*64
    elif fault=='mode':value['retirement_mode']='default'
    elif fault=='host_policy':value['worker_environment']['DJINN_HASH_MAPPED_PAGEOUT']='1'
    elif fault=='aux':value['image_policy']['auxiliary']='reuse_setup'
    elif fault=='input':value['models']['phi2']['input_ids'][0]+=1
    elif fault=='readiness':value['readiness']=None
    else:value['readiness']=value['accepted_controls']['control12']
    with pytest.raises((ValueError,KeyError)):p.validate_scope(value)


def test_prospective_actual_source_drift_refuses(tmp_path,monkeypatch):
    value=fixture(tmp_path)
    for name in value['prospective_sources']:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('original')
        value['prospective_sources'][name]=p.file_sha(path)
    value['source_sha256']=p.fingerprint(value['prospective_sources'])
    monkeypatch.setattr(p,'REPO',tmp_path)
    monkeypatch.setattr(p.old,'validate_scope',lambda *a,**k:None)
    p.validate_scope(value,files=True)
    (tmp_path/'djinn/server/model_cache_v23.py').write_text('changed')
    with pytest.raises(ValueError,match='source changed'):p.validate_scope(value,files=True)


def experiment(tmp_path):
    modes={}
    for mode in p.MODES:
        spec=fixture(tmp_path);spec['retirement_mode']=mode;modes[mode]=spec
        write_json(tmp_path/(mode+'.json'),spec)
    value=p.make_experiment(tmp_path,modes)
    write_json(tmp_path/'experiment.json',value)
    return value


def test_three_role_order_and_executable_paths(tmp_path):
    value=experiment(tmp_path)
    assert p.validate_experiment(value)==value
    jobs=prepare.commands(value,tmp_path,sys.executable)
    assert [row['name'] for row in jobs]==[*p.ORDER,'reduce']
    assert jobs[2]['argv'][-7:]==[service.MODULE,'public','--scope',str(tmp_path/'reuse_image.json'),
        '--out',str(tmp_path/'runs/reuse_image_0'),'--i-have-gpu-approval']
    assert jobs[2]['argv'][jobs[2]['argv'].index('--log')+1]==str(tmp_path/'runs/reuse_image_0.log')
    assert jobs[-1]['environment']['CUDA_VISIBLE_DEVICES']==''
    value['entries'][1],value['entries'][2]=value['entries'][2],value['entries'][1]
    with pytest.raises(ValueError):p.validate_experiment(value)


def readiness(tmp_path):
    control=tmp_path/'control12';control.mkdir()
    exp=experiment(control)
    spec=p.read(control/'reuse_image.json')
    root=control/'reduction';root.mkdir()
    row=dict(schema=reduce.SCHEMA,qualified=True,experiment_complete=True,selected_roles=list(p.ORDER),
        source_sha256=spec['source_sha256'],selected_scope_sha256=p.fingerprint(spec),
        checks=[dict(name='synthetic_control_only',passed=True)])
    write_json(root/'reduction.json',row)
    write_json(root/'inputs.json',{str(control/'experiment.json'):p.file_sha(control/'experiment.json')})
    name='OSDI_Evaluation/resubmission_replay/campaign_readiness/selected_switching/reduce.py'
    captured=root/'executed_source/reader.py';captured.parent.mkdir();captured.write_text('synthetic reader')
    # The fixture has an explicitly synthetic authority; it cannot admit a real
    # acquisition because actual source hashing fails at the guard boundary.
    for mode in p.MODES:
        s=p.read(control/(mode+'.json'));s['prospective_sources'][name]=p.file_sha(captured)
        s['source_sha256']=p.fingerprint(s['prospective_sources'])
        (control/(mode+'.json')).write_text(__import__('json').dumps(s))
    exp=p.make_experiment(control,{mode:p.read(control/(mode+'.json')) for mode in p.MODES})
    (control/'experiment.json').write_text(__import__('json').dumps(exp))
    spec=p.read(control/'reuse_image.json')
    row.update(source_sha256=spec['source_sha256'],selected_scope_sha256=p.fingerprint(spec))
    (root/'reduction.json').write_text(__import__('json').dumps(row))
    inputs={str(control/'experiment.json'):p.file_sha(control/'experiment.json')}
    for row in exp['scopes'].values():inputs[row['path']]=p.file_sha(row['path'])
    for row in exp['entries']:
        capture=Path(row['out']);capture.mkdir(parents=True)
        (capture/'synthetic_output.bin').write_bytes(b'not a GPU comparison')
        seal(capture)
        guard=Path(row['guard']);guard.write_text('synthetic guard')
        for path in (capture/'manifest.json',guard):inputs[str(path)]=p.file_sha(path)
    (root/'inputs.json').write_text(__import__('json').dumps(inputs))
    write_json(root/'source_manifest.json',dict(files=[dict(original=str(p.REPO/name),file='executed_source/reader.py',sha256=p.file_sha(captured))]))
    seal(root)
    full=p.make_scope(p.legacy(spec),'full200pilot',spec['prospective_sources'],dict(
        reduction=str(root),experiment=str(control/'experiment.json'),source_sha256=spec['source_sha256']))
    return full,root


def test_full_requires_fresh_complete_same_source_sealed_readiness(tmp_path):
    full,root=readiness(tmp_path)
    assert p.readiness_gate(full)['qualified']
    (root/'executed_source/reader.py').write_text('substitution')
    with pytest.raises(ValueError):p.readiness_gate(full)


def test_readiness_reverifies_raw_captures_not_only_their_manifest_hashes(tmp_path):
    full,_=readiness(tmp_path)
    p.readiness_gate(full)
    raw=tmp_path/'control12/runs/reference/synthetic_output.bin'
    raw.write_bytes(b'changed after the independent reduction')
    with pytest.raises(ValueError,match='artifact drift'):p.readiness_gate(full)


@pytest.mark.parametrize('fault',['failed','incomplete','missing_native','historical_schema','wrong_source','wrong_scope','wrong_reader'])
def test_readiness_semantic_mutations_refuse_even_when_resealed(tmp_path,fault):
    full,root=readiness(tmp_path)
    row=p.read(root/'reduction.json')
    if fault=='failed':row['checks'][0]['passed']=False
    elif fault=='incomplete':row['experiment_complete']=False
    elif fault=='missing_native':row['selected_roles'].remove('reference')
    elif fault=='historical_schema':row['schema']='r9aj-actual-switching-reduction/1'
    elif fault=='wrong_source':row['source_sha256']='f'*64
    elif fault=='wrong_scope':row['selected_scope_sha256']='e'*64
    else:
        manifest=p.read(root/'source_manifest.json');manifest['files'][0]['original']=str(p.REPO/'unknown.py')
        (root/'source_manifest.json').write_text(__import__('json').dumps(manifest))
    (root/'reduction.json').write_text(__import__('json').dumps(row));(root/'manifest.json').unlink();seal(root)
    with pytest.raises(ValueError):p.readiness_gate(full)


def test_environment_and_adapters_restore_after_startup_failure(monkeypatch):
    monkeypatch.setenv('DJINN_HOST_PAYLOAD_LIMIT_BYTES','123')
    monkeypatch.setenv('DJINN_HASH_MAPPED_PAGEOUT','1')
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH','1')
    original=service.old.p
    def fail(argv):
        assert service.old.p is p and os.environ.get('DJINN_HOST_PAYLOAD_LIMIT_BYTES') is None
        assert os.environ['DJINN_HASH_MAPPED_PAGEOUT']=='0'
        assert os.environ['DJINN_OFFLOOP_MODEL_LAUNCH']=='0'
        raise RuntimeError('startup')
    with patch.object(service.old,'main',fail):
        with pytest.raises(RuntimeError,match='startup'):service.main([])
    assert service.old.p is original
    assert os.environ['DJINN_HOST_PAYLOAD_LIMIT_BYTES']=='123' and os.environ['DJINN_HASH_MAPPED_PAGEOUT']=='1'
    assert os.environ['DJINN_OFFLOOP_MODEL_LAUNCH']=='1'


def test_source_closure_contains_complete_independent_reader():
    assert reduce.reader_sources()<=set(service.source_files())
    assert Path(prepare.__file__) in service.source_files()


def test_selected_guard_binds_exact_role_scope_and_module(tmp_path,monkeypatch):
    from .. import guard
    spec=fixture(tmp_path)
    scope=tmp_path/'scope.json';write_json(scope,spec)
    import importlib
    loaded=importlib.import_module(guard.BASE+'.selected_switching.protocol')
    monkeypatch.setattr(loaded,'load_scope',lambda path,**kw:p.read(path))
    command=[sys.executable,'-B','-m',service.MODULE,'public','--scope',str(scope),
             '--out',str(tmp_path/'capture'),'--i-have-gpu-approval']
    value,binding=guard.validate_launch('selected_switching',scope,command)
    assert value==spec and binding['lane']=='selected_switching'
    for index,value in ((3,'arbitrary.module'),(4,'worker'),(6,str(tmp_path/'other.json'))):
        bad=list(command);bad[index]=value
        with pytest.raises((ValueError,FileNotFoundError)):guard.validate_launch('selected_switching',scope,bad)


def test_preparation_freezes_both_stages_without_acquisition(tmp_path,monkeypatch):
    base=scope_fixture(tmp_path,'reuse_image');base_path=tmp_path/'base.json';write_json(base_path,base)
    paths=[]
    for name in sources():
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic source')
        paths.append(path)
    monkeypatch.setattr(p,'REPO',tmp_path)
    monkeypatch.setattr(service,'source_files',lambda:paths)
    monkeypatch.setattr(p.old,'load_scope',lambda *a,**kw:base)
    result=prepare.prepare(base_path,tmp_path/'bundle',sys.executable)
    assert result['acquisition'] is False and result['order']==['control12','full200pilot']
    full=p.read(tmp_path/'bundle/full200pilot/reuse_image.json')
    assert len(full['trace'])==200 and full['source_sha256']==result['source_sha256']
    assert full['readiness']['reduction']==str(tmp_path/'bundle/control12/reduction')
    assert not (tmp_path/'bundle/control12/reduction').exists()
    with pytest.raises(FileNotFoundError):p.readiness_gate(full)
    assert (tmp_path/'bundle/frozen_source/manifest.json').is_file()
    assert paths[0].read_bytes()==(tmp_path/'bundle/frozen_source/executed_source'/paths[0].relative_to(tmp_path)).read_bytes()


def test_captured_prospective_source_and_environment_must_agree(tmp_path,monkeypatch):
    spec=fixture(tmp_path)
    write_json(tmp_path/'protocol.json',spec)
    rows=[dict(file='executed_source/'+name,sha256=digest) for name,digest in spec['prospective_sources'].items()]
    write_json(tmp_path/'source_manifest.json',dict(files=rows))
    expected=('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES','DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES',
              'DJINN_RING_HOST_BACKING','DJINN_HASH_MAPPED_PAGEOUT','DJINN_OFFLOOP_MODEL_LAUNCH')
    env=dict(schema='e1-selected-environment/1',values={key:spec['worker_environment'][key] for key in expected},
             removed={'DJINN_HOST_PAYLOAD_LIMIT_BYTES':None})
    write_json(tmp_path/'selected_environment.json',env)
    monkeypatch.setattr(reduce,'_source',lambda *a:{} )
    reduce.source_check(tmp_path,'baseline')
    env['removed']['DJINN_HOST_PAYLOAD_LIMIT_BYTES']='8589934592'
    (tmp_path/'selected_environment.json').write_text(__import__('json').dumps(env))
    with pytest.raises(ValueError,match='host policy'):reduce.source_check(tmp_path,'baseline')
    rows[0]['sha256']='b'*64
    (tmp_path/'source_manifest.json').write_text(__import__('json').dumps(dict(files=rows)))
    with pytest.raises(ValueError,match='frozen source'):reduce.source_check(tmp_path,'baseline')


def test_comparison_retains_slow_public_every_endpoint_and_late_ordinal():
    def summary(multiplier):
        return dict(endpoint='complete endpoint',requests=[dict(ordinal=i,model='llama7b',hit=bool(i%2),
            response_ns=100*multiplier,service_cycle_ns=110*multiplier,close_ns=10*multiplier) for i in range(200)],
            totals_ns=dict(response_ns=20000*multiplier))
    values=dict(baseline=summary(1),reuse_image_0=summary(3))
    result=reduce.comparison(values)[0]
    assert len(result['requests'])==200 and result['response_ratio']==3
    assert result['requests'][199]['public']['close_ns']==30
    values['reuse_image_0']['requests'][199]['hit']=False
    with pytest.raises(ValueError):reduce.comparison(values)
