"""Prospective control12/full200 selection; preserve historical scopes unchanged."""
import copy
from pathlib import Path
import re
from ..retirement_owned import protocol as owned
from ..retirement import protocol as old

SCHEMA='e1-selected-immutable-switching/1'
EXPERIMENT_SCHEMA='e1-selected-immutable-experiment/1'
ORDER=('reference','baseline','reuse_image_0')
MODES=old.MODES
STAGES=('control12','full200pilot')
KEYS,GIB=old.KEYS,old.GIB
read,require,fingerprint,file_sha,cache_root=old.read,old.require,old.fingerprint,old.file_sha,old.cache_root
switching,expected_owners=old.switching,old.expected_owners
EVIDENCE=owned.EVIDENCE
REPO=Path(__file__).resolve().parents[4]


def fixed_fields(stage, mode):
    require(stage in STAGES and mode in MODES,'selected stage/mode differs')
    fields=old.fixed_fields(mode)
    control=switching.fixed_fields('control12'); selected=switching.fixed_fields(stage)
    for key in control:
        if control[key]!=selected[key]:fields[key]=selected[key]
    fields.update(schema=SCHEMA,output_evidence=copy.deepcopy(EVIDENCE),
        purpose='original_roster_selected_immutable_policy_comparison',
        timing_claim='single_instrumented_original_trace_comparison; no_publication_statistics_or_RPC_subtraction',
        selection='reuse_image_public_vs_capable_pinned_host_LRU',
        runtime_host_policy='existing_retired_image_provider; whole_image_union_and_sampled_RSS; no_auxiliary_common_payload_cap',
        ambient_removed=['DJINN_HOST_PAYLOAD_LIMIT_BYTES'],
        deadline_basis='unchanged selected switching control1800/full6000 seconds; no widening after failure')
    fields['worker_environment']=dict(fields['worker_environment'],
        DJINN_RETAIN_IMMUTABLE_HOST_SOURCES='0',DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES=str(16*2**20),
        DJINN_RING_HOST_BACKING='pinned',DJINN_HASH_MAPPED_PAGEOUT='0',DJINN_OFFLOOP_MODEL_LAUNCH='0')
    return fields


def legacy(spec):
    """Validate retained asset and historical links without relabeling a capture."""
    return {**old.fixed_fields(spec['retirement_mode']),**{key:copy.deepcopy(spec[key]) for key in
        ('models','asset_receipt_sha256','accepted_qualification','accepted_controls')}}


def prior_scope(spec,stage='control12'):return old.prior_scope(legacy(spec),stage)


def make_scope(base,stage,sources,readiness):
    old.validate_scope(base)
    spec={**fixed_fields(stage,base['retirement_mode']),**{key:copy.deepcopy(base[key]) for key in
        ('models','asset_receipt_sha256','accepted_qualification','accepted_controls')},
        'prospective_sources':dict(sources),'source_sha256':fingerprint(sources),'readiness':readiness}
    return validate_scope(spec)


def validate_scope(spec,files=False):
    fixed=fixed_fields(spec.get('stage'),spec.get('retirement_mode'))
    extra={'models','asset_receipt_sha256','accepted_qualification','accepted_controls',
           'prospective_sources','source_sha256','readiness'}
    require(set(spec)==set(fixed)|extra and all(fingerprint(spec[k])==fingerprint(v) for k,v in fixed.items()),
            'exact selected workload/resource/endpoint contract differs')
    old.validate_scope(legacy(spec),files=files)
    sources=spec['prospective_sources']
    require(isinstance(sources,dict) and sources and spec['source_sha256']==fingerprint(sources),'missing prospective source identity')
    required={'djinn/server/model_cache_v23.py',
        'OSDI_Evaluation/resubmission_replay/campaign_readiness/selected_switching/protocol.py',
        'OSDI_Evaluation/resubmission_replay/campaign_readiness/selected_switching/service.py',
        'OSDI_Evaluation/resubmission_replay/campaign_readiness/selected_switching/reduce.py'}
    require(required<=set(sources),'selected source closure missing')
    for name,digest in sources.items():
        path=Path(name)
        require(not path.is_absolute() and '..' not in path.parts and isinstance(digest,str)
                and re.fullmatch('[0-9a-f]{64}',digest),'invalid selected source manifest')
        if files:require((REPO/path).is_file() and file_sha(REPO/path)==digest,'selected source changed: '+name)
    gate=spec['readiness']
    if spec['stage']=='control12':require(gate is None,'readiness control cannot inherit itself')
    else:
        require(isinstance(gate,dict) and set(gate)=={'reduction','experiment','source_sha256'}
                and gate['source_sha256']==spec['source_sha256']
                and all(Path(gate[k]).is_absolute() for k in ('reduction','experiment')),'full200 readiness binding differs')
        if files:readiness_gate(spec)
    return spec


def readiness_gate(spec):
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    gate=spec['readiness'];root=Path(gate['reduction'])
    verify(root)
    result=read(root/'reduction.json');experiment=read(gate['experiment'])
    validate_experiment(experiment,files=False)
    control=read(experiment['scopes']['reuse_image']['path'])
    validate_scope(control,files=False)
    require(control['stage']=='control12' and control['source_sha256']==spec['source_sha256']
            and control['models']==spec['models'],'readiness is not matching original control')
    require(result.get('schema')=='e1-selected-immutable-reduction/1' and result.get('qualified') is True
            and result.get('experiment_complete') is True and result.get('selected_roles')==list(ORDER)
            and result.get('source_sha256')==spec['source_sha256']
            and result.get('selected_scope_sha256')==fingerprint(control)
            and result.get('checks') and all(row.get('passed') is True for row in result['checks']),
            'full200 requires the complete new same-source readiness comparison')
    inputs=read(root/'inputs.json')
    required_inputs={str(Path(gate['experiment']).resolve()),
        *(row['path'] for row in experiment['scopes'].values()),
        *(str(Path(row['out'])/'manifest.json') for row in experiment['entries']),
        *(row['guard'] for row in experiment['entries'])}
    require(required_inputs<=set(inputs),'readiness omits expected role/guard/scope inputs')
    require(inputs.get(str(Path(gate['experiment']).resolve()))==file_sha(gate['experiment']),
            'readiness reader did not bind expected experiment')
    for name,digest in inputs.items():
        path=Path(name)
        require(path.is_file() and file_sha(path)==digest,'readiness input changed')
        if path.name=='manifest.json':verify(path.parent)
    readers=read(root/'source_manifest.json')['files']
    require(readers and len({row['original'] for row in readers})==len(readers),'readiness reader identity missing/duplicate')
    for row in readers:
        source=Path(row['original'])
        require(source.is_relative_to(REPO) and spec['prospective_sources'].get(str(source.relative_to(REPO)))==row['sha256'],
                'readiness reader not in prospective source authority')
        captured=root/row['file']
        require(captured.resolve().is_relative_to(root.resolve()) and file_sha(captured)==row['sha256'],
                'readiness captured reader changed')
    return result


def load_scope(path,verify_payloads=True):return validate_scope(read(path),files=verify_payloads)

def comparison_fingerprint(spec):
    validate_scope(spec)
    return fingerprint({k:v for k,v in spec.items() if k!='retirement_mode'})


def predictions(spec):
    validate_scope(spec)
    result=switching.predictions(prior_scope(spec,spec['stage']))
    result['public']['candidate_trace_weight_d2h_bytes']=result['public']['trace_weight_d2h_bytes']
    result['public']['trace_weight_d2h_bytes']=0 if spec['retirement_mode']=='reuse_image' else result['public']['trace_weight_d2h_bytes']
    result['public']['mode']=spec['retirement_mode']
    result['public']['unique_parameter_image_bytes']=spec['image_policy']['unique_parameter_image_bytes']
    return result


def role_mode(name):
    require(name in ORDER,'unknown selected role')
    return ('public','reuse_image') if name=='reuse_image_0' else (name,'copy_back')


def make_experiment(root,specs):
    root=Path(root).resolve()
    require(set(specs)==set(MODES),'both compatibility scopes required')
    identities={comparison_fingerprint(spec) for spec in specs.values()}
    require(len(identities)==1,'selected compatibility scopes differ beyond mode')
    scopes={mode:dict(path=str(root/(mode+'.json')),sha256=fingerprint(specs[mode])) for mode in MODES}
    entries=[]
    for name in ORDER:
        role,mode=role_mode(name)
        entries.append(dict(name=name,role=role,mode=mode,scope_path=scopes[mode]['path'],scope_sha256=scopes[mode]['sha256'],
                            out=str(root/'runs'/name),guard=str(root/'runs'/(name+'.status.json'))))
    return dict(schema=EXPERIMENT_SCHEMA,comparison_sha256=identities.pop(),scopes=scopes,entries=entries)


def validate_experiment(value,files=False):
    require(set(value)=={'schema','comparison_sha256','scopes','entries'} and value['schema']==EXPERIMENT_SCHEMA,
            'selected experiment schema differs')
    require(set(value['scopes'])==set(MODES),'selected compatibility scopes missing')
    specs={mode:load_scope(row['path'],verify_payloads=files) for mode,row in value['scopes'].items()}
    root=Path(value['scopes']['copy_back']['path']).parent
    require(make_experiment(root,specs)==value,'selected order/paths/scope identities differ')
    return value
