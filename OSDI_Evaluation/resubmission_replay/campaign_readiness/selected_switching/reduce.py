"""Independent selected-policy comparison; retain the complete image/wire gate."""
from pathlib import Path
import sys
from unittest.mock import patch
from ..retirement import reduce as old
from ..retirement import owned_reduce
from . import protocol as p

MODULE='OSDI_Evaluation.resubmission_replay.campaign_readiness.selected_switching.service'
SCHEMA='e1-selected-immutable-reduction/1'
_guard,_source,_outcome,_evaluate=old.guard_check,old.source_check,old.outcome,old.evaluate


def reader_sources():
    return {Path(__file__),Path(p.__file__),Path(owned_reduce.__file__),Path(p.old.__file__),Path(p.owned.__file__),
        Path(old.__file__),Path(old.__file__).with_name('test_reduce.py'),Path(old.actual.__file__),
        Path(old.switching.__file__),Path(old.ledger.__file__),Path(old.policy.__file__),Path(p.switching.__file__),
        Path(p.switching.actual.__file__),Path(p.switching.actual.original.__file__),Path(p.switching.recipe.__file__),
        Path(p.switching.recipe.contract.__file__),Path(sys.modules[old.actual.memory.__module__].__file__),
        Path(sys.modules[old.verify.__module__].__file__),*Path(__file__).parent.glob('test_*.py')}


def guard_check(path,capture,spec,role):return _guard(path,capture,spec,role,lane='selected_switching')


def source_check(root,role):
    value=_source(root,role)
    spec=old.read(root/'protocol.json')
    rows=old.read(root/'source_manifest.json')['files']
    captured={row['file'].removeprefix('executed_source/'):row['sha256'] for row in rows}
    old.require(all(captured.get(name)==digest for name,digest in spec['prospective_sources'].items()),
                'capture does not match prospectively frozen source')
    env=old.read(root/'selected_environment.json')
    expected=('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES','DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES',
              'DJINN_RING_HOST_BACKING','DJINN_HASH_MAPPED_PAGEOUT','DJINN_OFFLOOP_MODEL_LAUNCH')
    old.require(env==dict(schema='e1-selected-environment/1',
        values={key:spec['worker_environment'][key] for key in expected},
        removed={key:None for key in spec['ambient_removed']}),'selected host policy was not observed')
    return value


def comparison(summaries):
    if 'baseline' not in summaries or 'reuse_image_0' not in summaries:return []
    baseline,public=summaries['baseline'],summaries['reuse_image_0']
    old.require(len(baseline['requests'])==len(public['requests']),'comparison request count differs')
    rows=[]
    for native,remote in zip(baseline['requests'],public['requests']):
        old.require(all(native[k]==remote[k] for k in ('ordinal','model','hit')),'comparison changes LRU work/order')
        rows.append(dict(ordinal=native['ordinal'],model=native['model'],hit=native['hit'],
            baseline={k:v for k,v in native.items() if k.endswith('_ns')},
            public={k:v for k,v in remote.items() if k.endswith('_ns')}))
    return [dict(requests=rows,baseline_endpoint=baseline['endpoint'],public_endpoint=public['endpoint'],
        baseline_totals_ns=baseline['totals_ns'],public_totals_ns=public['totals_ns'],
        response_ratio=public['totals_ns']['response_ns']/baseline['totals_ns']['response_ns'],
        scope='single fixed-order instrumented capable-comparator result; complete endpoints differ by transport; no isolated RPC tax or stable speedup estimate')]


def outcome(checks,**kwargs):
    value=_outcome(checks,**kwargs)
    value['scope']='selected original control12/full200 immutable-image public versus capable retained pinned-host LRU; no publication statistics'
    return value


def evaluate(experiment,*,through):
    result=_evaluate(experiment,through=through)
    spec=p.read(experiment['scopes']['reuse_image']['path'])
    result.update(selected_scope_sha256=p.fingerprint(spec),source_sha256=spec['source_sha256'],stage=spec['stage'])
    return result


def main(argv=None):
    extras=reader_sources()
    with patch.object(old,'p',p),patch.object(old,'MODULE',MODULE),patch.object(old,'SCHEMA',SCHEMA), \
         patch.object(old,'ORDER',p.ORDER),patch.object(old,'guard_check',guard_check),patch.object(old,'source_check',source_check), \
         patch.object(old,'raw_wire_loader',owned_reduce.owned_wire_loader),patch.object(old,'paired_summaries',comparison), \
         patch.object(old,'outcome',outcome),patch.object(old,'evaluate',evaluate):
        return old.main(argv,extra_sources=extras)


if __name__=='__main__':raise SystemExit(main())
