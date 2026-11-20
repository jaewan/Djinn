"""Source-bound responsibility/LOC accounting; never a developer-effort proxy."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PATHS={
 'djinn_executor':'djinn/server/continuation_executor.py',
 'djinn_heads':'djinn/server/head_continuation.py',
 'djinn_store':'djinn/server/persistent_state_store.py',
 'djinn_kv':'djinn/server/multi_tenant/kv_session_manager.py',
 'nn_residual':'OSDI_Evaluation/resubmission_continuation/nnsight_backend.py',
 'nn_heads':'OSDI_Evaluation/resubmission_continuation/head_nnsight_backend.py',
 'nn_capture':'OSDI_Evaluation/resubmission_continuation/nnsight_qualification.py',
 'nn_factored':'OSDI_Evaluation/resubmission_continuation/c3_factored.py',
 'djinn_controls':'OSDI_Evaluation/resubmission_continuation/test_head_continuation.py',
 'nn_controls':'OSDI_Evaluation/resubmission_continuation/test_c3_factored.py'}


def inventory(path):
    text=path.read_text();tree=ast.parse(text);lines=text.splitlines()
    def loc(start,end):return sum(bool(line.strip()) and not line.lstrip().startswith('#') for line in lines[start-1:end])
    definitions={}
    def visit(node,prefix=''):
        for item in getattr(node,'body',[]):
            if isinstance(item,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                name=prefix+item.name
                definitions[name]=dict(line=item.lineno,end_line=item.end_lineno,
                    physical_nonblank_noncomment_lines=loc(item.lineno,item.end_lineno),
                    ast_sha256=hashlib.sha256(ast.dump(item,include_attributes=False).encode()).hexdigest())
                visit(item,name+'.')
    visit(tree)
    return dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        physical_lines=len(lines),physical_nonblank_noncomment_lines=loc(1,len(lines)),definitions=definitions)


def account():
    sources={name:inventory(ROOT/path) for name,path in PATHS.items()}
    rows=[
      ('producer/scientific sites','ContinuationExecutor._capture + capture_heads',
       'original residual capture/resume and head capture/resume unchanged','adapter-specific in both'),
      ('owner/model/role lookup','ContinuationExecutor._get + Record',
       'OwnerTable.__getitem__ -> OwnerRecords.get; separate producer namespaces',
       'NN fixed-model worker is a valid simpler premise; owner strings are not authentication'),
      ('retained originals','PersistentStateStore.persist + TensorMember',
       'OwnerTable.__setitem__ -> OwnerRecords.put; original adapters retain independent snapshots',
       'common metadata/reference ownership; scientific capture remains specialized'),
      ('working values and placement','borrow_many_for_execution + allocation preflight',
       'original NN adapters restore selected immutable values and clone working prefixes',
       'NN serialized history requires no versioned CAS/export/asynchronous borrow protocol'),
      ('result materialization','existing execution/response path + head score selection',
       'original residual CPU output and head _scores',
       'same requested scientific outputs; environment-specific native controls'),
      ('owner close','release_session_metadata + PersistentStateStore.release_session',
       'both composed adapters call OwnerRecords.close',
       'closing old producer owner preserves another head owner; same-owner close releases all namespaces'),
      ('physical parking/admission','existing persistent-store parking and preflight',
       'residual already retains CPU originals; head selected CPU/device placement',
       'extra Djinn capability; not required for the immediate serialized head history'),
      ('KV ownership','specialized KVSessionManager/HostSwapPool',
       'not exercised by this residual/head factoring history',
       'not a common KV/activation-store claim')]
    return dict(schema='c3-capable-factoring-accounting/1',sources=sources,
       required_responsibilities=[dict(responsibility=a,djinn=b,capable_composition=c,interpretation=d) for a,b,c,d in rows],
       implementation=dict(original_nn_adapters_preserved=True,new_shared_nn_wrapper_implemented=True,
           new_wrapper_physical_nonblank_noncomment_lines=sources['nn_factored']['physical_nonblank_noncomment_lines'],
           original_nn_adapter_lines=sum(sources[name]['physical_nonblank_noncomment_lines'] for name in ('nn_residual','nn_heads')),
           shared_wrapper_is_additional_code=True,net_code_reduction_claim=False),
       loc_definition='Physical nonblank lines whose stripped prefix is not #, including docstrings. Whole implementation scope; not an exercised-line or effort estimate.',
       functional_scope='Existing GPT-2 seed17 residual/head CPU history: same source fixture/inputs, independent originals, repeated patches, foreign owner and close. Original and factored NN outputs compared directly; independent head replay controls remain.',
       engineering_effort=None,comparative_engineering_savings=None,performance_qualified=False,
       conclusion='Both implementations now demonstrate common owner/backing/close factoring for two producers. This comparison removes the proposed-only NN factoring gap; it does not establish lower engineering effort for either side.',
       limitations=['NN uses its isolated pinned environment; CPU controls do not qualify a GPU performance endpoint.',
          'Added wrapper LOC is measured source size, not historical effort or maintainability.',
          'No new pressure, migration, asynchronous close, or crash-durability obligation is imposed.',
          'Matched developer-task/maintenance effort was not measured; no defensible savings number follows.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.out.open('x') as f:json.dump(account(),f,indent=2)

if __name__=='__main__':main()
