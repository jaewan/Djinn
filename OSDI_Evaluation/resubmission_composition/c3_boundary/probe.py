"""CPU counterexample to unrestricted state-program atomicity, not a PASS.

The real store, validator, bounded executor and dispatcher execute tiny tensors.
Only the executor device is selected CPU; no server, GPU or model is started.
The parent CLI gives the child a finite timeout and seals fresh observations.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CONTINUATION = REPO / 'OSDI_Evaluation/resubmission_continuation'
sys.path[:0] = [str(REPO), str(CONTINUATION)]

CASES = ('pure_failure', 'inplace_failure', 'view_inplace_failure', 'pure_success')
SCHEMAS = ('add.Tensor', 'add_.Tensor', 'add.out', 'view.default',
           'rand_like.default', 'batch_norm.default', 'gru_cell.default')
SOURCE_NAMES = (
    'djinn/core/state_program.py', 'djinn/core/state_transition.py',
    'djinn/core/dtype_registry.py', 'djinn/server/state_program_executor.py',
    'djinn/server/subgraph_executor.py', 'djinn/server/persistent_state_store.py',
    'djinn/server/server.py', 'djinn/frontend/core/universal_dispatcher.py',
    'djinn/frontend/core/operator_identity.py',
    'djinn/frontend/core/execution_mode.py',
    'djinn/frontend/core/capability_manifest.py',
    'djinn/evaluation/state_program_workloads.py',
)


def require_cpu_environment():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('requires an explicitly empty CUDA_VISIBLE_DEVICES')


def request_for(case):
    """Use the production digest; no counterfeit prevalidated program path."""
    from djinn.core.state_program import STATE_PROGRAM_SCHEMA_VERSION, state_program_digest
    if case not in CASES:
        raise ValueError('unknown case')
    source = 1
    operations = []
    if case == 'view_inplace_failure':
        operations.append(dict(op_id=2, operation='aten::view.default', inputs=[
            1, {'type': 'list', 'value': [{'type': 'scalar', 'value': 2}]}], kwargs={}))
        source = 2
    output = 3
    operations.append(dict(op_id=output,
        operation='aten::add_.Tensor' if 'inplace' in case else 'aten::add.Tensor',
        inputs=[source, {'type': 'scalar', 'value': 10.0}], kwargs={}))
    if case != 'pure_success':
        operations.append(dict(op_id=4, operation='aten::view.default', inputs=[
            output, {'type': 'list', 'value': [{'type': 'scalar', 'value': 3}]}], kwargs={}))
        output = 4
    request = dict(schema_version=STATE_PROGRAM_SCHEMA_VERSION, session_id='A',
        transition_id='bounded-boundary-' + case, expected_versions={'a': 0},
        state_inputs={1: 'a'}, input_tensors={}, operations=operations,
        state_outputs={'a': output}, result_outputs={})
    request['program_digest'] = state_program_digest(**{k: request[k] for k in (
        'session_id', 'transition_id', 'expected_versions', 'operations',
        'state_inputs', 'state_outputs', 'input_tensors', 'result_outputs')})
    return request


def run_case(case):
    require_cpu_environment()
    import torch
    from djinn.frontend.core.execution_mode import current_mode
    from djinn.server.persistent_state_store import PersistentStateStore
    from djinn.server.state_program_executor import execute_state_program, validate_state_program
    from djinn.server.subgraph_executor import SubgraphExecutor

    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA was already initialized')
    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    original = torch.tensor([1.0, 2.0])
    store.persist(state_id='a', session_id='A', tensor=original)
    store.persist(state_id='unrelated', session_id='B', tensor=torch.tensor([7.0]))
    executor = SubgraphExecutor(0)
    # The constructor only records cuda:0; select CPU without replacing a method.
    executor.device = torch.device('cpu')
    request = request_for(case)
    observation = dict(case=case, mode=current_mode(), request=request,
        executor_class=type(executor).__module__ + '.' + type(executor).__qualname__,
        executor_device=str(executor.device), production_methods_replaced=False,
        original=original.tolist(), validator_accepted=False,
        error=None, receipt=None, cleanup_completed=False)
    try:
        validate_state_program(request)
        observation['validator_accepted'] = True
        try:
            observation['receipt'] = execute_state_program(store=store,
                executor=executor, request=request, publication_guard=nullcontext)
        except Exception as exc:
            observation['error'] = dict(type=type(exc).__name__, message=str(exc))
        value, version = store.read_versioned(state_id='a', session_id='A')
        other, other_version = store.read_versioned(state_id='unrelated', session_id='B')
        observation.update(stored=value.tolist(), version=version,
            unrelated=other.tolist(), unrelated_version=other_version,
            active_borrows=store._entries['a'].active_borrows,
            transition_receipts=len(store._transition_receipts),
            completed_subgraphs=executor.stats['subgraphs_executed'])
    finally:
        store.release_session('A')
        store.release_session('B')
        observation.update(entries_after_close=store.stats()['entries'],
            cleanup_completed=True, cuda_initialized=torch.cuda.is_initialized())
    return observation


def schema_inventory():
    """Read installed overload metadata, not a general effect-safety proof."""
    import torch
    rows = {}
    for name in SCHEMAS:
        packet, overload = name.split('.', 1)
        op = getattr(getattr(torch.ops.aten, packet), overload)
        schema = str(op._schema)
        rows[name] = dict(schema=schema,
            schema_sha256=hashlib.sha256(schema.encode()).hexdigest(),
            is_mutable=bool(op._schema.is_mutable), tags=sorted(map(str, op.tags)),
            arguments=[dict(name=arg.name, alias=None if arg.alias_info is None else
                dict(is_write=bool(arg.alias_info.is_write),
                     before=sorted(arg.alias_info.before_set), after=sorted(arg.alias_info.after_set)))
                for arg in op._schema.arguments])
    return rows


def collect():
    require_cpu_environment()
    import torch
    from djinn.evaluation.state_program_workloads import state_program_spec
    torch.set_num_threads(1)
    return dict(schema='c3-state-boundary-observation/1', python=sys.version,
        torch=torch.__version__, torch_file=torch.__file__,
        scope='actual CPU store/validator/executor/dispatcher; no socket, epoch authority, model or GPU',
        cases={name: run_case(name) for name in CASES}, schemas=schema_inventory(),
        existing_app_operators={name: sorted({op['operation'] for op in state_program_spec(name).operations})
            for name in ('gru', 'kalman', 'conjugate_gradient')},
        cuda_initialized=torch.cuda.is_initialized())


def assess(observation):
    """A diagnostic CONFIRMED means the known gap exists, not runtime safety."""
    checks = []
    def check(name, ok):
        checks.append(dict(name=name, pass_=bool(ok)))
    check('observation_schema', observation.get('schema') == 'c3-state-boundary-observation/1')
    check('no_cuda_initialization', observation.get('cuda_initialized') is False)
    cases = observation.get('cases', {})
    check('complete_case_inventory', set(cases) == set(CASES))
    for name in CASES:
        row = cases.get(name, {})
        check(name + ':identity', row.get('case') == name)
        # JSON converts integer graph-map keys to strings across the child pipe.
        check(name + ':bound_request', json.dumps(row.get('request'), sort_keys=True,
              allow_nan=False) == json.dumps(request_for(name), sort_keys=True, allow_nan=False))
        check(name + ':actual_cpu_path', row.get('executor_class') ==
              'djinn.server.subgraph_executor.SubgraphExecutor' and
              row.get('executor_device') == 'cpu' and
              row.get('production_methods_replaced') is False and row.get('mode') == 'broad')
        check(name + ':schema_accepted', row.get('validator_accepted') is True)
        check(name + ':original', row.get('original') == [1.0, 2.0])
        check(name + ':other_owner_unchanged', row.get('unrelated') == [7.0] and row.get('unrelated_version') == 0)
        check(name + ':cleaned', row.get('cleanup_completed') is True and row.get('entries_after_close') == 0
              and row.get('active_borrows') == 0 and row.get('cuda_initialized') is False)
        if name != 'pure_success':
            error = row.get('error') or {}
            check(name + ':actual_later_operator_error', error.get('type') == 'RuntimeError'
                  and "shape '[3]' is invalid for input of size 2" in error.get('message', ''))
            check(name + ':no_publication', row.get('version') == 0 and row.get('transition_receipts') == 0
                  and row.get('receipt') is None and row.get('completed_subgraphs') == 0)
            check(name + ':observed_bytes', row.get('stored') ==
                  ([11.0, 12.0] if 'inplace' in name else [1.0, 2.0]))
        else:
            receipt = row.get('receipt') or {}
            check(name + ':successful_publication', row.get('error') is None and
                  row.get('stored') == [11.0, 12.0] and row.get('version') == 1 and
                  row.get('transition_receipts') == 1 and row.get('completed_subgraphs') == 1 and
                  receipt.get('versions') == {'a': 1} and receipt.get('replayed') is False)
    return dict(schema='c3-state-boundary-verdict/1',
        diagnostic_confirmed=all(item['pass_'] for item in checks),
        runtime_correctness_qualified=False, c3_value_established=False,
        checks=checks, errors=[item['name'] for item in checks if not item['pass_']])


def main():
    if sys.argv[1:] == ['_observe']:
        print(json.dumps(collect(), allow_nan=False))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args()
    require_cpu_environment()
    if not 1 <= args.timeout_s <= 120:
        parser.error('timeout must be between 1 and 120 seconds')
    import evidence
    # Preserve actual relevant runtime sources plus the reused capture helper.
    out = evidence.snapshot(args.out, extra=[HERE / name for name in
        ('probe.py', 'test_probe.py', 'README.md')] + [REPO / name for name in SOURCE_NAMES])
    code = 1
    try:
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '_observe']
        child = subprocess.run(command, capture_output=True, text=True,
            timeout=args.timeout_s, check=False,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                     OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        evidence.write_json(out / 'child.json', dict(command=command,
            timeout_s=args.timeout_s, returncode=child.returncode,
            stdout=child.stdout, stderr=child.stderr))
        if child.returncode != 0:
            raise RuntimeError('bounded observation child failed')
        observation = json.loads(child.stdout)
        evidence.write_json(out / 'observations.json', observation)
        verdict = assess(observation)
        manifest = json.loads((out / 'source_manifest.json').read_text())
        drift = [row['original'] for row in manifest['files']
                 if evidence.digest(row['original']) != row['sha256']]
        if drift:
            raise RuntimeError('source changed during diagnostic: ' + repr(drift))
        evidence.write_json(out / 'verdict.json', verdict)
        code = 0 if verdict['diagnostic_confirmed'] else 1
        print(json.dumps({k: verdict[k] for k in
            ('diagnostic_confirmed', 'runtime_correctness_qualified', 'c3_value_established', 'errors')}))
    except BaseException as exc:
        evidence.write_json(out / 'failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        print(json.dumps(dict(error=repr(exc))), file=sys.stderr)
    finally:
        evidence.seal(out)
        evidence.verify(out)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
