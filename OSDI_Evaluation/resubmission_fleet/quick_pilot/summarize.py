"""Re-read single-pass diagnostic evidence, never infer fleet performance."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fleet_common import REPO, capture, digest, identity, seal, verify, write_json
from contract_checks import generation_checks, teardown_checks


def read(path):
    return json.loads(Path(path).read_text())


def monitor_record(directory):
    verify(directory)
    result = read(directory / 'result.json')
    raw = read(directory / 'worker.status.json')
    if result['monitor'] != raw:
        raise ValueError('launcher status differs from raw record')
    own = [json.loads(line) for line in (directory / 'worker.events.jsonl').read_text().splitlines()]
    child = [json.loads(line) for line in (directory / 'worker.child_events.jsonl').read_text().splitlines()]
    events = sorted(own + child, key=lambda r:r['monotonic_ns'])
    selected = [r for r in events if r['event'] in ('worker_body_begin','worker_body_complete',
        'worker_capture_sealed','references_release_begin','references_release_complete',
        'driver_exit','safety_failure','census_query_error','cleanup_signal')]
    return dict(directory=str(directory), manifest_sha256=digest(directory / 'manifest.json'),
        valid=raw['valid_capture'], returncode=raw['returncode'], failures=raw['failures'],
        final_gpu_census=raw['final_gpu_census'], cleanup=raw['owned_process_cleanup'],
        queries=raw['queries'], lifecycle=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    out = capture(args.out.resolve(), extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
    try:
        records = [monitor_record(root/name) for name in ('teardown_v1','teardown_small_v1','projection_v1')]
        summary = dict(schema='r9t-summary/1', monitor_records=records,
                       scope='single-pass diagnostics only; no capacity, service speedup, significance or novelty')
        summary['teardown_observation_checks'] = {}
        for name, count in (('teardown_v1',80), ('teardown_small_v1',1)):
            observed = read(root/name/'acquisition/result.json')['checks']
            checks = teardown_checks(observed, count)
            summary['teardown_observation_checks'][name] = checks
            if not checks or not all(value is True for value in checks.values()):
                raise ValueError(f'{name}: invalid recorded teardown observations')
        # A failed large-pool monitor stays failed even when its body observations
        # validate. These are CPU checks, not a second GPU execution or root cause.
        for record in records[1:]:
            if not record['valid'] or record['returncode'] != 0 or record['final_gpu_census']:
                raise ValueError('small-control/projection capture is not qualified')
        directory = root / 'projection_v1'
        if (directory/'acquisition/result.json').exists():
            import torch
            from r9s_histories import extract_reference
            from r9s_oracle import reduce_scores
            raw = read(directory/'acquisition/result.json')
            native = REPO/'artifacts/resubmission/20260908_r9s/native_workload_8192_v2'
            oracle = REPO/'artifacts/resubmission/20260908_r9s/fp32_native_workload_8192_v2'
            for source in (native, oracle):
                verify(source)
            ref, scores = read(native/'reference.json'), read(oracle/'scores.json')
            if not reduce_scores(extract_reference(ref['fixture'],ref),scores)['qualified']:
                raise ValueError('independent numerical source no longer qualifies')
            if [c['case'] for c in raw['cases']] != ['r9r-s000','r9r-s078']:
                raise ValueError('missing or changed selected cases')
            book = {(r['prefix_sha256'],r['target_id']):r for r in scores['rows']}
            observations = []
            for case in raw['cases']:
                if set(case['arms']) != {'ordinary','candidate'} or any(len(a)!=2 for a in case['arms'].values()):
                    raise ValueError('missing arm/visit')
                for visit in range(2):
                    a,b = [case['arms'][name][visit] for name in ('ordinary','candidate')]
                    va,vb = [torch.load(directory/'acquisition'/v['tensors'], map_location='cpu', weights_only=True) for v in (a,b)]
                    if len(va['steps']) != 2 or len(vb['steps']) != 2:
                        raise ValueError('missing step observation')
                    expected = next(r for r in ref['rows'] if (r['id'],r['visit'])==(case['case'],visit))
                    native_vector=torch.load(native/f'{case["case"]}-v{visit}-cached-logits.pt', map_location='cpu',weights_only=True)
                    independent=[]
                    for row,vectors in ((a,va),(b,vb)):
                        contract = generation_checks(row,vectors['steps'],vectors['final'])
                        if not contract or not all(value is True for value in contract.values()):
                            raise ValueError(f'{case["case"]}/{row["arm"]}/v{visit}: {contract}')
                        finite = all(bool(torch.isfinite(t).all()) for t in [*vectors['steps'],vectors['final']])
                        token_checks=[]
                        for step,token in enumerate(row['generated_ids']):
                            witness=book.get((identity(row['full_prompt_ids']+row['generated_ids'][:step]),token))
                            token_checks.append(witness is not None and witness['max_logit']-witness['selected_logit']<=.05)
                        independent.append(dict(finite=finite,ids_equal=row['generated_ids']==expected['generated_ids'],
                            prompt_equal=row['full_prompt_ids']==expected['prompt_ids'],
                            final_exact=torch.equal(vectors['final'].flatten(),native_vector.flatten()),
                            token_scores_covered=len(token_checks)==2 and all(token_checks),
                            cache_boundary=row['cache_length']==len(row['full_prompt_ids'])+1))
                        if not all(value is True for value in independent[-1].values()):
                            raise ValueError(f'{case["case"]}/{row["arm"]}/v{visit}: native/numerical disagreement')
                        independent[-1]['generation_contract_checks'] = contract
                    comparisons = dict(ids_equal=a['generated_ids']==b['generated_ids'],
                        prefixes_equal=a['full_prompt_ids']==b['full_prompt_ids'],
                        final_exact=torch.equal(va['final'], vb['final']),
                        internal_steps_exact=[torch.equal(x,y) for x,y in zip(va['steps'],vb['steps'],strict=True)])
                    observations.append(dict(case=case['case'],visit=visit,
                        comparisons=comparisons, ordinary_peak_bytes=a['transient_peak_bytes'],
                        candidate_peak_bytes=b['transient_peak_bytes'],
                        ordinary_wall_s=a['wall_s'],candidate_wall_s=b['wall_s'],
                        ordinary_cuda_ms=a['cuda_event_ms'],candidate_cuda_ms=b['cuda_event_ms'],
                        ordinary_ids=a['generated_ids'],candidate_ids=b['generated_ids'],
                        candidate_projection=b['projection'],
                        native_output_checks={arm:{key:case['arms'][arm][visit][key] for key in
                            ('native_ids_equal','native_prompt_equal','native_final_vector_exact','step_vector_contract','projection_exercised')}
                            for arm in ('ordinary','candidate')},
                        numerical={arm:case['arms'][arm][visit]['numerical'] for arm in ('ordinary','candidate')}))
                    observations[-1]['independent_native_and_score_reduction']=independent
            summary.update(projection=observations, acquisition_checks=raw['checks'],
                actual_reuse={k:raw[k] for k in ('reuse_before','reuse_during','reuse_after')},
                qualification_note='whole source manifests verified; tensor comparisons recomputed; source-bound FP32 witnesses reused, not regenerated')
        write_json(out/'summary.json',summary)
    finally:
        seal(out)


if __name__ == '__main__':
    main()
