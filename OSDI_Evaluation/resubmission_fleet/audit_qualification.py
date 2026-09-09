"""Read-only re-reduction of sealed captures; mutations touch in-memory copies."""
import argparse
import copy
import json
from pathlib import Path

from fleet_common import capture, digest, reduce_qualification, seal, verify, write_json
from incumbent_fleet import reduce_incumbent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    out = capture(args.out)
    import torch
    torch.set_num_threads(1)
    results = []
    incumbent_results = []
    try:
        for context in (512, 8192):
            public = args.root / f'public{context}_v1'
            native = args.root / f'native{context}_v1'
            verify(public)
            verify(native)
            report = json.loads((public / 'client_report.json').read_text())
            ref = json.loads((native / 'reference.json').read_text())
            obs = json.loads((public / 'observations.json').read_text())
            comparisons = []
            for r in report['rows']:
                name = f'{r["id"]}-v{r["visit"]}'
                actual = torch.load(public / (name + '-returned.pt'), weights_only=True, map_location='cpu').float().flatten()
                expected = torch.load(native / (name + '-cached-logits.pt'), weights_only=True, map_location='cpu').float().flatten()
                finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
                comparisons.append({'id': r['id'], 'visit': r['visit'], 'finite': finite,
                    'exact': finite and torch.equal(actual, expected), 'elements': actual.numel()})
            reduced = reduce_qualification(report, ref, obs, comparisons)
            if not reduced['lifecycle_qualified']:
                raise AssertionError(f'positive saved capture failed: {context}')
            mutations = {
                'resumed_output_wrong': lambda r, o, c: r['rows'][2].update(generated_ids=[12345, 12345]),
                'resumed_output_missing': lambda r, o, c: r['rows'][2].update(generated_ids=[]),
                'B_close_error': lambda r, o, c: r['close']['r9r-s001'].update(status='error'),
                'KV_response': lambda r, o, c: r['rows'][0].update(kv_hits=['/past_key_values']),
                'cached_logits_changed': lambda r, o, c: c[0].update(exact=False),
                'no_reclamation': lambda r, o, c: o['r9r-s000:park'].update(cuda_allocated=o['r9r-s000:v0:resident']['cuda_allocated']),
                'no_host_backing': lambda r, o, c: o['r9r-s000:park']['host_mappings'].update({'r9r-s000': 0}),
                'wrong_pending_boundary': lambda r, o, c: r['controls'][0].update(observed_cache_len=r['controls'][0]['correct_cache_len']),
                'missing_execution_observations': lambda r, o, c: [r['controls'][2].pop(k) for k in ('execution_count_before', 'execution_count_after')],
                'execution_after_refusal': lambda r, o, c: r['controls'][2].update(execution_count_after=r['controls'][2]['execution_count_before'] + 1),
            }
            verdicts = {}
            for name, mutate in mutations.items():
                rr, oo, cc = copy.deepcopy((report, obs, comparisons))
                mutate(rr, oo, cc)
                verdicts[name] = not reduce_qualification(rr, ref, oo, cc)['qualified']
            if not all(verdicts.values()):
                raise AssertionError(f'saved-artifact mutation escaped: {verdicts}')
            results.append({'context': context, 'public': str(public), 'native': str(native),
                'public_manifest_sha256': digest(public / 'manifest.json'),
                'native_manifest_sha256': digest(native / 'manifest.json'),
                'reduction': reduced, 'mutations_rejected': verdicts})
            incumbent = args.root / f'incumbent{context}_v1'
            verify(incumbent)
            inc_report = json.loads((incumbent / 'client_report.json').read_text())
            inc_reduction = reduce_incumbent(inc_report, ref)
            if not inc_reduction['qualified']:
                raise AssertionError('saved incumbent failed expanded reducer')
            inc_mutations = {
                'wrong_output': lambda r: r['rows'][0].update(generated_ids=[12345, 12345]),
                'retained_prefix_unobserved': lambda r: r['rows'][2].update(num_cached_tokens=0),
                'external_prefix_unobserved': lambda r: r['rows'][-1].update(num_cached_tokens=0),
                'external_counter_unchanged': lambda r: r.update(external_metrics_after=copy.deepcopy(r['external_metrics_before'])),
                'GPU_reset_failed': lambda r: r['reset_attempts'][-1].update(success=False),
            }
            inc_verdicts = {}
            for name, mutate in inc_mutations.items():
                rr = copy.deepcopy(inc_report)
                mutate(rr)
                inc_verdicts[name] = not reduce_incumbent(rr, ref)['qualified']
            if not all(inc_verdicts.values()):
                raise AssertionError('saved incumbent mutation escaped')
            incumbent_results.append({'context': context, 'capture': str(incumbent),
                'manifest_sha256': digest(incumbent / 'manifest.json'), 'reduction': inc_reduction,
                'mutations_rejected': inc_verdicts})
        write_json(out / 'audit.json', {'schema': 'r9r-saved-capture-audit/2', 'results': results,
            'incumbent_results': incumbent_results,
            'scope': 'selected checks discriminate tested mutations; not proof of completeness'})
        print(json.dumps({'public_captures_passed': len(results), 'incumbent_captures_passed': len(incumbent_results),
                          'saved_artifact_mutations_rejected': 30}))
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'completed_public': len(results),
                                         'completed_incumbent': len(incumbent_results)})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    main()
