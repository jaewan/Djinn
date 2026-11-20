"""Recompute the fixed two-run framework application gates from raw records."""
import json
from pathlib import Path
import statistics


def main():
    root=Path('artifacts/framework_application_20260921')
    rows=[]
    for number in (1,2):
        native=json.loads((root/f'native_v{number}/result.json').read_text())
        assert native['equivalence']['passed'] and native['equivalence']['every_return_checked']
        for arm in ('central','local_native'):
            samples=[v for c in native[arm]['clients'] for v in c['timing']['samples_ms']]
            assert len(samples)==24
            rows.append(dict(run=number,arm=arm,measured_episodes=len(samples),median_ms=statistics.median(samples),max_ms=max(samples)))
        remote=json.loads((root/f'djinn_v{number}/report.json').read_text())
        assert remote['passed'] and remote['shared_storage_ids_match'] and remote['cleanup_clear']
        assert len({c['pid'] for c in remote['clients']})==2
        for c in remote['clients']:
            assert not c['cuda_initialized'] and c['alias_survived_base_release']
            assert set(c['retained_inputs_unchanged'])=={'donor','recipient'}
            assert all(c['retained_inputs_unchanged'].values())
            if c['client']==1:
                assert all(c['shared_survival_after_publisher_close'].values())
            assert len(c['episodes'])==12 and all(h==8 for h in c['handle_samples'])
        episodes=[r for c in remote['clients'] for r in c['episodes']]
        assert all(r['score_equal'] and r['output_equal'] for r in episodes)
        cleanup=remote['cleanup_stats']
        assert all(cleanup[k]==0 for k in ['handles','unique_tensor_bytes','resident_tensor_bytes','parked_tensor_bytes','host_reserved_bytes','shared_storages'])
        response_samples=[r['complete_episode_ms'] for r in episodes]
        samples=[r['complete_episode_ms']+r['release_cleanup_ms'] for r in episodes]
        median=statistics.median(samples)
        central=next(r['median_ms'] for r in rows if r['run']==number and r['arm']=='central')
        rows.append(dict(run=number,arm='djinn',measured_episodes=len(samples),median_ms=median,max_ms=max(samples),response_median_ms=statistics.median(response_samples),latency_endpoint='response plus explicit final cleanup',
                         provisional_100ms_gate=median<=100,added_vs_central_ms=median-central,
                         provisional_added_20ms_gate=median-central<=20,
                         mean_application_framed_bytes=statistics.mean(sum(r['application_traffic'].values()) for r in episodes)))
    summary=dict(rows=rows,measured_episodes=sum(r['measured_episodes'] for r in rows),
                 measured_semantic_assertions_passed=True,
                 full_semantic_gate='incomplete: per-episode physical backing bounds not recorded',
                 performance_gate=all(r.get('provisional_added_20ms_gate',True) and r.get('provisional_100ms_gate',True) for r in rows),
                 whole_transformer_generic_route=False,
                 decision='bounded explicit ownership passed; comparable fine-grained efficiency failed; do not expand coverage/capacity from this slice')
    (root/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
