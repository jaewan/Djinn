"""Offline Stage C analysis. No runtime or torch imports, no missing-cell success."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics


def paired_screen(ratios):
    if len(ratios)!=5 or any(not math.isfinite(x) or x<=0 for x in ratios):
        raise ValueError('exactly five finite paired ratios required')
    rng=random.Random(20260929)
    draws=sorted(math.exp(sum(math.log(rng.choice(ratios)) for _ in ratios)/5) for _ in range(10000))
    low,high=draws[249],draws[9749]
    label=('actor_better' if high<.90 else 'practical_parity' if low>=.90 and high<=1.10
           else 'actor_no_worse' if high<=1.10 else 'actor_worse' if low>1.10 else 'unresolved')
    return dict(ratios=ratios,geometric_mean=math.exp(statistics.mean(map(math.log,ratios))),
                descriptive_bootstrap_interval=[low,high],screen=label,no_worse=high<=1.10)


def reduce(root,protocol):
    campaign=json.loads((root/'CAMPAIGN.json').read_text())
    if campaign['status']!='acquired' or not campaign['source_unchanged']:
        return dict(decision='INCONCLUSIVE_PHYSICAL_GATE',reason=campaign.get('failure','incomplete acquisition'))
    cells=[]
    for size in protocol['state_bytes']:
        for clients in protocol['clients']:
            ratios=[]
            rows=[]
            for rep in range(5):
                pair={arm:json.loads((root/f'timing_{size}_{clients}_{rep}_{arm}'/'RESULTS.json').read_text()) for arm in ('actor','djinn')}
                for arm,row in pair.items():
                    if row['status']!='passed' or row['completed']!=20*clients or not row['source_unchanged'] or row['source']!=campaign['source']:
                        raise ValueError('invalid/incomplete paired cell')
                    if any(c['cuda_initialized'] or c['cuda_visible']!='' for c in row['client_results']):
                        raise ValueError('client GPU qualification failed')
                ratios.append(pair['actor']['ns_per_offered']/pair['djinn']['ns_per_offered'])
                rows.append({arm:{k:row[k] for k in ('ns_per_offered','median_episode_ms','max_episode_ms','startup_ns')} for arm,row in pair.items()})
            diagnostics={arm:json.loads((root/f'diagnostic_{size}_{clients}_{arm}'/'RESULTS.json').read_text()) for arm in ('actor','djinn')}
            cells.append(dict(bytes=size,clients=clients,timing=paired_screen(ratios),pairs=rows,
                              physical={arm:row['gpu_diagnostic'] for arm,row in diagnostics.items()}))
    return dict(decision='ENDPOINT_SCREEN_REPORTED_TOTAL_COST_UNRESOLVED',cells=cells,
                reason='Explicit ATen copy volumes and allocator peaks are observed; hidden transfer/layout copies, whole-process unique host backing and a whole-job amortization horizon are not established. Do not infer full-cost substitution.',
                timing_scope='full successful H1 endpoint lifecycle, native unequal transports; no attribution solely to ownership mechanism')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    args=parser.parse_args()
    result=reduce(args.root,json.loads(args.protocol.read_text()))
    (args.root/'REDUCTION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['decision'])

if __name__=='__main__':
    main()
