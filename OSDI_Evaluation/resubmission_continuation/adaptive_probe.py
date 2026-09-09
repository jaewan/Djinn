"""Native-only adaptive workload screen. No Djinn execution/runtime imports."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch

from evidence import REPO, digest, snapshot, seal, verify, write_json
from head_patching_reference import capture, full_replay
from head_patching_screen import native_patch


def candidates(layers, heads, selected):
    previous = [tuple(s) for s in selected]
    if len(set(previous)) != len(previous) or any(
            not (0 <= l < layers and 0 <= h < heads) for l, h in previous):
        raise ValueError('invalid selected set')
    return [[l, h] for l in range(layers) for h in range(heads) if (l, h) not in previous]


def decide(protocol, sites, score_pairs, clean_pairs, corrupt_pairs, prior_margin):
    values = torch.as_tensor(score_pairs).double()
    clean = torch.as_tensor(clean_pairs).double()
    corrupt = torch.as_tensor(corrupt_pairs).double()
    if (values.ndim != 3 or tuple(values.shape) != (clean.shape[0], len(sites), 2)
            or clean.shape != corrupt.shape or clean.ndim != 2 or clean.shape[1] != 2
            or not sites or len({tuple(s) for s in sites}) != len(sites)
            or any(not torch.isfinite(t).all() for t in (values, clean, corrupt))):
        raise ValueError('incomplete/nonfinite candidate scores')
    margins = values[..., 0] - values[..., 1]
    means = margins.mean(0).tolist()
    order = sorted(range(len(sites)), key=lambda i: (-means[i], sites[i]))
    best, runner = order[:2]
    base = corrupt[:, 0] - corrupt[:, 1]
    clean_margin = clean[:, 0] - clean[:, 1]
    gap = float((clean_margin - base).mean())
    if gap <= 0 or not math.isfinite(prior_margin):
        raise ValueError('invalid positive-gap/prior-margin premise')
    effects = margins[:, best] - base
    recovery = float(effects.mean()) / gap
    fraction = float((effects >= protocol['minimum_case_effect_nat']).double().mean())
    increment = means[best] - prior_margin
    reason = ('target' if recovery >= protocol['target_mean_gap_recovery'] and
              fraction >= protocol['minimum_case_fraction'] else
              'insufficient_increment' if increment <= protocol['minimum_mean_increment_nat'] else None)
    return {'selected': sites[best], 'runner_up': sites[runner], 'selected_index': best,
        'runner_up_index': runner, 'mean_margin': means[best], 'mean_increment': increment,
        'mean_effect': float(effects.mean()), 'recovery': recovery, 'case_fraction': fraction,
        'top_two_gap': means[best]-means[runner],
        'selection_resolved': means[best]-means[runner] > 2*protocol['effect_resolution_nat'],
        'stop_reason': reason}


def schedules(selected, sites, layers):
    """Structural suffix opportunities only, not measured execution or speed."""
    starts = [min(l for l, _ in selected+[site]) for site in sites]
    grouped = {str(l): starts.count(l) for l in sorted(set(starts))}
    return {'shared_batch_start': min(starts), 'shared_batch_size': len(sites),
        'grouped_starts': grouped,
        'full_candidate_block_rows': len(sites)*layers,
        'shared_batch_suffix_block_rows': len(sites)*(layers-min(starts)),
        'grouped_suffix_block_rows': sum(layers-s for s in starts),
        'grouped_launch_waves': len(grouped), 'measured_latency': False}


def prepare(a):
    p = json.loads(a.protocol.read_text()); scope = REPO/p['scope']; verify(scope)
    out = snapshot(a.out, [a.protocol])
    write_json(out/'protocol.json', p)
    write_json(out/'scope_identity.json', {'path': str(scope), 'manifest_sha256': digest(scope/'manifest.json')})
    seal(out)
    print(json.dumps({'frozen_scope': str(out), 'gpu_execution': False}))


def run(a):
    import transformers
    import resource
    verify(a.scope)
    p = json.loads((a.scope/'protocol.json').read_text())
    identity = json.loads((a.scope/'scope_identity.json').read_text())
    source = Path(identity['path']); verify(source)
    if digest(source/'manifest.json') != identity['manifest_sha256']: raise ValueError('scope drift')
    original = json.loads((source/'protocol.json').read_text())
    checkpoint = json.loads((source/'identity.json').read_text())
    for entry in checkpoint['files'].values():
        if digest(entry['path']) != entry['sha256']: raise ValueError('checkpoint drift')
    cohort = [c for c in json.loads((source/'cases.json').read_text()) if c['split'] == 'development']
    out = snapshot(a.out)
    write_json(out/'inputs.json', {'scope': str(a.scope.resolve()), 'manifest_sha256': digest(a.scope/'manifest.json')})
    report = {'completed': False, 'rounds': [], 'performance_claim': False, 'cohort_ids': [c['id'] for c in cohort]}
    started = time.monotonic()
    try:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = transformers.AutoModelForCausalLM.from_pretrained(original['snapshot'],
            local_files_only=True, torch_dtype=torch.float32, attn_implementation='eager').eval().cuda()
        write_json(out/'environment.json', {'python': sys.version, 'torch': torch.__version__,
            'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0),
            'dtype': str(next(model.parameters()).dtype), 'tf32': False,
            'timing_is_reference_execution_not_service_benchmark': True})
        states, clean_rows, base_rows = [], [], []
        for case in cohort:
            clean_ids, ids = [torch.tensor([case[k]], device='cuda') for k in ('clean_ids','corrupt_ids')]
            clean, _, donors = capture(model, clean_ids, score_ids=case['answer_ids'])
            base, prefixes, _ = capture(model, ids, score_ids=case['answer_ids'])
            data = {'prefixes': prefixes, 'donors': donors, 'clean': clean, 'corrupt': base}
            torch.save(data, out/f'case_{case["id"]:03d}.pt')
            states.append(data); clean_rows.append(clean[0]); base_rows.append(base[0])
        clean, base = torch.stack(clean_rows), torch.stack(base_rows)
        selected = []; prior = float((base[:, 0].double()-base[:, 1].double()).mean())
        with (out/'events.jsonl').open('x') as events:
            for step in range(p['maximum_heads']):
                sites = candidates(original['layers'], original['heads'], selected)
                patches = [selected+[site] for site in sites]
                values = []
                for case, state in zip(cohort, states):
                    ids = torch.tensor([case['corrupt_ids']], device='cuda')
                    values.append(full_replay(model, ids, state['prefixes'], state['donors'],
                                              patches, score_ids=case['answer_ids']))
                scores = torch.stack(values)
                row = decide(p, sites, scores, clean, base, prior)
                controls = []
                for case, state in zip(cohort, states):
                    ids = torch.tensor([case['corrupt_ids']], device='cuda')
                    pair = []
                    for site in (row['selected'], row['runner_up']):
                        output = native_patch(model, ids, state['donors'], selected+[site])
                        pair.append(output[0,-1,case['answer_ids']])
                    controls.append(torch.stack(pair))
                serial = torch.stack(controls)
                picked = scores[:, [row['selected_index'], row['runner_up_index']], :]
                # Compare effects in promoted precision, not fp32 subtract/round.
                delta = ((picked[...,0].double()-picked[...,1].double())-
                         (serial[...,0].double()-serial[...,1].double())).abs()
                row.update(step=step, prior_selected=list(selected), candidates=sites,
                    schedule=schedules(selected, sites, original['layers']),
                    serial_effect_max_error=float(delta.max()),
                    serial_controls_resolved=bool(delta.max() <= p['effect_resolution_nat']),
                    file=f'round_{step}.pt')
                torch.save({'scores': scores, 'serial_controls': serial}, out/row['file'])
                selected.append(row['selected']); prior=row['mean_margin']
                if not row['serial_controls_resolved']: row['stop_reason']='precision_unresolved'
                if row['stop_reason'] is None and step+1 == p['maximum_heads']: row['stop_reason']='head_cap'
                report['rounds'].append(row)
                events.write(json.dumps(row, allow_nan=False)+'\n'); events.flush()
                print(json.dumps({k: row[k] for k in ('step','selected','recovery','case_fraction','stop_reason','top_two_gap','serial_effect_max_error')}), flush=True)
                if row['stop_reason'] is not None: break
        report.update(completed=True, selected=selected, elapsed_s=time.monotonic()-started,
            resources={'cuda_peak_allocated': torch.cuda.max_memory_allocated(),
                       'host_hwm_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        write_json(out/'result.json', report); seal(out)
    return 0 if report['completed'] else 2


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['prepare','run']); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--scope',type=Path)
    ap.add_argument('--protocol',type=Path,default=Path(__file__).with_name('adaptive_protocol.json'))
    args=ap.parse_args()
    if args.action=='prepare': prepare(args)
    else: raise SystemExit(run(args))
