"""R9-D batch bring-up; exact initial gate, no comparative latency claim."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import traceback
import torch
from evidence import REPO, snapshot, seal, verify, digest, write_json
sys.path.insert(0, str(REPO))
from comparison_backend import build, UPDATES
from comparison_batch import resume_batch, full_batch_reference
from baseline import tensors
from reference import full_reference
from comparison_run import process_resources


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return {'exact': False, 'shape_dtype_match': False}
    delta = a.float() - b.float()
    return {'exact': torch.equal(a, b), 'shape_dtype_match': True,
        'finite': bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        'max_abs': float(delta.abs().max()), 'rms': float(delta.square().mean().sqrt()),
        'argmax_positions_equal': int((a.argmax(-1) == b.argmax(-1)).sum()),
        'positions': a.shape[0] * a.shape[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', type=Path, required=True); ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--case-count', type=int, choices=[1, 16], default=16)
    a = ap.parse_args(); verify(a.scope); verify(a.reference)
    out = snapshot(a.out)
    protocol = json.loads((a.scope / 'protocol.json').read_text())
    cases = json.loads((a.scope / 'cases.json').read_text())[:a.case_count]
    kind = protocol['model'].get('architecture', 'gpt2')
    write_json(out / 'inputs.json', {k: {'path': str(v), 'sha256': digest(v / 'manifest.json')}
        for k, v in [('scope', a.scope), ('reference', a.reference)]})
    write_json(out / 'protocol.json', {'schema': 'r9d-batch-qualification/2', 'case_count': a.case_count,
        'cuts': protocol['cuts_zero_based'], 'updates': UPDATES, 'tolerance': {'atol': 0, 'rtol': 0},
        'performance_claim': False, 'gpu_ceiling_gib': 40, 'host_ceiling_gib': 112,
        'note': 'Cold batch-three prefix is diagnostic. Exact replay uses an independently recaptured batch-one checkpoint; original cross-batch exactness stays a separate gate. No threshold fitting.'})
    report = {'rows': [], 'completed': False, 'qualified': False}
    try:
        torch.set_num_threads(1); service = build(a.scope, a.reference, 37)
        worker = service.worker
        if service.hooks:
            reg = service.hooks.ring_buffer.registrations['baseline']
            write_json(out / 'placement.json', {'ring_bytes': service.hooks.ring_buffer.capacity_bytes,
                'blocks': [{'index': b.block_idx, 'name': b.block_name, 'bytes': b.total_bytes,
                            'resident': b.is_resident} for b in reg.blocks]})
        with (out / 'events.jsonl').open('x') as log:
            for cut in protocol['cuts_zero_based']:
                for case in cases:
                    reference = torch.load(a.reference / f'{kind}_{case["id"]:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                    clean = torch.tensor([case['clean_ids']], device=worker.device)
                    recipient = torch.tensor([case['corrupt_ids']], device=worker.device)
                    extra = {'attention_mask': torch.ones_like(recipient)}
                    if kind == 'gpt2': extra['position_ids'] = torch.arange(recipient.shape[1], device=recipient.device).unsqueeze(0)
                    service.execute(dict(kind='donor', owner='A', cut=cut, ids=case['clean_ids']))
                    captured = service.execute(dict(kind='capture', owner='A', cut=cut, ids=case['corrupt_ids']))
                    handle = captured['handle']; worker.park('A', handle)
                    service.execute(dict(kind='forward', owner='B', ids=case['clean_ids']))
                    original = [t.cpu().clone() for t in tensors(worker._get('A', handle).state)]
                    donor = service.donors[('A', cut)]
                    with service.region():
                        _, reference_hidden = full_reference(service.model, recipient, cut, inputs=extra)
                    capture_exact = torch.equal(reference_hidden.cpu(), worker._get('A', handle).state['hidden'].cpu())
                    visits = []; count = service.hooks.streamer.stats['total_bytes_prefetched'] if service.hooks else 0
                    with ExitStack() as stack:
                        for index, block in enumerate(worker.blocks):
                            stack.callback(block.register_forward_pre_hook(lambda _m, args, i=index: visits.append([i, args[0].shape[0]])).remove)
                        batch = resume_batch(service, 'A', handle, donor).cpu()
                    copied = service.hooks.streamer.stats['total_bytes_prefetched'] - count if service.hooks else 0
                    immutable = all(torch.equal(x, y.cpu()) for x, y in zip(original, tensors(worker._get('A', handle).state)))
                    with service.region(): full = full_batch_reference(service.model, recipient, cut, donor, extra).cpu()
                    with service.region(): replay = full_batch_reference(service.model, recipient, cut, donor, extra, replay_hidden=reference_hidden).cpu()
                    single = torch.cat([reference['reference'][u] for u in UPDATES])
                    closed = service.execute(dict(kind='close', owner='A'))
                    service.execute(dict(kind='close', owner='B'))
                    row = {'case_id': case['id'], 'cut': cut, 'visits': visits, 'weight_bytes': copied,
                        'batch_vs_full_batch': compare(batch, full), 'batch_vs_full_replay': compare(batch, replay),
                        'capture_exact': capture_exact, 'batch_vs_original_single': compare(batch, single),
                        'full_batch_vs_original_single': compare(full, single), 'immutable': immutable,
                        'closed': not any(closed.values()), 'resources': process_resources(),
                        'file': f'case_{case["id"]:02d}_{cut:02d}.pt'}
                    row['passed_mechanism_gate'] = (row['batch_vs_full_replay']['exact'] and capture_exact
                        and immutable and row['closed'] and visits == [[i, 3] for i in range(cut + 1, len(worker.blocks))]
                        and row['resources']['cuda_peak_allocated'] <= 40 * 1024**3
                        and row['resources']['VmHWM'] <= 112 * 1024**3)
                    row['passed_exact_gate'] = row['passed_mechanism_gate'] and row['batch_vs_original_single']['exact']
                    row['task_deltas'] = {name: [float(x[i, -1, case['a_id']].float() - x[i, -1, case['b_id']].float()) for i in range(3)]
                        for name, x in [('batch', batch), ('full_batch', full), ('single', single)]}
                    torch.save({'batch': batch, 'full_batch': full, 'replay': replay, 'single': single,
                                'checkpoint': reference_hidden.cpu()}, out / row['file'])
                    report['rows'].append(row); log.write(json.dumps(row) + '\n'); log.flush()
                    print(json.dumps({k: v for k, v in row.items() if k not in ('resources', 'visits')}), flush=True)
        report['completed'] = True
        report['mechanism_qualified'] = all(r['passed_mechanism_gate'] for r in report['rows']) and len(report['rows']) == len(cases) * len(protocol['cuts_zero_based'])
        report['qualified'] = all(r['passed_exact_gate'] for r in report['rows']) and len(report['rows']) == len(cases) * len(protocol['cuts_zero_based'])
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally: write_json(out / 'result.json', report); seal(out)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
