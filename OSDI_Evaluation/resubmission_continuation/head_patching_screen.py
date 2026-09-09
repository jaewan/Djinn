"""Independent full-forward application screen; imports no Djinn runtime.

Development chooses heads; the prospectively frozen confirmation cohort evaluates
that selection. This is task-quality evidence, never a service-performance arm.
"""
import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import traceback

import torch

from evidence import digest, seal, snapshot, verify, write_json


def candidate_heads(protocol):
    return [(layer, head) for layer in range(protocol['layers'])
            for head in range(protocol['heads'])]


def cases(protocol, tokenizer):
    result = []
    seen_names = set()
    for split in ('development', 'confirmation'):
        spec = protocol[split]
        names = {name for pair in spec['names'] for name in pair}
        if names & seen_names:
            raise ValueError('development/confirmation names overlap')
        seen_names |= names
        for pair_index, pair in enumerate(spec['names']):
            for order in (0, 1):
                a, b = pair if order == 0 else pair[::-1]
                answer_ids = [tokenizer.encode(' ' + n, add_special_tokens=False) for n in (a, b)]
                if any(len(ids) != 1 for ids in answer_ids):
                    raise ValueError('single-token answer geometry required: ' + repr((a, b)))
                for template_index, template in enumerate(spec['templates']):
                    clean = template.format(a=a, b=b, subject=b)
                    corrupt = template.format(a=a, b=b, subject=a)
                    clean_ids = tokenizer.encode(clean, add_special_tokens=False)
                    corrupt_ids = tokenizer.encode(corrupt, add_special_tokens=False)
                    if len(clean_ids) != len(corrupt_ids) or not 1 < len(clean_ids) <= protocol['limits']['context_tokens']:
                        raise ValueError('unsupported paired token geometry')
                    result.append({'id': len(result), 'split': split, 'pair': pair_index,
                        'order': order, 'template': template_index, 'a': a, 'b': b,
                        'clean': clean, 'corrupt': corrupt, 'clean_ids': clean_ids,
                        'corrupt_ids': corrupt_ids, 'answer_ids': [x[0] for x in answer_ids]})
    if set(protocol['development']['templates']) & set(protocol['confirmation']['templates']):
        raise ValueError('development/confirmation templates overlap')
    return result


def choose_heads(protocol, effects):
    """Only a complete finite development matrix may determine the selection."""
    candidates = candidate_heads(protocol)
    scores = torch.as_tensor(effects, dtype=torch.float64)
    expected = len(protocol['development']['names']) * 2 * len(protocol['development']['templates'])
    if tuple(scores.shape) != (expected, len(candidates)) or not torch.isfinite(scores).all():
        raise ValueError('incomplete/nonfinite development map')
    means = scores.mean(0).tolist()
    ordered = sorted(range(len(candidates)), key=lambda i: (-means[i], candidates[i]))
    count = protocol['selected_head_count']
    deepest = [i for i in ordered if candidates[i][0] == protocol['layers'] - 1]
    return {'selected': [list(candidates[i]) for i in ordered[:count]],
        'deepest': [list(candidates[i]) for i in deepest[:count]],
        'random': [list(x) for x in sorted(random.Random(protocol['random_seed']).sample(candidates, count))],
        'development_means': [{'layer': layer, 'head': head, 'effect': value}
                              for (layer, head), value in zip(candidates, means)]}


def screen_verdict(protocol, rows):
    expected = len(protocol['confirmation']['names']) * 2 * len(protocol['confirmation']['templates'])
    start = len(protocol['development']['names']) * 2 * len(protocol['development']['templates'])
    if len(rows) != expected or [r['case_id'] for r in rows] != list(range(start, start + expected)):
        raise ValueError('incomplete/duplicate confirmation rows')
    values = {key: [float(r['effects'][key]) for r in rows]
              for key in ('selected', 'deepest', 'random')}
    if not all(math.isfinite(x) for xs in values.values() for x in xs):
        raise ValueError('nonfinite confirmation effects')
    gate = protocol['scientific_screen']
    fraction = sum(x >= gate['minimum_case_effect'] for x in values['selected']) / expected
    advantage = {key: statistics.mean(a-b for a, b in zip(values['selected'], values[key]))
                 for key in ('deepest', 'random')}
    checks = {'resolved_case_fraction': fraction >= gate['minimum_confirmation_fraction'],
              **{'beats_' + key: value >= gate['minimum_mean_advantage_over_each_control']
                 for key, value in advantage.items()},
              'same_input_repeat': rows[0].get('repeat_exact') is True and
                  all(r.get('repeat_exact') is None for r in rows[1:])}
    return {'passed': all(checks.values()), 'checks': checks,
        'fraction_at_least_minimum_effect': fraction,
        'mean_effects': {k: statistics.mean(v) for k, v in values.items()},
        'mean_advantage': advantage,
        'claim': 'bounded component-intervention screen only; no complete circuit, service advantage or statistical population claim'}


def projection_modules(model):
    if model.config.model_type != 'gpt2' or model.config._attn_implementation != 'eager':
        raise ValueError('only named eager GPT-2 is qualified by this screen')
    return [block.attn.c_proj for block in model.transformer.h]


@torch.no_grad()
def native_capture(model, ids):
    donors = {}
    with ExitStack() as hooks:
        for layer, module in enumerate(projection_modules(model)):
            def capture(_module, args, layer=layer):
                if layer in donors:
                    raise ValueError('repeated projection invocation')
                donors[layer] = args[0][:, -1, :].detach().to('cpu', copy=True)
            hooks.callback(module.register_forward_pre_hook(capture).remove)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       return_dict=True).logits.detach().cpu()
    if len(donors) != len(projection_modules(model)):
        raise ValueError('incomplete donor capture')
    return output, donors


@torch.no_grad()
def native_patch(model, ids, donors, heads):
    """Cold full-forward oracle: no retained suffix and no shared Djinn helper."""
    sites = [tuple(site) for site in heads]
    modules = projection_modules(model)
    count = model.config.n_head
    width = model.config.n_embd // count
    if len(set(sites)) != len(sites) or any(
            len(site) != 2 or any(type(x) is not int for x in site)
            or not 0 <= site[0] < len(modules) or not 0 <= site[1] < count for site in sites):
        raise ValueError('invalid/duplicate head')
    by_layer = {}
    for layer, head in sites:
        by_layer.setdefault(layer, []).append(head)
    with ExitStack() as hooks:
        for layer, selected in by_layer.items():
            donor = donors[layer].to(ids.device)
            if tuple(donor.shape) != (1, model.config.n_embd):
                raise ValueError('invalid donor geometry')
            def patch(_module, args, donor=donor, selected=selected):
                value = args[0].clone()
                if value.shape[0] != 1 or donor.dtype != value.dtype:
                    raise ValueError('single-sequence matching-precision donor required')
                for head in selected:
                    lo = head * width
                    value[:, -1, lo:lo+width] = donor[:, lo:lo+width]
                return (value,) + args[1:]
            hooks.callback(modules[layer].register_forward_pre_hook(patch).remove)
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                     return_dict=True).logits.detach().cpu()


def margin(output, answer_ids):
    if output.ndim != 3 or output.shape[0] != 1 or not torch.isfinite(output).all():
        raise ValueError('invalid full output')
    # Promote actual returned values before subtraction; no fp64-model claim.
    values = output[0, -1, answer_ids].double()
    return float(values[0] - values[1])


def prepare(a):
    import transformers
    protocol = json.loads(a.protocol.read_text())
    root = Path(protocol['snapshot'])
    if root.name != protocol['revision']:
        raise ValueError('snapshot/revision mismatch')
    tokenizer = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True)
    cohort = cases(protocol, tokenizer)
    out = snapshot(a.out, [a.protocol])
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'cases.json', cohort)
    write_json(out / 'identity.json', {'files': {p.name: {'path': str(p), 'sha256': digest(p),
        'bytes': p.stat().st_size} for p in sorted(root.iterdir()) if p.is_file()},
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers')},
        'cases_sha256': digest(out / 'cases.json'), 'model_execution': False})
    seal(out)
    print(json.dumps({'scope': str(out), 'cases': len(cohort), 'model_execution': False}))


def run(a):
    import transformers
    verify(a.scope)
    protocol = json.loads((a.scope / 'protocol.json').read_text())
    cohort = json.loads((a.scope / 'cases.json').read_text())
    identities = json.loads((a.scope / 'identity.json').read_text())
    for entry in identities['files'].values():
        if digest(entry['path']) != entry['sha256']:
            raise ValueError('checkpoint source drift')
    out = snapshot(a.out)
    write_json(out / 'inputs.json', {'scope': str(a.scope.resolve()),
        'manifest_sha256': digest(a.scope / 'manifest.json')})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {'completed': False, 'performance_claim': False, 'development': [], 'confirmation': []}
    started = time.monotonic()
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(protocol['snapshot'],
            local_files_only=True, torch_dtype=torch.float32, attn_implementation='eager').eval().cuda()
        if (len(model.transformer.h), model.config.n_head) != (protocol['layers'], protocol['heads']):
            raise ValueError('model/head geometry mismatch')
        write_json(out / 'environment.json', {'python': sys.version,
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'gpu': torch.cuda.get_device_name(0), 'dtype': str(next(model.parameters()).dtype),
            'attention': model.config._attn_implementation, 'tf32': False,
            'cuda_peak_was_reset': False})
        candidates = candidate_heads(protocol)
        with (out / 'events.jsonl').open('x') as events:
            for case in [c for c in cohort if c['split'] == 'development']:
                clean_ids, ids = [torch.tensor([case[k]], device='cuda') for k in ('clean_ids', 'corrupt_ids')]
                clean, donors = native_capture(model, clean_ids)
                original, _ = native_capture(model, ids)
                base = margin(original, case['answer_ids'])
                effects = []
                paired_scores = []
                for site in candidates:
                    value = native_patch(model, ids, donors, [site])
                    effects.append(margin(value, case['answer_ids']) - base)
                    paired_scores.append(value[0, -1, case['answer_ids']].clone())
                repeat = native_patch(model, ids, donors, []) if case['id'] == 0 else None
                row = {'case_id': case['id'], 'effects': effects,
                    'clean_margin': margin(clean, case['answer_ids']), 'corrupt_margin': base,
                    'clean_top1': int(clean[0, -1].argmax()), 'corrupt_top1': int(original[0, -1].argmax()),
                    'repeat_exact': torch.equal(original, repeat) if repeat is not None else None,
                    'file': f'case_{case["id"]:03d}.pt'}
                if row['repeat_exact'] is False:
                    raise ValueError('same-input reference repeat failed')
                torch.save({'clean': clean, 'corrupt': original, 'donors': donors, 'repeat': repeat,
                            'head_answer_logits': torch.stack(paired_scores)}, out / row['file'])
                report['development'].append(row)
                events.write(json.dumps(row, allow_nan=False) + '\n'); events.flush()
                print(json.dumps({'development_case': case['id'], 'max_effect': max(effects)}), flush=True)
            selection = choose_heads(protocol, [r['effects'] for r in report['development']])
            write_json(out / 'selection.json', selection)
            report['selection_sha256'] = digest(out / 'selection.json')
            print(json.dumps({'selection': {k: selection[k] for k in ('selected', 'deepest', 'random')}}), flush=True)
            for index, case in enumerate(c for c in cohort if c['split'] == 'confirmation'):
                clean_ids, ids = [torch.tensor([case[k]], device='cuda') for k in ('clean_ids', 'corrupt_ids')]
                clean, donors = native_capture(model, clean_ids)
                original, corrupt_donors = native_capture(model, ids)
                outputs = {key: native_patch(model, ids, donors, selection[key])
                           for key in ('selected', 'deepest', 'random')}
                reverse = native_patch(model, clean_ids, corrupt_donors, selection['selected'])
                base = margin(original, case['answer_ids'])
                repeat = native_patch(model, ids, donors, selection['selected']) if index == 0 else None
                row = {'case_id': case['id'],
                    'effects': {key: margin(value, case['answer_ids']) - base for key, value in outputs.items()},
                    'reverse_effect': margin(reverse, case['answer_ids']) - margin(clean, case['answer_ids']),
                    'repeat_exact': torch.equal(outputs['selected'], repeat) if repeat is not None else None,
                    'clean_margin': margin(clean, case['answer_ids']), 'corrupt_margin': base,
                    'clean_top1': int(clean[0, -1].argmax()), 'corrupt_top1': int(original[0, -1].argmax()),
                    'file': f'case_{case["id"]:03d}.pt'}
                torch.save({'clean': clean, 'corrupt': original, 'outputs': outputs, 'repeat': repeat,
                            'reverse': reverse, 'donors': donors}, out / row['file'])
                report['confirmation'].append(row)
                events.write(json.dumps(row, allow_nan=False) + '\n'); events.flush()
                print(json.dumps({'confirmation_case': case['id'], 'effects': row['effects']}), flush=True)
            report['verdict'] = screen_verdict(protocol, report['confirmation'])
            report['resources'] = {'cuda_peak_allocated': torch.cuda.max_memory_allocated(),
                'cuda_peak_reserved': torch.cuda.max_memory_reserved(),
                'host_hwm_bytes': next(int(line.split()[1])*1024 for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))}
            report['resource_pass'] = (report['resources']['cuda_peak_allocated'] <= protocol['limits']['gpu_live_gib']*1024**3
                and report['resources']['host_hwm_bytes'] <= protocol['limits']['host_hwm_gib']*1024**3)
            report['completed'] = report['resource_pass']
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report['elapsed_s'] = time.monotonic() - started
        write_json(out / 'result.json', report)
        seal(out)
    print(json.dumps({k: report[k] for k in ('completed', 'verdict', 'error') if k in report}), flush=True)
    # A scientifically negative complete screen is successful execution.
    return 0 if report['completed'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['prepare', 'run'])
    ap.add_argument('--protocol', type=Path, default=Path(__file__).with_name('head_patching_protocol.json'))
    ap.add_argument('--scope', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.mode == 'prepare':
        prepare(a)
        return 0
    if a.scope is None:
        ap.error('--scope is required for run')
    return run(a)


if __name__ == '__main__':
    raise SystemExit(main())
