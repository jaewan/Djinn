"""Actual NNsight 0.7 + native/Accelerate skip composition, NOT NDIF remote.

Use the existing isolated Python 3.13 environment. Record newer Transformers.
No baseline.py, Djinn continuation/ring, or home-built suffix adapter is used.
"""
import argparse
from contextlib import ExitStack
import importlib.metadata
import inspect
import json
from pathlib import Path
import traceback
import torch
import transformers
import nnsight
import accelerate.hooks
from evidence import snapshot, seal, verify, digest, write_json


def layers(model):
    return model.transformer.h if model.config.model_type == 'gpt2' else model.model.decoder.layers


def hidden(output): return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def native(model, ids, cut, donor=None, update=0):
    saved = {}
    def patch(_m, _a, output):
        value = hidden(output); saved['hidden'] = value.detach().cpu().clone()
        saved['tuple_output'] = isinstance(output, tuple)
        if update == 0: return output
        value = value.clone(); width = value.shape[-1] if update == 1 else value.shape[-1] // 2
        value[:, -1:, :width] = donor.to(value.device)[:, :, :width]
        return (value,) + output[1:] if isinstance(output, tuple) else value
    with ExitStack() as stack:
        stack.callback(layers(model)[cut].register_forward_hook(patch).remove)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True).logits.cpu()
    return logits, saved


@torch.no_grad()
def capture(wrapped, blocks, ids, cut):
    with wrapped.trace(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True):
        checkpoint = blocks[cut].output.save()
        logits = wrapped.output.logits.save()
    return logits.cpu(), hidden(checkpoint).detach().cpu().clone()


@torch.no_grad()
def resume(wrapped, blocks, ids, cut, recipient, donor, update, tuple_output):
    value = recipient.to(ids.device, copy=True)
    if update:
        width = value.shape[-1] if update == 1 else value.shape[-1] // 2
        value[:, -1:, :width] = donor.to(value.device)[:, :, :width]
    replacement = (value,) if tuple_output else value
    with wrapped.trace(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True):
        for index in range(cut + 1):
            blocks[index].skip(replacement)
        logits = wrapped.output.logits.save()
    return logits.cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind', choices=['gpt2', 'opt'], required=True)
    ap.add_argument('--scope', type=Path); ap.add_argument('--reference', type=Path)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--case-count', type=int, choices=[1, 16], default=16)
    a = ap.parse_args()
    if a.scope: verify(a.scope)
    if a.reference: verify(a.reference)
    modules = [nnsight.modeling.base, nnsight.intervention.envoy, accelerate.hooks,
               transformers.models.gpt2.modeling_gpt2 if a.kind == 'gpt2' else transformers.models.opt.modeling_opt]
    out = snapshot(a.out, [inspect.getfile(x) for x in modules])
    write_json(out / 'environment.json', {'versions': {x: importlib.metadata.version(x) for x in ('torch', 'transformers', 'nnsight', 'accelerate')},
        'python': __import__('sys').version, 'composition': 'NNsight local + Accelerate auto; not remote NDIF', 'tiny': a.tiny})
    report = {'rows': [], 'completed': False, 'qualified': False, 'performance_claim': False}
    try:
        torch.set_num_threads(1)
        if a.tiny:
            from fixtures import tiny_model
            model = tiny_model(a.kind, 7)
            cuts, cases, device = [0, 1, 2], [{'id': 0, 'clean_ids': [1, 4, 9, 6, 8, 3, 10], 'corrupt_ids': [1, 4, 9, 2, 8, 3, 10]}], torch.device('cpu')
        else:
            p = json.loads((a.scope / 'protocol.json').read_text()); cuts = p['cuts_zero_based']
            cases = json.loads((a.scope / 'cases.json').read_text())[:a.case_count]
            root = json.loads((a.scope / 'environment.json').read_text())['model_snapshot']
            model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
                dtype=torch.float16, attn_implementation='eager', device_map='auto',
                max_memory={0: 37 * 1024**3, 'cpu': 112 * 1024**3}, low_cpu_mem_usage=True).eval()
            device = torch.device('cuda')
            device_map = getattr(model, 'hf_device_map', None)
            write_json(out / 'placement.json', {'device_map': device_map,
                'parameter_devices': sorted({str(p.device) for p in model.parameters()}),
                'gpu_allocated': torch.cuda.memory_allocated(), 'gpu_reserved': torch.cuda.memory_reserved()})
            write_json(out / 'inputs.json', {k: {'path': str(v), 'sha256': digest(v / 'manifest.json')}
                for k, v in [('scope', a.scope), ('reference', a.reference)] if v})
            if a.kind == 'opt' and (device_map is None or not any(str(d) == 'cpu' for d in device_map.values())): raise ValueError('not offloaded')
        actual_blocks = list(layers(model))
        # Q projection/attention-inner entry cannot fire merely because an outer
        # block pre-hook ran before NNsight threw its skip exception.
        inner_visits = []
        for i, block in enumerate(actual_blocks):
            target = block.attn.c_attn if a.kind == 'gpt2' else block.self_attn.q_proj
            target.register_forward_pre_hook(lambda _m, _a, i=i: inner_visits.append(i))
        materializations = []
        module_names = {id(module): name for name, module in model.named_modules()}
        transfer_context, actual_transfers = [], []
        original_to = torch.Tensor.to
        def observed_to(tensor, *args, **kwargs):
            result = original_to(tensor, *args, **kwargs)
            if transfer_context and tensor.device.type == 'cpu' and result.device.type == 'cuda':
                actual_transfers.append({**transfer_context[-1], 'bytes': result.numel() * result.element_size()})
            return result
        torch.Tensor.to = observed_to
        original_set = accelerate.hooks.set_module_tensor_to_device
        def observed_set(module, name, target_device, *args, **kwargs):
            value = kwargs.get('value')
            transfer_context.append({'module': module_names.get(id(module), '<unknown>'), 'name': name})
            try: result = original_set(module, name, target_device, *args, **kwargs)
            finally: transfer_context.pop()
            if torch.is_tensor(value) and value.device.type == 'cpu' and str(target_device) not in ('cpu', 'meta'):
                # Hook-requested host tensor bytes, not a profiler's PCIe counter;
                # tied-map reuse can avoid a copy. Preserve event-level evidence.
                materializations.append({'module': module_names.get(id(module), '<unknown>'), 'name': name, 'bytes': value.numel() * value.element_size()})
            return result
        accelerate.hooks.set_module_tensor_to_device = observed_set
        wrapped = nnsight.NNsight(model)
        blocks = wrapped.transformer.h if a.kind == 'gpt2' else wrapped.model.decoder.layers
        with (out / 'events.jsonl').open('x') as log:
            for cut in cuts:
                for case in cases:
                    clean, ids = [torch.tensor([case[k]], device=device) for k in ('clean_ids', 'corrupt_ids')]
                    # Native control uses no NNsight trace or skip.
                    clean_ref, d = native(model, clean, cut); donor = d['hidden'][:, -1:, :]
                    inner_visits.clear(); actual_transfers.clear()
                    initial_ref, r = native(model, ids, cut)
                    full_observation = {'inner_visits': list(inner_visits), 'weight_h2d_to_calls': list(actual_transfers)}
                    refs = [native(model, ids, cut, donor, u)[0] for u in range(3)]
                    clean_nn, donor_nn = capture(wrapped, blocks, clean, cut)
                    initial_nn, recipient = capture(wrapped, blocks, ids, cut)
                    original = recipient.clone(); outputs, observations = [], []
                    for u in range(3):
                        inner_visits.clear(); materializations.clear(); actual_transfers.clear()
                        outputs.append(resume(wrapped, blocks, ids, cut, recipient, donor_nn[:, -1:, :], u, r['tuple_output']))
                        observations.append({'update': u, 'inner_visits': list(inner_visits),
                                             'weight_h2d_to_calls': list(actual_transfers),
                                             'host_tensor_materialization_requests': list(materializations)})
                    row = {'case_id': case['id'], 'cut': cut, 'observations': observations, 'native_full_observation': full_observation,
                        'initial_exact': torch.equal(initial_nn, initial_ref), 'donor_exact': torch.equal(clean_nn, clean_ref),
                        'resume_exact': [torch.equal(x, y) for x, y in zip(outputs, refs)],
                        'max_abs': [float((x.float() - y.float()).abs().max()) for x, y in zip(outputs, refs)],
                        'immutable': torch.equal(original, recipient), 'file': f'case_{case["id"]:02d}_{cut:02d}.pt'}
                    if a.reference:
                        old = torch.load(a.reference / f'{a.kind}_{case["id"]:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                        row['cross_version_exact'] = [torch.equal(outputs[u], old['reference'][name]) for u, name in enumerate(('identity', 'donor_all_channels', 'donor_first_half_channels'))]
                        row['cross_version_max_abs'] = [float((outputs[u].float() - old['reference'][name].float()).abs().max()) for u, name in enumerate(('identity', 'donor_all_channels', 'donor_first_half_channels'))]
                    row['passed'] = row['initial_exact'] and row['donor_exact'] and all(row['resume_exact']) and row['immutable'] and all(o['inner_visits'] == list(range(cut + 1, len(actual_blocks))) for o in observations)
                    torch.save({'initial': initial_nn, 'donor': clean_nn, 'outputs': outputs, 'references': refs,
                                'recipient': recipient}, out / row['file'])
                    report['rows'].append(row); log.write(json.dumps(row) + '\n'); log.flush()
                    print(json.dumps({k: v for k, v in row.items() if k != 'observations'}), flush=True)
        report['completed'] = True
        report['qualified'] = len(report['rows']) == len(cases) * len(cuts) and all(r['passed'] for r in report['rows'])
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        if torch.cuda.is_initialized(): report['gpu_peak_allocated'] = torch.cuda.max_memory_allocated()
        write_json(out / 'result.json', report); seal(out)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
