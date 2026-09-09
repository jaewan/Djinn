"""R9-1 acquisition: tiny CPU controls or pinned GPT-2 GPU qualification.

No performance comparison. Full native oracle and retained suffix baseline are
separate implementations. Each fresh output directory keeps all cases/failures.
"""
import argparse
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import torch
import transformers

from baseline import RetainedWorker, tree_copy
from evidence import REPO, digest, seal, snapshot, verify, write_json
from fixtures import tiny_model
from reference import full_reference
from reduce import reduce_capture, UPDATES


def observed_call(worker, fn):
    visits = []
    with ExitStack() as stack:
        for index, block in enumerate(worker.blocks):
            hook = block.register_forward_pre_hook(lambda _m, _a, index=index: visits.append(index))
            stack.callback(hook.remove)
        result = fn()
    return result, visits


def error_type(fn):
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__
    return None


@torch.no_grad()
def acquire_case(model, worker, *, architecture, case_id, cut, recipient, donor_ids, extra):
    row = {'architecture': architecture, 'case_id': case_id, 'cut': cut, 'visits': {}}
    payload = {}
    _, donor_hidden = full_reference(model, donor_ids, cut, inputs=extra)
    donor = donor_hidden[:, -1:, :].detach().to('cpu', copy=True)
    payload['donor'] = donor
    row['donor_host_bytes'] = donor.numel() * donor.element_size()
    del donor_hidden
    native, native_hidden = full_reference(model, recipient, cut, inputs=extra)
    payload['native_initial'], payload['native_hidden'] = native.cpu(), native_hidden.cpu()
    payload['native_repeat'] = full_reference(model, recipient, cut, inputs=extra)[0].cpu()
    payload['reference'] = {update: full_reference(model, recipient, cut, donor=donor, update=update, inputs=extra)[0].cpu() for update in UPDATES}
    (capture, handle), row['visits']['capture'] = observed_call(worker, lambda: worker.capture('A', recipient, cut, **extra))
    payload['capture_output'] = capture.cpu()
    del capture, native, native_hidden
    payload['state_before'] = tree_copy(worker.states[handle].state, 'cpu')
    row['captured'] = worker.stats('A')
    if worker.device.type == 'cuda':
        torch.cuda.current_stream().synchronize()
        row['cuda_allocated_before_park'] = torch.cuda.memory_allocated()
    row['parked'] = worker.park('A', handle)
    if worker.device.type == 'cuda':
        row['cuda_allocated_after_park'] = torch.cuda.memory_allocated()
    B, row['visits']['B'] = observed_call(worker, lambda: worker.forward(donor_ids, **extra))
    payload['B_output'] = B.cpu()
    payload['native_B'] = full_reference(model, donor_ids, cut, inputs=extra)[0].cpu()
    del B
    row['foreign_error_type'] = error_type(lambda: worker.resume('B', handle))
    payload['actual'], payload['state_after'] = {}, {}
    for update in UPDATES:
        output, row['visits'][update] = observed_call(worker, lambda: worker.resume('A', handle, donor=donor, update=update))
        payload['actual'][update] = output.cpu()
        del output
        payload['state_after'][update] = tree_copy(worker.states[handle].state, 'cpu')
        worker.park('A', handle)
    row['closed'] = worker.close('A')
    row['stale_error_type'] = error_type(lambda: worker.resume('A', handle))
    return row, payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mode', choices=['tiny', 'gpt2'], required=True)
    args = ap.parse_args()
    verify(args.scope)
    protocol = json.loads((args.scope / 'protocol.json').read_text())
    cases = json.loads((args.scope / 'cases.json').read_text())
    if (platform.python_version(), torch.__version__, transformers.__version__) != ('3.11.0', '2.8.0+cu128', '4.44.2'):
        raise RuntimeError('environment drift')
    from transformers.models.gpt2 import modeling_gpt2
    from transformers.models.llama import modeling_llama
    from transformers.models.opt import modeling_opt
    out = snapshot(args.out, [Path(inspect.getfile(m)) for m in (modeling_gpt2, modeling_llama, modeling_opt)])
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'cases.json', cases)
    write_json(out / 'scope_identity.json', {'capture': str(args.scope), 'manifest_sha256': digest(args.scope / 'manifest.json')})
    result = {'mode': args.mode, 'completed': False, 'rows': [], 'environment': {
        'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'pid': __import__('os').getpid(), 'device': 'cpu' if args.mode == 'tiny' else 'cuda', 'performance_comparison': False}}
    torch.set_num_threads(1)
    configurations = {}
    try:
        if args.mode == 'tiny':
            if torch.cuda.is_initialized():
                raise RuntimeError('CPU packet initialized CUDA')
            tasks = [(arch, seed) for arch in protocol['tiny']['architectures'] for seed in protocol['tiny']['seeds']]
        else:
            root = Path(json.loads((args.scope / 'environment.json').read_text())['model_snapshot'])
            model = transformers.AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True,
                torch_dtype=torch.float16, attn_implementation='eager').eval().cuda()
            write_json(out / 'model_files.json', [{'path': str(p), 'sha256': digest(p), 'bytes': p.stat().st_size}
                for p in sorted(root.glob('*')) if p.name in ('config.json', 'model.safetensors', 'pytorch_model.bin')])
            result['environment']['gpu'] = torch.cuda.get_device_name(0)
            tasks = [('gpt2', c['id']) for c in cases]
        with (out / 'events.jsonl').open('x') as events:
            for arch, case_id in tasks:
                if args.mode == 'tiny':
                    model = tiny_model(arch, case_id)
                    row_case = protocol['tiny']
                    recipient_ids, donor_ids = row_case['recipient_ids'], row_case['donor_ids']
                    cuts = row_case['cuts_zero_based']
                else:
                    row_case = cases[case_id]
                    recipient_ids, donor_ids = row_case['corrupt_ids'], row_case['clean_ids']
                    cuts = protocol['cuts_zero_based']
                worker = RetainedWorker(model, f'{arch}:{case_id}' if args.mode == 'tiny' else protocol['model']['revision'])
                recipient = torch.tensor([recipient_ids], dtype=torch.long, device=worker.device)
                donor_ids = torch.tensor([donor_ids], dtype=torch.long, device=worker.device)
                extra = {'attention_mask': torch.ones_like(recipient)}
                if arch != 'opt':
                    extra['position_ids'] = torch.arange(recipient.shape[1], device=worker.device).unsqueeze(0) + (3 if args.mode == 'tiny' else 0)
                configurations[arch] = model.config.to_dict()
                for cut in cuts:
                    row, payload = acquire_case(model, worker, architecture=arch, case_id=case_id, cut=cut,
                                                recipient=recipient, donor_ids=donor_ids, extra=extra)
                    row['tensors'] = f'{arch}_{case_id:02d}_{cut:02d}.pt'
                    if args.mode == 'gpt2':
                        aid, bid = row_case['a_id'], row_case['b_id']
                        delta = lambda z: float(z[0, -1, aid].float() - z[0, -1, bid].float())
                        row['task_deltas'] = {'clean': delta(payload['native_B']), 'corrupt': delta(payload['native_initial']),
                                              **{u: delta(payload['reference'][u]) for u in UPDATES}}
                    torch.save(payload, out / row['tensors'])
                    result['rows'].append(row)
                    events.write(json.dumps({'monotonic_ns': time.monotonic_ns(), 'row': row}) + '\n'); events.flush()
                    print(json.dumps({'architecture': arch, 'case_id': case_id, 'cut': cut, 'saved': row['tensors']}), flush=True)
            result['completed'] = True
    except BaseException as exc:
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
    finally:
        result['environment']['cuda_initialized'] = torch.cuda.is_initialized()
        write_json(out / 'configs.json', configurations)
        write_json(out / 'result.json', result)
        reduction = reduce_capture(out)
        write_json(out / 'reduction.json', reduction)
        seal(out)
    print(json.dumps({'qualified': reduction['qualified'], 'rows': len(result['rows']), 'error': result.get('error')}))
    return 0 if reduction['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
