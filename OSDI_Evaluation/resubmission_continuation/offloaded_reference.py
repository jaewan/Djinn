"""R9-4 full-forward OPT oracle and equally offloaded retained-worker qualification.

Accelerate owns placement; neither Djinn's suffix adapter nor its ring is used.
Every intervention reference recomputes the complete recipient. No timing claim.
"""
import argparse
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
import time
import traceback
import torch
import transformers

from baseline import RetainedWorker
from evidence import snapshot, seal, verify, digest, write_json
from qualify import acquire_case
from reduce import reduce_case


def load_model(scope, gpu_gib=32):
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    return transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='eager', device_map='auto',
        max_memory={0: int(gpu_gib * 1024**3), 'cpu': 112 * 1024**3},
        low_cpu_mem_usage=True).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.scope)
    from transformers.models.opt import modeling_opt
    import accelerate.hooks
    out = snapshot(a.out, [Path(inspect.getfile(x)) for x in (modeling_opt, accelerate.hooks)])
    protocol = json.loads((a.scope / 'protocol.json').read_text())
    cases = json.loads((a.scope / 'cases.json').read_text())
    write_json(out / 'protocol.json', protocol); write_json(out / 'cases.json', cases)
    write_json(out / 'scope_identity.json', {'scope': str(a.scope), 'sha256': digest(a.scope / 'manifest.json')})
    result = {'completed': False, 'rows': [], 'performance_comparison': False,
              'placement': 'Accelerate auto GPU 32 GiB / CPU 112 GiB',
              'tolerance': {'atol': 0, 'rtol': 0}}
    torch.set_num_threads(1)
    try:
        model = load_model(a.scope)
        write_json(out / 'placement.json', {'device_map': model.hf_device_map,
            'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'allocated_after_load': torch.cuda.memory_allocated(), 'reserved_after_load': torch.cuda.memory_reserved()})
        if not any(str(d) == 'cpu' for d in model.hf_device_map.values()):
            raise RuntimeError('oracle did not offload')
        worker = RetainedWorker(model, protocol['model']['revision'])
        # Native module boundaries independently observed. These are precisely
        # the OPT weight groups (whole decoder blocks plus embedding/head/tail).
        names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions']
        names += ['model.decoder.project_in'] if model.model.decoder.project_in is not None else []
        names += [f'model.decoder.layers.{i}' for i in range(model.config.num_hidden_layers)]
        names += ['model.decoder.final_layer_norm'] if model.model.decoder.final_layer_norm is not None else []
        names += ['model.decoder.project_out'] if model.model.decoder.project_out is not None else []
        names += ['lm_head']
        with (out / 'events.jsonl').open('x') as log:
            for case in cases:
                recipient = torch.tensor([case['corrupt_ids']], device=worker.device)
                donor = torch.tensor([case['clean_ids']], device=worker.device)
                extra = {'attention_mask': torch.ones_like(recipient)}
                for cut in protocol['cuts_zero_based']:
                    visits = []
                    with ExitStack() as stack:
                        for name in names:
                            stack.callback(model.get_submodule(name).register_forward_pre_hook(
                                lambda _m, _a, n=name: visits.append(n)).remove)
                        row, payload = acquire_case(model, worker, architecture='opt', case_id=case['id'], cut=cut,
                            recipient=recipient, donor_ids=donor, extra=extra)
                    # The first oracle donor call is a full native forward;
                    # assert its actual trace, then retain it as independent
                    # expected order for the separate public-path acquisition.
                    if visits[:len(names)] != names: raise RuntimeError('native OPT weight trace differs')
                    payload['native_weight_visits'] = visits[:len(names)]
                    row['tensors'] = f'opt_{case["id"]:02d}_{cut:02d}.pt'
                    aid, bid = case['a_id'], case['b_id']
                    delta = lambda z: float(z[0, -1, aid].float() - z[0, -1, bid].float())
                    row['task_deltas'] = {'clean': delta(payload['native_B']), 'corrupt': delta(payload['native_initial']),
                        **{u: delta(z) for u, z in payload['reference'].items()}}
                    row['checks'] = reduce_case(row, payload, cut=cut, length=recipient.shape[1],
                        layers=model.config.num_hidden_layers, vocab=model.config.vocab_size,
                        tolerance=result['tolerance'])
                    torch.save(payload, out / row['tensors'])
                    row['passed'] = all(row['checks'].values())
                    result['rows'].append(row)
                    log.write(json.dumps({'monotonic_ns': time.monotonic_ns(), 'row': row}) + '\n'); log.flush()
                    print(json.dumps({'case': case['id'], 'cut': cut, 'passed': row['passed'],
                        'failed': [k for k, v in row['checks'].items() if not v]}), flush=True)
        result['completed'] = True
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        result['qualified'] = result['completed'] and len(result['rows']) == len(cases) * len(protocol['cuts_zero_based']) and all(r['passed'] for r in result['rows'])
        write_json(out / 'result.json', result); seal(out)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
    return 0 if result['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
