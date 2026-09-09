#!/usr/bin/env python3
"""Qualify canonical FlexGen on supplied IDs, not its CLI's padded Paris prompt.

No library edits. Calls OptLM.generate unchanged. The separate oracle call
observes output-head logits by temporarily wrapping F.linear; timed calls do
not contain that observer. Exact oracle failure stops BEFORE warm timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalized(name):
    return name.removeprefix('model.').replace('decoder.final_layer_norm', 'decoder.layer_norm')


def verify_conversion(reference, root):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(reference['model'], revision=reference['revision'],
                                      local_files_only=True))
    assert snapshot.name == reference['revision'], 'checkpoint snapshot differs from pin'
    config = json.loads((snapshot / 'config.json').read_text())
    depth = config['num_hidden_layers']
    names = ['decoder.embed_tokens.weight', 'decoder.embed_positions.weight',
             'decoder.layer_norm.weight', 'decoder.layer_norm.bias',
             'decoder.layers.0.self_attn.q_proj.weight',
             f'decoder.layers.{depth // 2}.fc1.weight',
             f'decoder.layers.{depth - 1}.fc2.weight',
             f'decoder.layers.{depth - 1}.self_attn.out_proj.weight']
    index = snapshot / 'pytorch_model.bin.index.json'
    mapping = json.loads(index.read_text())['weight_map'] if index.exists() else None
    shards = sorted(set(mapping.values())) if mapping else ['pytorch_model.bin']
    checks = []
    for shard in shards:
        if mapping and not any(normalized(k) in names for k, v in mapping.items() if v == shard):
            continue
        state = torch.load(snapshot / shard, map_location='cpu', weights_only=True, mmap=True)
        for key, tensor in state.items():
            name = normalized(key)
            if name not in names:
                continue
            target = root / (reference['model'].split('/')[-1] + '-np') / name
            arr = np.load(target, mmap_mode='r', allow_pickle=False)
            assert arr.dtype == np.float16 and tensor.dtype == torch.float16, name
            assert arr.shape == tuple(tensor.shape), name
            # NumPy comparison is read-only and does not materialize a second
            # checkpoint. This verifies whole selected tensors, not spot values.
            assert np.array_equal(arr, tensor.numpy()), name
            checks.append(dict(name=name, shape=list(arr.shape), source_shard=shard,
                               converted_sha256=sha(target), equal=True))
            del arr
        del state
    assert {c['name'] for c in checks} == set(names), 'missing conversion checks'
    return config, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--weights-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--weight-gpu-percent', type=int, required=True)
    ap.add_argument('--warm-calls', type=int, default=0)
    ap.add_argument('--gpu-budget-gib', type=float, default=40.0)
    ap.add_argument('--host-budget-gib', type=float, default=112.0)
    a = ap.parse_args()
    assert 0 <= a.weight_gpu_percent <= 100 and a.warm_calls >= 0
    from ring_layout_pilot import preflight
    preflight(())
    a.out.mkdir(parents=True, exist_ok=False)
    reference = json.loads(a.reference.read_text())
    shutil.copyfile(a.reference, a.out / 'reference.json')
    manifest = dict(status='RUNNING', argv=sys.argv, reference_sha256=sha(a.reference),
                    started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    units='bytes and seconds; GiB = 2**30 bytes',
                    oracle_rule='exact IDs and first-step logits; no fitted tolerance',
                    source_sha256={}, torch=None)
    def save():
        (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    save()
    samples = []
    stop = threading.Event()
    invalid = threading.Event()
    def monitor():
        while not stop.is_set():
            row = dict(monotonic=time.monotonic())
            try:
                raw = subprocess.check_output(
                    ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                    text=True, timeout=10).strip()
                row['gpu'] = raw
                unexpected = [line for line in raw.splitlines() if int(line.split(',')[0]) != os.getpid()]
                row['unexpected'] = unexpected
                if unexpected:
                    row['unexpected_process_details'] = []
                    for line in unexpected:
                        pid = int(line.split(',')[0])
                        try:
                            row['unexpected_process_details'].append(dict(
                                pid=pid, cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace'),
                                status=Path(f'/proc/{pid}/status').read_text()))
                        except FileNotFoundError:
                            row['unexpected_process_details'].append(dict(pid=pid, exited_before_inspection=True))
                    invalid.set()
                row['peak_host_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                if row['peak_host_rss_bytes'] > a.host_budget_gib * 2**30:
                    invalid.set()
                for line in raw.splitlines():
                    if int(line.split(',')[0]) == os.getpid():
                        used_mib = int(line.split(',')[1].strip().split()[0])
                        if used_mib * 2**20 > a.gpu_budget_gib * 2**30:
                            invalid.set()
            except Exception as exc:
                row['error'] = repr(exc)
                invalid.set()
            samples.append(row)
            with (a.out / 'process_samples.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            stop.wait(1)
    observer = threading.Thread(target=monitor, daemon=True)
    observer.start()
    env = None
    try:
        import numpy as np
        import torch
        import flexgen
        import flexgen.flex_opt as flex
        import torch.nn.functional as F
        from flexgen.utils import ExecutionEnv
        from flexgen.compression import CompressionConfig
        from flexgen.timer import timers
        manifest['torch'] = torch.__version__
        package = Path(flexgen.__file__).parent
        sources = list(package.rglob('*.py')) + [Path(__file__).resolve(),
                  Path(__file__).with_name('ring_layout_pilot.py').resolve()]
        for src in sources:
            rel = str(src.relative_to(package)) if src.is_relative_to(package) else src.name
            dst = a.out / 'executed_source' / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            manifest['source_sha256'][str(src)] = sha(src)
        config, checks = verify_conversion(reference, a.weights_root)
        manifest['conversion_checks'] = checks
        manifest['conversion_scope'] = 'Eight complete tensors; not every checkpoint tensor.'
        save()
        cfg = flex.get_opt_config(reference['model'])
        for fg, hf in [('hidden_size', 'hidden_size'), ('num_hidden_layers', 'num_hidden_layers'),
                       ('n_head', 'num_attention_heads'), ('ffn_embed_dim', 'ffn_dim'),
                       ('vocab_size', 'vocab_size')]:
            assert getattr(cfg, fg) == config[hf], (fg, hf)
        assert cfg.pad_token_id not in reference['prompt_ids'], 'fixture must be unpadded'
        torch.cuda.set_per_process_memory_fraction(min(1., a.gpu_budget_gib * 2**30 /
            torch.cuda.get_device_properties(0).total_memory))
        env = ExecutionEnv.create(str(a.out / 'offload'))
        compression = CompressionConfig(num_bits=4, group_size=64, group_dim=0, symmetric=False)
        policy = flex.Policy(1, 1, a.weight_gpu_percent, 100-a.weight_gpu_percent,
                             100, 0, 100, 0, True, True, True, False, 1.0,
                             False, compression, False, compression)
        manifest['policy'] = repr(policy)
        t0 = time.perf_counter()
        model = flex.OptLM(cfg, env, str(a.weights_root), policy)
        torch.cuda.synchronize()
        manifest['load_seconds'] = time.perf_counter() - t0
        homes = [w for h in model.weight_home for w in h.val]
        manifest['weight_bytes_by_device'] = {
            kind: sum(int(w.bytes) for w in homes if str(w.device.device_type) == kind)
            for kind in sorted({str(w.device.device_type) for w in homes})}
        weight_ids = {id(w) for w in homes}
        copied = [0]
        from flexgen.pytorch_backend import TorchTensor, DeviceType
        tensor_copy = TorchTensor.copy
        def count_copy(tensor, dst, src_indices=None):
            if id(tensor) in weight_ids and tensor.device.device_type == DeviceType.CPU and dst.device_type == DeviceType.CUDA:
                assert src_indices is None, 'partial weight copy needs separate accounting'
                copied[0] += int(tensor.bytes)
            return tensor_copy(tensor, dst, src_indices)
        TorchTensor.copy = count_copy
        original_output = env.gpu.opt_output_embed
        logits = []
        def observed_output(*args, **kwargs):
            original_linear = F.linear
            def linear(*linear_args, **linear_kwargs):
                result = original_linear(*linear_args, **linear_kwargs)
                logits.append(result[:, -1, :].detach().float().cpu().tolist()[0])
                return result
            F.linear = linear
            try:
                return original_output(*args, **kwargs)
            finally:
                F.linear = original_linear
        env.gpu.opt_output_embed = observed_output
        output = model.generate([reference['prompt_ids']], max_new_tokens=len(reference['generated_ids']),
                                do_sample=False, stop=None, verbose=0)
        env.gpu.opt_output_embed = original_output
        ids = output[0, len(reference['prompt_ids']):].tolist()
        oracle = dict(generated_ids=ids, logits_by_step=logits,
                      ids_equal=ids == reference['generated_ids'],
                      first_logits_equal=bool(logits) and logits[0] == reference['logits_last'])
        if logits:
            oracle['first_logits_max_abs_error'] = float(np.max(np.abs(
                np.asarray(logits[0]) - np.asarray(reference['logits_last']))))
        (a.out / 'oracle.json').write_text(json.dumps(oracle))
        assert len(logits) == len(reference['generated_ids']), 'missing output-head observations'
        assert oracle['ids_equal'] and oracle['first_logits_equal'], 'independent output oracle failed'
        assert not invalid.is_set(), 'process ownership or resource observation invalid'
        calls = []
        for i in range(a.warm_calls):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timers('generate').reset()
            before = copied[0]
            t0 = time.perf_counter()
            output = model.generate([reference['prompt_ids']], max_new_tokens=len(reference['generated_ids']),
                                    do_sample=False, stop=None, verbose=0)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            ids = output[0, len(reference['prompt_ids']):].tolist()
            calls.append(dict(index=i, request_seconds=elapsed,
                              step_seconds=list(timers('generate').costs), generated_ids=ids,
                              weight_h2d_bytes=copied[0]-before,
                              allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))
            (a.out / 'calls.json').write_text(json.dumps(calls, indent=2))
            assert ids == reference['generated_ids'], 'warm generated sequence differs'
            assert not invalid.is_set(), 'process ownership or resource observation invalid'
            assert calls[-1]['peak_reserved'] <= a.gpu_budget_gib * 2**30
            print(f'call {i}: {elapsed:.6f} s', flush=True)
        manifest['status'] = 'PASS'
    except BaseException as exc:
        manifest['status'] = 'FAIL'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        stop.set()
        observer.join(timeout=15)
        if env is not None:
            env.close_copy_threads()
        if invalid.is_set() or observer.is_alive():
            manifest['status'] = 'INVALID_PROCESS_OR_RESOURCE_OBSERVATION'
        manifest['source_drift'] = [p for p, digest in manifest['source_sha256'].items() if sha(p) != digest]
        if manifest['source_drift']:
            manifest['status'] = 'INVALID_SOURCE_DRIFT'
        manifest['peak_host_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save()
        (a.out / 'process_samples.json').write_text(json.dumps(samples, indent=2))
        hashes = {str(p.relative_to(a.out)): sha(p) for p in a.out.rglob('*')
                  if p.is_file() and p.name != 'SHA256.json'}
        (a.out / 'SHA256.json').write_text(json.dumps(hashes, indent=2, sort_keys=True))
    return 0 if manifest['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
