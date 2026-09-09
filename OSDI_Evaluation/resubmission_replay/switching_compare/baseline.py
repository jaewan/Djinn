"""Bounded immutable pinned-host LRU and independent HF G50 reference.

This is an ordinary single retained worker, not a Djinn client. Parameters and
buffers share unique storage copies, including tied and strided views. Eviction
rebinds authoritative host images; immutable CUDA copies need no D2H. Timings
are native-worker intervals, never silently compared as wire-service latency.
Run CUDA roles only under the main-owned GPU guard/acquisition wrapper.
"""
from collections import OrderedDict
from dataclasses import dataclass
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import weakref

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def validate_spec(spec):
    if spec.get('dtype') not in {'float16', 'float32'}:
        raise ValueError('explicit supported dtype required')
    if spec.get('generated_tokens') != 50 or spec.get('stop_on_eos', False) is not False:
        raise ValueError('this acquisition requires actual G50 with EOS stopping disabled')
    for key in ('gpu_weight_budget_bytes', 'host_budget_bytes'):
        if type(spec.get(key)) is not int or spec[key] <= 0:
            raise ValueError('positive integer ' + key + ' required')
    models = spec.get('models', {})
    if not models or not spec.get('trace') or any(k not in models for k in spec['trace']):
        raise ValueError('known nonempty model trace required')
    for identity in models.values():
        if not identity.get('model_id') or not re.fullmatch('[0-9a-f]{40}', identity.get('revision', '')):
            raise ValueError('model_id and immutable 40-hex revision required')
        ids = identity.get('input_ids')
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError('explicit nonempty integer input vector required')
    return spec


def process_memory():
    """Linux process measurements, not estimates of all owned tensor storage."""
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key = line.split(':', 1)[0]
        if key in {'VmRSS', 'VmHWM', 'VmLck'}:
            values[key] = int(line.split()[1]) * 1024
    return {'rss_bytes': values.get('VmRSS'), 'peak_rss_bytes': values.get('VmHWM'),
            'os_locked_bytes': values.get('VmLck')}


def _raw_bytes(tensor):
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,))


def _storage_id(tensor):
    return (str(tensor.device), tensor.untyped_storage()._cdata)


@dataclass
class Binding:
    name: str
    parent: object
    leaf: str
    parameter: bool
    group: int
    alias: int
    dtype: object
    shape: tuple
    stride: tuple
    offset: int


class HostImage:
    """An immutable CPU image plus one model shell; no retained old GPU view.

    `pin=False` and CPU-copy activation exist only for storage/lifetime tests.
    CUDA acquisition refuses unpinned images. There are no forwards, hooks,
    async work, training, or model mutation while bindings are being changed.
    """
    def __init__(self, model, *, pin=True):
        self.model = model.eval().requires_grad_(False)
        self.bindings = []
        self.host = []
        self.device_bases = []
        self.resident = False
        self.pin = pin
        groups = {}
        group_kinds = {}
        modules = dict(model.named_modules())
        for parameter, named in ((True, model.named_parameters(remove_duplicate=False)),
                                 (False, model.named_buffers(remove_duplicate=False))):
            for name, tensor in named:
                if tensor.device.type != 'cpu' or tensor.layout != torch.strided:
                    raise ValueError('host preparation requires dense CPU tensors')
                identity = _storage_id(tensor)
                if identity not in groups:
                    groups[identity] = len(self.host)
                    raw = _raw_bytes(tensor)
                    # Even an already pinned source gets an independent image.
                    backing = torch.empty(raw.numel(), dtype=torch.uint8, pin_memory=pin)
                    backing.copy_(raw)
                    self.host.append(backing)
                parent, _, leaf = name.rpartition('.')
                group = groups[identity]
                persistent = parameter or leaf not in modules[parent]._non_persistent_buffers_set
                group_kinds.setdefault(group, set()).add('weight' if persistent else 'buffer')
                self.bindings.append(Binding(name, modules[parent], leaf, parameter,
                    group, id(tensor), tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()),
                    tensor.storage_offset()))
        if not self.bindings:
            raise ValueError('empty model is not a storage fixture')
        self.weight_groups = {g for g, kinds in group_kinds.items() if 'weight' in kinds}
        self.buffer_groups = set(range(len(self.host))) - self.weight_groups
        self.weight_bytes = sum(self.host[g].numel() for g in self.weight_groups)
        self.buffer_bytes = sum(self.host[g].numel() for g in self.buffer_groups)
        self._bind(self.host)
        self.initial_digests = self.host_digests()

    def _bind(self, bases):
        aliases = {}
        for binding in self.bindings:
            if binding.alias not in aliases:
                aliases[binding.alias] = torch.empty(0, dtype=binding.dtype,
                    device=bases[binding.group].device).set_(
                        bases[binding.group].untyped_storage(), binding.offset,
                        binding.shape, binding.stride)
            view = aliases[binding.alias]
            if binding.parameter:
                binding.parent._parameters[binding.leaf].data = view
            else:
                binding.parent._buffers[binding.leaf] = view

    def host_digests(self):
        return [hashlib.sha256(memoryview(raw.numpy())).hexdigest() for raw in self.host]

    def assert_host_unchanged(self):
        if self.host_digests() != self.initial_digests:
            raise AssertionError('authoritative immutable host image was mutated')

    def activate(self, device='cuda:0'):
        if self.resident:
            raise RuntimeError('activation of an already resident model')
        if str(device).startswith('cuda') and not all(raw.is_pinned() for raw in self.host):
            raise RuntimeError('CUDA baseline requires genuine pinned CPU images')
        copies = []
        bases = []
        try:
            for group, raw in enumerate(self.host):
                begin = time.monotonic_ns()
                value = raw.to(device=device, non_blocking=True, copy=True)
                bases.append(value)
                copies.append({'storage_group': group, 'bytes': value.numel(),
                    'kind': 'weight' if group in self.weight_groups else 'buffer',
                    'source_device': str(raw.device), 'destination_device': str(value.device),
                    'start_ns': begin, 'end_ns': time.monotonic_ns()})
            self._bind(bases)
            if str(device).startswith('cuda'):
                torch.cuda.synchronize(device)
        except BaseException:
            if str(device).startswith('cuda'):
                torch.cuda.synchronize(device)
            self._bind(self.host)
            bases.clear()
            raise
        self.device_bases = bases
        self.resident = True
        return copies

    def retire(self):
        if not self.resident:
            raise RuntimeError('retirement of a nonresident model')
        if self.device_bases[0].device.type == 'cuda':
            torch.cuda.synchronize(self.device_bases[0].device)
        self._bind(self.host)
        self.device_bases.clear()
        self.resident = False
        # No CPU transfer API is called: the immutable host copy already exists.
        return {'weight_d2h_bytes': 0, 'buffer_d2h_bytes': 0}

    def inventory(self):
        named = dict(self.model.named_parameters(remove_duplicate=False))
        named.update(dict(self.model.named_buffers(remove_duplicate=False)))
        if set(named) != {b.name for b in self.bindings}:
            raise AssertionError('named tensor inventory changed during immutable execution')
        expected = self.device_bases if self.resident else self.host
        alias_storage = {}
        rows = []
        for binding in self.bindings:
            value = named[binding.name]
            base = expected[binding.group]
            if (_storage_id(value) != _storage_id(base) or tuple(value.shape) != binding.shape
                    or tuple(value.stride()) != binding.stride or value.dtype != binding.dtype
                    or value.storage_offset() != binding.offset):
                raise AssertionError('stale/foreign tensor binding: ' + binding.name)
            prior = alias_storage.setdefault(binding.alias, id(value))
            if prior != id(value):
                raise AssertionError('tied tensor object alias was lost: ' + binding.name)
            rows.append({'name': binding.name, 'kind': 'weight' if binding.parameter else 'buffer',
                'storage_group': binding.group, 'storage_id': value.untyped_storage()._cdata,
                'device': str(value.device), 'shape': list(value.shape), 'stride': list(value.stride()),
                'storage_offset': value.storage_offset(), 'dtype': str(value.dtype),
                'logical_bytes': value.numel() * value.element_size()})
        return {'resident': self.resident, 'weight_storage_bytes': self.weight_bytes,
            'auxiliary_buffer_storage_bytes': self.buffer_bytes, 'bindings': rows,
            'authoritative_host': [{'storage_group': g, 'storage_id': raw.untyped_storage()._cdata,
                'bytes': raw.numel(), 'pinned': raw.is_pinned(), 'device': str(raw.device)}
                for g, raw in enumerate(self.host)],
            'device_copy_storage': [{'storage_group': g, 'storage_id': raw.untyped_storage()._cdata,
                'bytes': raw.numel(), 'device': str(raw.device)}
                for g, raw in enumerate(self.device_bases)]}


class RetainedLRU:
    """Byte-budget LRU without Djinn's contiguous-allocation constraint."""
    def __init__(self, images, weight_budget, *, device='cuda:0'):
        if type(weight_budget) is not int or weight_budget <= 0:
            raise ValueError('positive weight budget required')
        if not images or any(i.resident or not 0 < i.weight_bytes <= weight_budget for i in images.values()):
            raise ValueError('all host-only models must individually fit the weight budget')
        self.images, self.weight_budget, self.device = images, weight_budget, device
        self.resident, self.seen = OrderedDict(), set()

    def admit(self, key):
        image = self.images[key]
        hit = key in self.resident
        evicted, operations, transfers = [], [], []
        if hit:
            self.resident.move_to_end(key)
        else:
            while sum(self.images[k].weight_bytes for k in self.resident) + image.weight_bytes > self.weight_budget:
                victim, _ = self.resident.popitem(last=False)
                begin = time.monotonic_ns()
                self.images[victim].retire()
                operations.append({'kind': 'retire', 'role': 'victim_retirement',
                    'model': victim, 'start_ns': begin, 'end_ns': time.monotonic_ns()})
                evicted.append(victim)
            begin = time.monotonic_ns()
            transfers = image.activate(self.device)
            operations.append({'kind': 'h2d', 'role': 'activation', 'model': key,
                'start_ns': begin, 'end_ns': time.monotonic_ns()})
            self.resident[key] = None
        row = {'hit': hit, 'evicted': evicted,
            'miss_class': 'hit' if hit else ('capacity' if key in self.seen else 'compulsory'),
            'resident_lru_order': list(self.resident),
            'resident_bytes': sum(self.images[k].weight_bytes for k in self.resident),
            'loaded_weight_payload_bytes': sum(t['bytes'] for t in transfers if t['kind'] == 'weight'),
            'weight_h2d_bytes': sum(t['bytes'] for t in transfers if t['kind'] == 'weight'),
            'buffer_h2d_bytes': sum(t['bytes'] for t in transfers if t['kind'] == 'buffer'),
            'weight_d2h_bytes': 0, 'buffer_d2h_bytes': 0, 'offset': None,
            'operations': operations, 'transfers': transfers}
        self.seen.add(key)
        return row

    def close(self):
        for key in list(self.resident):
            self.images[key].retire()
            del self.resident[key]


@dataclass
class GenerationSession:
    ids: object
    logits: object
    cache: object

    def close(self):
        self.ids = self.logits = self.cache = None


def session_tensor_references(session):
    """Weak references do not prolong device allocations during close checks."""
    observed = {}
    def visit(value):
        if torch.is_tensor(value):
            observed[id(value)] = weakref.ref(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif value is not None:
            raise TypeError('unqualified session cache representation')
    for value in (session.ids, session.logits, session.cache):
        visit(value)
    return list(observed.values())


@torch.inference_mode()
def ordinary_greedy(model, input_ids, count=50):
    """Independent plain HF forward loop, no import of Djinn's decode code."""
    if type(count) is not int or count <= 0:
        raise ValueError('positive output count required')
    ids, cache, generated, logits = input_ids, None, [], None
    for _ in range(count):
        output = model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True)
        logits, cache = output.logits, output.past_key_values
        ids = logits[:, -1, :].argmax(-1, keepdim=True)
        generated.append(ids)
    return GenerationSession(torch.cat(generated, dim=1), logits, cache)


@torch.inference_mode()
def independent_hf_reference(model, input_ids, count=50):
    """HF generate, not the loop above; exact work even when model emits EOS.

    In transformers4.44 an explicit GenerationConfig with EOS=None falls back
    to model.generation_config. Replace that default for this isolated oracle,
    restoring it afterward. Raw final logits are normalized to FP32 values.
    """
    from transformers import GenerationConfig
    saved = model.generation_config
    config = GenerationConfig.from_model_config(model.config)
    config.eos_token_id = None
    config.forced_eos_token_id = None
    config.forced_bos_token_id = None
    config.pad_token_id = 0 if config.pad_token_id is None else config.pad_token_id
    config.do_sample = False
    config.num_beams = 1
    config.repetition_penalty = 1.0
    config.no_repeat_ngram_size = 0
    config.min_length = 0
    model.generation_config = config
    try:
        output = model.generate(input_ids=input_ids, max_new_tokens=count,
            do_sample=False, use_cache=True, eos_token_id=None,
            return_dict_in_generate=True, output_logits=True)
        generated = output.sequences[:, input_ids.shape[1]:].detach().cpu()
        if generated.shape != (1, count) or len(output.logits) != count:
            raise AssertionError('HF reference did not execute the complete fixed-token workload')
        return generated, output.logits[-1].unsqueeze(1).float().detach().cpu()
    finally:
        model.generation_config = saved


def eos_ids(model):
    value = getattr(model.generation_config, 'eos_token_id', None)
    if value is None:
        value = getattr(model.config, 'eos_token_id', None)
    return list(value) if isinstance(value, (list, tuple)) else ([] if value is None else [int(value)])


def validate_output(ids, logits, expected_ids, expected_logits, count=50):
    if not isinstance(ids, list) or len(ids) != count or any(type(x) is not int or x < 0 for x in ids):
        raise AssertionError('incorrect actual generated-token count or token types')
    if ids != expected_ids or not torch.equal(logits.float(), expected_logits.float()):
        raise AssertionError('generated IDs or complete final logits differ from independent reference')


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _load(identity, dtype):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(identity['model_id'], revision=identity['revision'],
        torch_dtype=dtype, attn_implementation='eager', local_files_only=True).eval()
    if getattr(model.config, '_commit_hash', None) != identity['revision']:
        raise AssertionError('worker loaded a different checkpoint revision')
    return model


def _cuda_memory():
    return {'cuda_allocated_bytes': torch.cuda.memory_allocated(),
            'cuda_reserved_bytes': torch.cuda.memory_reserved(),
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}


def run_reference(spec, out):
    dtype = getattr(torch, spec['dtype'])
    report = {'schema': 'r9ab-native-g50/1', 'models': {}, 'completed': False,
        'scope': 'untimed independent oracle; not a measured baseline setup/cold arm',
        'output_dtype_normalization': 'FP32 values; no fitted tolerance',
        'reference': 'transformers.generate; eager, batch1, fixed50, EOS stop disabled'}
    for key, identity in spec['models'].items():
        model = _load(identity, dtype).to('cuda:0')
        ids = torch.tensor([identity['input_ids']], dtype=torch.long, device='cuda:0')
        outputs = []
        for repeat in range(2):
            generated, logits = independent_hf_reference(model, ids, spec['generated_tokens'])
            name = f'reference_{key}_{repeat}.pt'
            torch.save(logits, out / name)
            outputs.append({'generated_ids': generated[0].tolist(), 'final_logits': name})
        if outputs[0]['generated_ids'] != outputs[1]['generated_ids']:
            raise AssertionError('native token sequence is not repeatable')
        if not torch.equal(torch.load(out / outputs[0]['final_logits'], weights_only=True),
                           torch.load(out / outputs[1]['final_logits'], weights_only=True)):
            raise AssertionError('native full final logits are not repeatable')
        report['models'][key] = dict(identity, outputs=outputs, eos_token_ids=eos_ids(model),
            generated_ids=outputs[0]['generated_ids'], logits_file=outputs[0]['final_logits'],
            repeat_ids=outputs[1]['generated_ids'], repeat_logits_file=outputs[1]['final_logits'],
            dtype=str(next(model.parameters()).dtype), resources=dict(process_memory(), **_cuda_memory()))
        del generated, logits, ids, model
        # Reference roles are untimed, one-model independent runs. No allocator
        # cache clearing occurs in the measured retained-worker request path.
        torch.cuda.synchronize()
    report['completed'] = True
    _write(out / 'reference.json', report)
    return report


def run_baseline(spec, out):
    dtype = getattr(torch, spec['dtype'])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic_ns()
    images, setup = {}, []
    for key, identity in spec['models'].items():
        begin = time.monotonic_ns()
        model = _load(identity, dtype)
        loaded = time.monotonic_ns()
        image = HostImage(model, pin=True)
        for field, observed in (('expected_weight_bytes', image.weight_bytes),
                                ('expected_aux_bytes', image.buffer_bytes)):
            if field in identity and identity[field] != observed:
                raise AssertionError('actual native storage geometry differs from frozen ' + field)
        images[key] = image
        memory = process_memory()
        if memory['peak_rss_bytes'] > spec['host_budget_bytes']:
            raise RuntimeError('declared whole-process host cap exceeded during setup')
        setup.append({'model': key, 'start_ns': begin, 'loaded_ns': loaded,
            'pinned_ns': time.monotonic_ns(), 'memory': memory,
            'inventory': image.inventory()})
    cache = RetainedLRU(images, spec['gpu_weight_budget_bytes'])
    setup_end = time.monotonic_ns()
    report = {'schema': 'r9ab-pinned-lru/1', 'spec': spec, 'pid': os.getpid(),
        'transport': 'native retained worker, no wire/RPC; do not call wire latency',
        'timing_instrumentation': 'selection, host-view rebind, copy and decode within response; inventories after full cycle',
        'output_normalization': 'raw FP16 final logits copied to CPU, losslessly converted to FP32 artifact values; no fitted tolerance',
        'budget_basis': 'unique parameter/persistent-buffer storages; nonpersistent buffers and actual CUDA allocator observations separate',
        'copy_scope': 'explicit owned immutable model storage copies; token inputs/outputs and KV are not weight copies',
        'setup_start_ns': start, 'setup_finished_ns': setup_end, 'setup': setup,
        'initial_resident_models': [], 'requests': [], 'completed': False}
    try:
        for ordinal, key in enumerate(spec['trace']):
            identity = spec['models'][key]
            begin = time.monotonic_ns()
            row = cache.admit(key)
            row.update(ordinal=ordinal, model=key, revision=identity['revision'],
                input_ids=identity['input_ids'], setup_finished_ns=setup_end, request_start_ns=begin)
            generation_start = time.monotonic_ns()
            input_tensor = torch.tensor([identity['input_ids']], device='cuda:0')
            session = ordinary_greedy(images[key].model, input_tensor, spec['generated_tokens'])
            generated = session.ids.detach().cpu()[0].tolist()
            logits = session.logits.detach().cpu().float()
            torch.cuda.synchronize()
            output_received = time.monotonic_ns()
            row['operations'].append({'kind': 'forward', 'role': 'generation', 'model': key,
                'start_ns': generation_start, 'end_ns': output_received})
            close_begin = time.monotonic_ns()
            session_refs = session_tensor_references(session)
            session.close()
            del input_tensor
            torch.cuda.synchronize()
            closed = time.monotonic_ns()
            cleanup = {'observed_tensor_objects_before_close': len(session_refs),
                'tensor_objects_still_alive_after_close': sum(ref() is not None for ref in session_refs),
                'ids_is_none': session.ids is None, 'logits_is_none': session.logits is None,
                'cache_is_none': session.cache is None}
            if not session_refs or cleanup['tensor_objects_still_alive_after_close']:
                raise AssertionError('session tensor objects survive declared close')
            row['operations'].append({'kind': 'close', 'role': 'session_close',
                'start_ns': close_begin, 'end_ns': closed})
            row.update(generated_ids=generated, generated_token_count=len(generated),
                requested_new_tokens=spec['generated_tokens'], stop_on_eos=False,
                stop_reason='max_new_tokens', eos_token_ids=eos_ids(images[key].model),
                output_received_ns=output_received, close_ack_ns=closed,
                service_cycle_end_ns=closed, close_success=True,
                session_cleanup=cleanup,
                session_cleanup_scope='known session tensor object weakrefs, not total CUDA allocator reclamation')
            row['eos_position'] = next((i for i, token in enumerate(generated)
                                        if token in row['eos_token_ids']), None)
            if len(generated) != spec['generated_tokens'] or not torch.isfinite(logits).all():
                raise AssertionError('baseline generation did not complete finite G50 output')
            path = f'baseline_{ordinal:03d}_{key}.pt'
            torch.save(logits, out / path)
            row.update(logits_file=path, resources=dict(process_memory(), **_cuda_memory()),
                inventories={name: image.inventory() for name, image in images.items()})
            if row['resources']['peak_rss_bytes'] > spec['host_budget_bytes']:
                raise RuntimeError('declared whole-process host cap exceeded during trace')
            report['requests'].append(row)
            _write(out / f'request_{ordinal:03d}.json', row)
        for image in images.values():
            image.assert_host_unchanged()
        report['immutable_host_images_unchanged'] = True
        report['completed'] = True
    finally:
        cleanup_begin = time.monotonic_ns()
        cache.close()
        report['final'] = {'start_ns': cleanup_begin, 'end_ns': time.monotonic_ns(),
            'resident_models': list(cache.resident),
            'inventories': {key: image.inventory() for key, image in images.items()},
            'resources': dict(process_memory(), **_cuda_memory())}
        _write(out / 'result.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('reference', 'run'))
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--i-have-gpu-approval', action='store_true')
    args = parser.parse_args(argv)
    spec = validate_spec(json.loads(args.spec.read_text()))
    if not args.i_have_gpu_approval:
        parser.error('explicit GPU approval and main-owned guard wrapper required')
    from OSDI_Evaluation.resubmission_replay.switching_compare.contract import load_protocol
    from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot
    spec = load_protocol(args.spec)
    if not torch.cuda.is_available():
        parser.error('CUDA device unavailable')
    snapshot(args.out, extra=[Path(__file__), HERE / 'test_baseline.py', HERE / 'contract.py',
                              HERE / 'test_contract.py', args.spec])
    torch.set_num_threads(1)
    _write(args.out / 'spec.json', spec)
    status = {'role': args.role, 'completed': False, 'source_unchanged': False}
    try:
        (run_reference if args.role == 'reference' else run_baseline)(spec, args.out)
        status['completed'] = True
        return 0
    except BaseException as exc:
        status.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        source = json.loads((args.out / 'source_manifest.json').read_text())['files']
        boundary = [{'file': row['file'], 'original': row['original'],
            'live_sha256': digest(row['original']) if Path(row['original']).is_file() else None}
            for row in source]
        status['source_unchanged'] = all(a['sha256'] == z['live_sha256'] for a, z in zip(source, boundary))
        source_failure = not status['source_unchanged'] and 'error' not in status
        if source_failure:
            status.update(completed=False, error='source changed during acquisition')
        _write(args.out / 'source_boundary.json', {'files': boundary})
        _write(args.out / 'status.json', status)
        seal(args.out)
        if source_failure:
            raise RuntimeError('source changed during acquisition; sealed run is unqualified')


if __name__ == '__main__':
    raise SystemExit(main())
