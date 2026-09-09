"""R8: source-backed geometry and CPU incumbent-policy controls, not a simulator.

No generated model output or live residency is measured here. Source controls
import the installed incumbent's actual metadata/block-pool implementation.
Run them in that isolated environment with CUDA_VISIBLE_DEVICES empty.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

from native_quality import DATA, QWEN, REPO, prepare, write

DATA_SHA = '9665dd60f106e5cd41d37537edac97bbd26eb7629ad63ca2390b19d4619ba51b'
REFERENCE = REPO / 'artifacts/resubmission/20260906_r7/c2_native_bf16_attempt1/result.json'
CONFIG = Path('/home/anna_yoon/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots') / QWEN[1] / 'config.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_reference_seal():
    root=REFERENCE.parents[1]
    seal=json.loads((root/'MANIFEST.json').read_text())
    expected=seal['files'][str(REFERENCE.relative_to(root))]
    if REFERENCE.stat().st_size!=expected['size'] or digest(REFERENCE)!=expected['sha256']:
        raise ValueError('saved R7 reference differs from its original seal')
    return expected


def common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def kv_bytes_per_token(config, element_bytes=2):
    if config.get('use_sliding_window') or config.get('model_type') != 'qwen2':
        raise ValueError('geometry only qualified for full-attention qwen2')
    hidden = config['hidden_size']; heads = config['num_attention_heads']
    if hidden % heads or element_bytes not in (2, 4):
        raise ValueError('unsupported head/element geometry')
    return 2 * config['num_hidden_layers'] * config['num_key_value_heads'] * (hidden // heads) * element_bytes


def validate_reference(ref, data):
    if ref.get('dataset_sha256') != DATA_SHA or not ref.get('completed'):
        raise ValueError('reference identity/completion mismatch')
    env = ref.get('environment', {})
    if env.get('model') != QWEN[0] or env.get('revision') != QWEN[1] or env.get('dtype') != 'torch.bfloat16':
        raise ValueError('reference model/precision mismatch')
    selected = data[:12]
    if ref.get('selected_ids') != [r['id'] for r in selected]:
        raise ValueError('selected source set changed')
    expected = [(r['id'], i, q, gold) for r in selected for i, (q, gold) in enumerate(
        zip(r['annotation']['dialogue_break'], r['annotation']['exe_ans_list'], strict=True))]
    rows = ref['rows']
    actual = [(r['id'], r['turn'], r['question'], r['gold']) for r in rows]
    if expected != actual:
        raise ValueError('missing, reordered or altered calibration turn')
    for r in rows:
        p, g = r['prompt_ids'], r['generated_ids']
        if not p or not g or r['prompt_tokens'] != len(p):
            raise ValueError('missing output or inconsistent token count')
        if any(type(x) is not int or x < 0 for x in p + g):
            raise ValueError('invalid token IDs')
    return rows


def geometry(rows, config):
    bpt = kv_bytes_per_token(config)
    records = []; previous = {}; transitions = []
    for r in rows:
        cached_ids = r['prompt_ids'] + r['generated_ids'][:-1]
        record = dict(id=r['id'], turn=r['turn'], prompt_tokens=len(r['prompt_ids']),
                      generated_tokens=len(r['generated_ids']), potential_cached_tokens=len(cached_ids),
                      potential_kv_bytes=len(cached_ids) * bpt)
        if r['id'] in previous:
            old = previous[r['id']]
            old_cache = old['prompt_ids'] + old['generated_ids'][:-1]
            common = common_prefix(old_cache, r['prompt_ids'])
            transition = dict(id=r['id'], turn=r['turn'], previous_cached_tokens=len(old_cache),
                              shared_tokens=common, rewritten_cached_tokens=len(old_cache)-common,
                              append_compatible=(common == len(old_cache)), chunk_controls={})
            for chunk in (256, 16):
                # Induced full GPU eviction, all previous complete chunks still
                # on CPU, no other cross-request hits. This is an assumption,
                # not observed LMCache traffic or a lower bound on total cost.
                hit = common // chunk * chunk
                transition['chunk_controls'][str(chunk)] = dict(
                    external_prefix_tokens=hit,
                    extra_prefix_recompute_tokens=common-hit,
                    new_or_changed_prompt_tokens=len(r['prompt_ids'])-common,
                    prefix_h2d_bytes=hit*bpt,
                    djinn_full_h2d_bytes=len(old_cache)*bpt if common == len(old_cache) else None)
            transitions.append(transition)
        previous[r['id']] = r
        records.append(record)
    sizes = [r['potential_kv_bytes'] for r in records]
    return dict(bytes_per_token=bpt, records=records, transitions=transitions,
                potential_kv_bytes=dict(min=min(sizes), median=statistics.median(sizes), max=max(sizes)),
                conversations=len(previous), total_last_visit_kv_bytes=sum(
                    (len(r['prompt_ids'])+len(r['generated_ids'])-1)*bpt for r in previous.values()),
                append_compatible=sum(t['append_compatible'] for t in transitions),
                interturns=len(transitions),
                observed_idle_or_pressure=False, performance_comparison=False)


def source_controls(out=None):
    import torch
    import lmcache.integration.vllm.lmcache_mp_metadata as mod
    from vllm.v1.core.block_pool import BlockPool
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU policy control unexpectedly initialized CUDA')
    sources = {}
    for name, obj in [('lmcache_mp_metadata.py', mod), ('block_pool.py', BlockPool)]:
        path = Path(inspect.getfile(obj)); sources[name] = dict(path=str(path), sha256=digest(path))
        if out is not None:
            (out/'executed_source'/name).write_bytes(path.read_bytes())
    controls = []
    for chunk in (256, 16):
        for computed, external, gpu in ((1535, 0, 0), (1536, 1280, 0),
                                        (1536, 1536, 0), (1536, 1280, 1440)):
            req = SimpleNamespace(request_id='policy', cache_salt=None,
                                  all_token_ids=list(range(computed+1)))
            tracker = mod.LMCacheMPRequestTracker(req)
            tracker.allocated_block_ids = {0:list(range((computed+15)//16))}
            tracker.num_lmcache_hit_tokens = external
            tracker.num_vllm_hit_tokens = gpu
            tracker.num_stored_tokens = external
            tracker.num_scheduled_tokens = computed-max(external, gpu)
            metadata = mod.LMCacheMPRequestMetadata.GetStoreMetadata(tracker, chunk, [16])
            observed = None if metadata is None else [metadata.op.start, metadata.op.end]
            expected_end = computed // chunk * chunk
            expected = [external, expected_end] if expected_end > external else None
            if observed != expected:
                raise AssertionError((chunk,computed,external,gpu,observed,expected))
            duplicate = mod.LMCacheMPRequestMetadata.GetStoreMetadata(tracker, chunk, [16])
            if duplicate is not None:
                raise AssertionError('same computed prefix stored twice')
            controls.append(dict(chunk=chunk, computed=computed, external=external,
                                 gpu_hit=gpu, store_range=observed, duplicate_store=False))
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    free_before = pool.get_num_free_blocks(); blocks = pool.get_new_blocks(3)
    # Exercise the actual cached-block branch, not only unlabelled blocks.
    for i, block in enumerate(blocks):
        pool._insert_block_hash(f'prefix-{i}'.encode(),block,num_tokens=16*(i+1))
    cached_before=[block.block_hash is not None for block in blocks]
    # A reference held for transfer must prevent immediate reuse.
    pool.touch(blocks)
    pool.free_blocks(blocks)
    held = pool.get_num_free_blocks()
    pool.free_blocks(blocks)
    released = pool.get_num_free_blocks()
    if (free_before, held, released) != (7, 4, 7):
        raise AssertionError(('block reference lifecycle', free_before, held, released))
    cached_after_release=[block.block_hash is not None for block in blocks]
    reclaimed=pool.get_new_blocks(7)
    if len(reclaimed)!=7 or any(block.block_hash is not None for block in reclaimed):
        raise AssertionError('cached idle blocks could not be reused by new allocations')
    return dict(sources=sources, metadata_controls=controls,
                block_pool=dict(before=free_before, held_for_transfer=held, after_release=released,
                                cached_before=cached_before,cached_after_release=cached_after_release,
                                reused_by_new_allocation=len(reclaimed)),
                cuda_initialized=torch.cuda.is_initialized(),
                limits='CPU metadata/free-list execution, not GPU copy or scheduler timing')


def source_mutations():
    from unittest.mock import patch
    import lmcache.integration.vllm.lmcache_mp_metadata as mod
    from vllm.v1.core.block_pool import BlockPool
    mutations=[('all_stores_omitted',mod.LMCacheMPRequestMetadata,'GetStoreMetadata',lambda *a:None),
               ('stored_prefix_not_advanced',mod.LMCacheMPRequestTracker,'increase_num_stored_tokens',lambda *a:None),
               ('blocks_never_released',BlockPool,'free_blocks',lambda *a:None)]
    caught=[]
    for name,owner,attribute,replacement in mutations:
        with patch.object(owner,attribute,replacement):
            try:source_controls()
            except AssertionError as exc:caught.append(dict(name=name,detected=str(exc)))
            else:raise AssertionError('undetected policy mutation: '+name)
    return caught


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--source-controls', action='store_true'); a=ap.parse_args()
    result=prepare(a.out)
    try:
        if digest(DATA) != DATA_SHA:
            raise ValueError('dataset changed')
        verify_reference_seal()
        ref=json.loads(REFERENCE.read_text()); data=json.loads(DATA.read_text())
        rows=validate_reference(ref, data)
        result.update(reference=dict(path=str(REFERENCE),sha256=digest(REFERENCE)),
                      dataset_sha256=DATA_SHA, config=dict(path=str(CONFIG),sha256=digest(CONFIG)),
                      geometry=geometry(rows,json.loads(CONFIG.read_text())))
        if a.source_controls:
            result['source_controls']=source_controls(a.out)
            result['source_mutations']=source_mutations()
        result['completed']=True
    except BaseException as exc:
        result.update(completed=False,error=repr(exc));write(a.out,result);raise
    write(a.out,result)
    print(json.dumps({k:v for k,v in result['geometry'].items() if k not in ('records','transitions')},indent=2))


if __name__=='__main__':main()
