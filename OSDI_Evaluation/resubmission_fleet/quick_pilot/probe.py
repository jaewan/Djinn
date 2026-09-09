"""Single-pass R9-T GPU diagnostics; no public-service/comparative claim."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fleet_common import MODEL, REVISION, REPO, capture, digest, identity, seal, verify, write_json
from contract_checks import generation_checks, teardown_checks


def read(path):
    return json.loads(Path(path).read_text())


def mark(name, **values):
    from monitor import emit_child_event
    emit_child_event(name, **values)


def memory(torch):
    free, total = torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), free=int(free), total=int(total))


def teardown(out, image_count=80):
    import torch
    torch.set_num_threads(1)
    mark('cuda_context_begin')
    device = torch.ones(1024**2, dtype=torch.uint8, device='cuda')
    torch.cuda.synchronize()
    if image_count not in (1, 80):
        raise ValueError('only the selected one-image control or80-image probe is permitted')
    mark('pinned_allocation_begin', count=image_count, bytes_per_image=469819392)
    images = []
    for index in range(image_count):
        images.append(torch.empty(469819392, dtype=torch.uint8, pin_memory=True))
        images[-1].fill_(index)
        if (index + 1) % 10 == 0:
            mark('pinned_allocation_progress', images=index + 1)
    mark('pinned_allocation_complete')
    checks = dict(count=len(images), bytes=sum(t.numel() for t in images),
                  all_pinned=all(t.is_pinned() for t in images),
                  endpoint_contents=all(int(t[0]) == i and int(t[-1]) == i for i, t in enumerate(images)))
    binding_checks = teardown_checks(checks, image_count)
    before = memory(torch)
    mark('references_release_begin')
    del images, device
    gc.collect()
    torch.cuda.synchronize()
    after = memory(torch)
    mark('references_release_complete', memory=after)
    # Pinned allocator cache/context destruction may occur after this body returns.
    write_json(out / 'result.json', dict(schema='r9t-pinned-teardown/1', checks=checks,
        binding_checks=binding_checks,
        before=before, after=after, interpreter_exit_observed_here=False,
        scope='pinned allocation/reference release diagnostic; not Djinn serving or a teardown root-cause proof'))
    return binding_checks


def projection(out):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    from projection import qwen2_final_position_projection
    from djinn.server.hybrid_executor import run_generation_loop
    from r9s_oracle import reduce_scores
    from r9s_histories import extract_reference
    torch.set_num_threads(1)
    root = REPO / 'artifacts/resubmission/20260908_r9s'
    native = root / 'native_workload_8192_v2'
    oracle = root / 'fp32_native_workload_8192_v2'
    for path in (native, oracle):
        verify(path)
    reference, scores = read(native / 'reference.json'), read(oracle / 'scores.json')
    histories = extract_reference(reference['fixture'], reference)
    qualified = reduce_scores(histories, scores)
    if not qualified['qualified']:
        raise ValueError('frozen independent numerical source no longer qualifies')
    book = {(r['prefix_sha256'], r['target_id']): r for r in scores['rows']}
    selected = [reference['fixture']['rows'][i] for i in (0, 78)]
    write_json(out / 'input.json', dict(cases=selected, order=['ordinary,candidate', 'candidate,ordinary'],
        model=MODEL, revision=REVISION, native_manifest=digest(native / 'manifest.json'),
        oracle_manifest=digest(oracle / 'manifest.json'), numerical_limit_nats=.05,
        scope='known-case diagnostic; one run per configuration/case, no replication'))
    mark('model_load_begin')
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval().cuda()
    mark('model_load_complete')
    write_json(out / 'environment.json', dict(torch=torch.__version__, transformers=transformers.__version__,
        dtype=str(next(model.parameters()).dtype), attention=model.config._attn_implementation,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
        device=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(0).total_memory))
    with torch.inference_mode():
        warm = run_generation_loop(model, {'input_ids': torch.tensor([[100] * 32], device='cuda')},
                                   {'max_new_tokens': 2, 'stop_on_eos': False})
        del warm
        torch.cuda.synchronize()
        gc.collect()
        results = []
        for ci, case in enumerate(selected):
            arm_rows = {}
            for enabled in ((False, True) if ci == 0 else (True, False)):
                arm = 'candidate' if enabled else 'ordinary'
                kv, full, suffix, visits = None, list(case['prompt_ids']), list(case['prompt_ids']), []
                for visit in range(2):
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
                    steps = []
                    def observe(_module, _args, output):
                        # Same observer/copies in both arms; charged to execution.
                        steps.append(output.logits[:, -1:, :].detach().clone())
                    hook = model.register_forward_hook(observe)
                    inputs = {'input_ids': torch.tensor([suffix], device='cuda'), 'past_key_values': kv}
                    params = {'max_new_tokens': 2, 'stop_on_eos': False, 'do_sample': False}
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = memory(torch)
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    mark('visit_begin', case=case['id'], arm=arm, visit=visit)
                    try:
                        with qwen2_final_position_projection(model, params, enabled=enabled) as scoped:
                            start = time.monotonic()
                            begin.record()
                            result = scoped.run(inputs)
                            end.record()
                            end.synchronize()
                            wall = time.monotonic() - start
                            elapsed = begin.elapsed_time(end)
                            after = memory(torch)
                            stats = scoped.stats.as_dict()
                    finally:
                        hook.remove()
                    del scoped
                    mark('visit_end', case=case['id'], arm=arm, visit=visit)
                    ids = result['generated_ids'][0].cpu().tolist()
                    pending = result['pending_suffix'][0].cpu().tolist()
                    kv = result['past_key_values']
                    coverage = int(kv[0][0].shape[-2])
                    vectors = [t.cpu() for t in steps]
                    final_logits = result['logits'].cpu()
                    expected = next(r for r in reference['rows'] if (r['id'], r['visit']) == (case['id'], visit))
                    independent_vector = torch.load(native / f'{case["id"]}-v{visit}-cached-logits.pt',
                                                     weights_only=True, map_location='cpu')
                    numeric = []
                    for step, token in enumerate(ids):
                        prefix = identity(full + ids[:step])
                        witness = book.get((prefix, token))
                        numeric.append(dict(step=step, prefix_sha256=prefix, chosen=token,
                            reference_available=witness is not None,
                            regret_nats=None if witness is None else witness['max_logit'] - witness['selected_logit']))
                    row = dict(arm=arm, visit=visit, full_prompt_ids=full, generated_ids=ids,
                        pending_suffix=pending, cached_generated_tokens=result['cached_generated_tokens'],
                        cache_length=coverage, expected_cache_length=len(full) + 1,
                        stop_reason=result['stop_reason'], returned_shape=list(final_logits.shape),
                        wall_s=wall, cuda_event_ms=elapsed, before=before, after=after,
                        transient_peak_bytes=after['peak_allocated'] - before['allocated'],
                        projection=stats, numerical=numeric,
                        finite=all(bool(torch.isfinite(t).all()) for t in vectors) and bool(torch.isfinite(final_logits).all()))
                    row.update(native_ids_equal=ids == expected['generated_ids'],
                               native_prompt_equal=full == expected['prompt_ids'],
                               native_final_vector_exact=torch.equal(final_logits.flatten(), independent_vector.flatten()),
                               step_vector_contract=len(vectors) == 2 and all(list(t.shape) == [1, 1, 152064] for t in vectors),
                               projection_exercised=(not enabled or all(stats[k] == v for k, v in {
                                   'head_calls': 2, 'final_projection_calls': 1, 'full_projection_calls': 1,
                                   'projected_positions': 2, 'input_positions': len(suffix) + 1}.items())))
                    row['generation_contract_checks'] = generation_checks(row, vectors, final_logits)
                    name = f'{case["id"]}-{arm}-v{visit}.pt'
                    torch.save(dict(steps=vectors, final=final_logits), out / name)
                    row.update(tensors=name, tensors_sha256=digest(out / name))
                    visits.append(row)
                    write_json(out / f'{case["id"]}-{arm}-v{visit}.json', row)
                    full = full + ids + case['tool_ids']
                    suffix = pending + case['tool_ids']
                    del result, inputs, steps, vectors, final_logits
                arm_rows[arm] = visits
                del kv
                gc.collect()
                torch.cuda.synchronize()
            comparisons = []
            for visit in range(2):
                a, b = [arm_rows[arm][visit] for arm in ('ordinary', 'candidate')]
                left, right = [torch.load(out / row['tensors'], weights_only=True, map_location='cpu') for row in (a, b)]
                comparisons.append(dict(visit=visit, ids_equal=a['generated_ids'] == b['generated_ids'],
                    prefixes_equal=a['full_prompt_ids'] == b['full_prompt_ids'],
                    all_step_vectors_exact=all(torch.equal(x, y) for x, y in zip(left['steps'], right['steps'], strict=True)),
                    step_max_abs_deltas=[float((x-y).abs().max()) for x,y in zip(left['steps'],right['steps'],strict=True)],
                    final_vector_exact=torch.equal(left['final'],right['final']),
                    returned_shapes_equal=a['returned_shape']==b['returned_shape']))
            results.append(dict(case=case['id'], arms=arm_rows, comparisons=comparisons))
        before_reuse = memory(torch)
        if before_reuse['free'] < 1024**3 + int(2.5 * 1024**3):
            raise RuntimeError('physical reuse probe lacks its unchanged2.5GiB safety margin')
        mark('physical_reuse_begin', bytes=1024**3)
        reusable = torch.empty(1024**3, dtype=torch.uint8, device='cuda')
        reusable.fill_(137)
        torch.cuda.synchronize()
        reuse_correct = int(reusable[0]) == 137 and int(reusable[-1]) == 137
        during_reuse = memory(torch)
        del reusable
        gc.collect()
        torch.cuda.synchronize()
        mark('physical_reuse_end')
        checks = dict(all_boundary_lengths=all(v['cache_length']==v['expected_cache_length'] for c in results for a in c['arms'].values() for v in a),
            all_generation_contracts=all(all(v['generation_contract_checks'].values())
                for c in results for a in c['arms'].values() for v in a),
            all_vectors_finite=all(v['finite'] for c in results for a in c['arms'].values() for v in a),
            all_step_observations_and_projection_counts=all(v['step_vector_contract'] and v['projection_exercised'] for c in results for a in c['arms'].values() for v in a),
            all_delivered_outputs_match_independent_native=all(v['native_ids_equal'] and v['native_prompt_equal'] and v['native_final_vector_exact']
                for c in results for a in c['arms'].values() for v in a),
            exact_projection=all(all(r[k] for k in ('ids_equal','prefixes_equal','all_step_vectors_exact','final_vector_exact','returned_shapes_equal')) for c in results for r in c['comparisons']),
            all_tokens_have_qualified_scores=all(n['reference_available'] and n['regret_nats']<=.05 for c in results for a in c['arms'].values() for v in a for n in v['numerical']),
            one_gib_followup_allocation=reuse_correct)
        write_json(out / 'result.json', dict(schema='r9t-projection-pilot/1', checks=checks, cases=results,
            reuse_before=before_reuse, reuse_during=during_reuse, reuse_after=memory(torch),
            scope='two selected cases, single pass; not public service, scheduling, application quality, capacity or comparative novelty'))
    del model
    gc.collect()
    mark('model_references_released')
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('teardown', 'projection'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--teardown-images', type=int, choices=(1, 80), default=80)
    args = parser.parse_args()
    qwen_source = Path(sys.prefix) / 'lib/python3.11/site-packages/transformers/models/qwen2/modeling_qwen2.py'
    out = capture(args.out.resolve(), extra=[*HERE.glob('*.py'), *HERE.glob('*.md'), qwen_source])
    try:
        mark('worker_body_begin', kind=args.kind)
        checks = teardown(out, args.teardown_images) if args.kind == 'teardown' else projection(out)
        mark('worker_body_complete', kind=args.kind)
        # Internal first-step vectors are observed, not part of the delivered
        # full final-vector contract. Their differences alone do not reject.
        binding = {k:v for k,v in checks.items() if k != 'exact_projection'}
        return 0 if binding and all(v is True for v in binding.values()) else 2
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        mark('worker_body_failed', error=repr(exc))
        raise
    finally:
        seal(out)
        mark('worker_capture_sealed')


if __name__ == '__main__':
    raise SystemExit(main())
