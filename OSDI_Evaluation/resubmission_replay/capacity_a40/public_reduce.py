"""Independent final-logit and physical-placement gates, no performance verdict."""
import argparse
import json
from pathlib import Path


def numerical_checks(public, native_ids, native_logits, tokens):
    import torch
    ids = public.get('generated_ids')
    valid_ids = isinstance(ids, list) and len(ids) == tokens and all(type(x) is int for x in ids)
    raw = public.get('logits_last')
    valid_raw = isinstance(raw, list) and len(raw) == native_logits.numel() and all(type(x) in (int, float) for x in raw)
    actual = torch.tensor(raw, dtype=torch.float32) if valid_raw else torch.empty(0)
    finite = valid_raw and bool(torch.isfinite(actual).all())
    return dict(schema=public.get('schema') == 'capacity-public-final-logits/1',
        ids_valid=valid_ids, ids_equal=valid_ids and ids == native_ids,
        full_finite_logits=finite,
        logits_equal=finite and torch.equal(actual, native_logits.float()),
        final_greedy=finite and valid_ids and int(actual.argmax()) == ids[-1],
        count=type(public.get('generated_token_count')) is int and public['generated_token_count'] == tokens,
        requested=public.get('requested') == tokens,
        boundary=public.get('cached_generated_tokens') == tokens-1 and valid_ids and public.get('pending_suffix') == ids[-1:],
        stop=public.get('stop_reason') == 'max_new_tokens',
        contract=public.get('contract_present') is True,
        close=public.get('session_closed') is True,
        shape=public.get('logits_shape') == [1, 1, native_logits.numel()] if tokens > 1 else
              public.get('logits_shape') == [1, 48, native_logits.numel()])


def compare(public, native, public_guard, native_guard):
    import torch
    def read(p, n): return json.loads((p/n).read_text())
    p, n = read(public,'result.json'), read(native,'result.json')
    ps, ns = read(public,'scope.json'), read(native,'scope.json')
    logits = torch.load(native/'raw_logits.pt', map_location='cpu', weights_only=True)
    tokens = ps['tokens']
    if type(tokens) is not int or not 1 <= tokens <= ns['tokens'] or logits.shape[0] != ns['tokens']:
        raise ValueError('invalid public prefix or native history')
    checks = numerical_checks(p,n['generated_ids'][:tokens],logits[tokens-1],tokens)
    for label, root in [('public',public_guard),('native',native_guard)]:
        g = read(root,'guard.json')
        checks[label+'_guard'] = g['status'] == 'PASS' and not g['owned_gpu_remaining']
    checks['native_finite'] = bool(torch.isfinite(logits).all())
    checks['native_greedy'] = logits.argmax(-1).tolist() == n['generated_ids']
    checks['same_identity'] = all(ps[k] == ns[k] for k in ['model','revision','torch','transformers'])
    checks['native_eos_disabled'] = n.get('eos_disabled') is True
    checks['same_checkpoint'] = read(public,'checkpoint.json') == read(native,'checkpoint.json')
    checks['same_inputs'] = read(public,'inputs.json') == read(native,'inputs.json')
    identity = read(public,'client_identity.json')
    checks['ghost_client'] = identity['ghost'] is True
    checks['revision_resolved'] = identity['resolved_revision'] == ps['revision']
    observations = read(public,'worker_observations.json')
    checks['one_model'] = len(observations) == 1
    obs = observations[0] if len(observations) == 1 else {}
    blocks = obs.get('physical_blocks',[])
    checks['resident_and_streamed'] = bool(blocks) and any(b['resident'] for b in blocks) and any(not b['resident'] for b in blocks)
    checks['pinned_streamed'] = bool(blocks) and all(b['pinned'] for b in blocks if not b['resident'])
    checks['worker_fp16'] = obs.get('param_dtypes') == ['torch.float16']
    checks['actual_ring'] = obs.get('ring_capacity_bytes') == int(ps['ring_gib']*2**30)
    return dict(schema='capacity-public-native-comparison/2', checks=checks,
        public_tokens=tokens, native_tokens=ns['tokens'], prefix_only=tokens < ns['tokens'],
        status='QUALIFIED' if all(checks.values()) else 'NOT_ESTABLISHED',
        publication_performance=False, independent_decode_implementations=True)




# ---------------------------------------------------------------------------
# Version 3: source-, guard- and geometry-bound acceptance.
#
# Version 2 above is retained verbatim so its recorded verdicts stay
# reproducible. It accepted a capture whose entire physical inventory had been
# replaced, in memory, by two invented one-byte blocks: it asked whether SOME
# block was resident and SOME streamed block was pinned, never how many blocks
# there should be, how many bytes they should cover, or whether the manifest it
# carried described the bytes it shipped. Numerical agreement is unaffected by
# that substitution, which is exactly why placement needs its own evidence.
#
# UNKNOWN is not PASS. Obligations a capture cannot answer are listed in
# `unknown` and prevent QUALIFIED, rather than being inferred from agreement
# elsewhere. Older captures therefore do not retroactively qualify under /3.
# ---------------------------------------------------------------------------

ELEMENT_BYTES_FP16 = 2


def _validate_manifest(capture):
    """Do the shipped source bytes hash to what the manifest claims?

    The manifest was written at acquisition and never checked afterwards, so it
    documented the source rather than binding it. A hash is an integrity check
    only when something actually recomputes it.
    """
    import hashlib
    manifest_path, root = capture/'source_manifest.json', capture/'executed_source'
    if not manifest_path.exists() or not root.is_dir():
        return None, 'no source manifest or executed_source tree'
    manifest = json.loads(manifest_path.read_text())
    if not manifest:
        return False, 'empty source manifest'
    shipped = {str(p.relative_to(root)) for p in root.rglob('*.py')}
    missing = sorted(set(manifest) - shipped)
    extra = sorted(shipped - set(manifest))
    if missing or extra:
        return False, f'manifest/tree mismatch: {len(missing)} missing, {len(extra)} extra'
    for rel, digest in manifest.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest() != digest:
            return False, f'source byte mismatch for {rel}'
    return True, f'{len(manifest)} source files rehashed'


def _checkpoint_inventory(capture, snapshot):
    """Per-tensor geometry, and whether it was independently established.

    Returns (inventory, verified). A capture ships its own
    `checkpoint_inventory.json`, and trusting that file makes the whole
    "independent geometry" gate circular: an invented four-byte inventory with
    matching worker metadata passed every check. When the snapshot is available
    the headers are re-read and the recorded file must MATCH them; when it is
    not, the geometry is unverified and the checks that depend on it cannot
    qualify.
    """
    recorded = capture/'checkpoint_inventory.json'
    stored = json.loads(recorded.read_text()) if recorded.exists() else None
    if snapshot is None:
        return stored, False
    from OSDI_Evaluation.resubmission_replay.capacity_a40.checkpoint import verify, inventory
    # Rehash before trusting the blob this geometry is read out of.
    verify(snapshot, capture/'checkpoint.json')
    fresh = inventory(snapshot)
    if stored is not None and stored != fresh:
        return fresh, False
    return fresh, True


def _persistent_names(capture, snapshot):
    """Tensor names the RUNTIME is expected to expose, from the architecture.

    A checkpoint is not a state_dict. Llama-2-70B ships 803 tensors and
    Transformers 4.44.2 exposes 723: the 80 `rotary_emb.inv_freq` buffers are
    nonpersistent. Comparing block coverage against the raw checkpoint count
    therefore REJECTS a correct 70B capture on three separate checks -- an
    acceptance defect no amount of host memory could fix, and one that stayed
    invisible on TinyLlama, whose checkpoint has no nonpersistent buffers.

    Derived by constructing the architecture on the meta device, so it costs no
    weights and does not come from the runtime whose claims are being checked.
    Returns None when it cannot be established.
    """
    if snapshot is None:
        return None
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        with torch.device('meta'):
            model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
        # Nonpersistent buffers are the only legitimate reason for a checkpoint
        # tensor to be absent from the runtime state. Returning just the state
        # names would silently drop ANY unmatched name, including a weight the
        # loader genuinely failed to place -- which weakens the gate in exactly
        # the way it was strengthened to prevent.
        return dict(persistent=set(model.state_dict()),
                    nonpersistent=set(dict(model.named_buffers())) - set(model.state_dict()))
    except Exception:
        return None


def declared_host_backing(guard_args, scope):
    """The policy the run was LAUNCHED with, preferring the guard's own record.

    Binding the observation to `scope.json` alone is still circular: the capture
    writes both. The guard is a separate process that records the argv it
    executed, so `--host-backing` there is evidence about the run rather than a
    restatement of it. Scope remains the fallback for captures predating that.
    """
    args = list(guard_args or [])
    for i, value in enumerate(args):
        if value == '--host-backing' and i + 1 < len(args):
            return args[i + 1], 'guard command'
        if value.startswith('--host-backing='):
            return value.split('=', 1)[1], 'guard command'
    fallback = (scope.get('env') or {}).get('DJINN_RING_HOST_BACKING',
                                            scope.get('host_backing'))
    return fallback, ('capture scope' if fallback is not None else None)


def physical_checks(observations, scope, server_source, inventory,
                    persistent=None, geometry_verified=False,
                    declared_policy=None):
    """Structural placement gates, separate from numerical agreement.

    Returns (checks, unknown). Nothing here observes a copy actually happening;
    an inventory is what the worker says it laid out, cross-checked against the
    checkpoint's own geometry. Observed-copy evidence is a separate gate.
    """
    checks, unknown = {}, []
    checks['one_model'] = len(observations) == 1
    obs = observations[0] if len(observations) == 1 else {}
    blocks = obs.get('physical_blocks') or []

    checks['blocks_present'] = bool(blocks)
    checks['blocks_well_formed'] = bool(blocks) and all(
        isinstance(b.get('name'), str) and b['name']
        and type(b.get('bytes')) is int and b['bytes'] >= 0
        and type(b.get('resident')) is bool and type(b.get('pinned')) is bool
        for b in blocks)
    names = [b.get('name') for b in blocks]
    checks['blocks_unique'] = len(names) == len(set(names))
    checks['resident_and_streamed'] = bool(blocks) and any(
        b['resident'] for b in blocks) and any(not b['resident'] for b in blocks)
    # Whether a streamed block should carry its own pinned host copy is exactly
    # what the host-backing policy decides, so this cannot be one universal
    # rule. Each policy keeps its own strict obligation.
    observed_policy = (obs.get('streaming_layout') or {}).get('host_backing_policy')
    # The reader used to take the policy from the observation and then check the
    # observation against itself. A capture whose scope and environment declared
    # `bounded` while its observations reported `pinned` qualified 52/52: the
    # declaration was never evidence of anything. Bind them.
    declared = declared_policy
    if declared is None or observed_policy is None:
        unknown.append('host_backing_declared_matches_observed')
    else:
        checks['host_backing_declared_matches_observed'] = declared == observed_policy
    policy = observed_policy or 'pinned'
    streamed_blocks = [b for b in blocks if not b.get('resident')]
    if policy == 'bounded':
        # No per-block pinned copy may exist, and the fixed staging pool that
        # replaces it must itself be pinned and bounded by the slot geometry.
        pool = obs.get('staging_pool')
        checks['pinned_streamed'] = bool(streamed_blocks) and not any(
            b['pinned'] for b in streamed_blocks)
        if not isinstance(pool, list) or not pool:
            unknown.append('bounded_staging_pool')
        else:
            slots = obs.get('ring_slots') or []
            slot_capacity = max((s.get('capacity_bytes') or 0) for s in slots or [{}])
            # The invariant is that staging is a function of RING GEOMETRY, not
            # of model size: no buffer exceeds one slot, and the pool as a whole
            # does not exceed the ring's own staging area. Comparing against the
            # streamed payload instead would be unsatisfiable for a model with a
            # single streamed block, and redundant for every larger one.
            checks['bounded_staging_pool'] = bool(slots) and (
                all(x.get('pinned') is True for x in pool)
                and all(0 < (x.get('bytes') or 0) <= slot_capacity for x in pool)
                and sum(x['bytes'] for x in pool) <= len(slots) * slot_capacity)
    else:
        checks['pinned_streamed'] = bool(blocks) and all(
            b['pinned'] for b in streamed_blocks)
    checks['worker_fp16'] = obs.get('param_dtypes') == ['torch.float16']
    checks['ring_allocs_fp16'] = obs.get('ring_alloc_dtypes') == ['torch.float16']
    checks['actual_ring'] = obs.get('ring_capacity_bytes') == int(scope['ring_gib']*2**30)
    # Binds the element width used below to the source that was executed.
    checks['declared_fp16_registration'] = 'registration_dtype="float16"' in server_source

    # The expectation is the checkpoint's geometry restricted to what the
    # runtime actually exposes, and only when the geometry itself was
    # re-derived from the checkpoint rather than read out of the capture.
    if inventory is None or not geometry_verified or persistent is None:
        unknown += ['inventory_total_bytes', 'inventory_alloc_count',
                    'block_param_coverage', 'block_sizes_match_checkpoint',
                    'slots_fit_largest_block', 'slots_disjoint_from_resident',
                    'checkpoint_omissions_are_nonpersistent']
    else:
        names = persistent['persistent']
        excluded = sorted(set(inventory) - names)
        # Every omission must be explained by a nonpersistent buffer.
        checks['checkpoint_omissions_are_nonpersistent'] = all(
            n in persistent['nonpersistent'] for n in excluded)
        expected = {n: v['numel'] * ELEMENT_BYTES_FP16
                    for n, v in inventory.items() if n in names}
        expected_bytes = sum(expected.values())
        observed_bytes = sum(b['bytes'] for b in blocks if type(b.get('bytes')) is int)
        checks['inventory_total_bytes'] = checks['blocks_well_formed'] and observed_bytes == expected_bytes
        allocs = (obs.get('ring_resident_allocs'), obs.get('ring_streamed_allocs'))
        checks['inventory_alloc_count'] = (
            all(type(x) is int and x >= 0 for x in allocs)
            and sum(allocs) == len(expected))
        covered = [n for b in blocks for n in (b.get('param_names') or [])]
        if not covered:
            unknown += ['block_param_coverage', 'block_sizes_match_checkpoint']
        else:
            checks['block_param_coverage'] = (
                len(covered) == len(set(covered)) and set(covered) == set(expected))
            # PER BLOCK, not just in total. A matching sum says nothing about
            # where the bytes are: moving payload between blocks while keeping
            # the total, and keeping the resident/streamed split intact, passed
            # every aggregate check.
            checks['block_sizes_match_checkpoint'] = all(
                b.get('bytes') == sum(expected.get(n, -1)
                                      for n in (b.get('param_names') or []))
                for b in blocks)

        # A slot must be able to hold the block it stages. One-byte slots
        # satisfied "inside the ring and non-overlapping" and were accepted.
        streamed_sizes = [b['bytes'] for b in blocks if not b.get('resident')]
        slots = obs.get('ring_slots') or []
        if not slots or not streamed_sizes:
            unknown.append('slots_fit_largest_block')
        else:
            checks['slots_fit_largest_block'] = all(
                (s.get('capacity_bytes') or 0) >= max(streamed_sizes) for s in slots)

        # Staging must not be placed on top of resident weights. Containment
        # within the ring and slot-to-slot disjointness were checked; the
        # resident region was not, so a layout that stages into live weights
        # satisfied every address check.
        layout = obs.get('streaming_layout') or {}
        start = obs.get('buffer_start_offset')
        footprint = layout.get('resident_footprint_bytes')
        if type(start) is not int or type(footprint) is not int:
            unknown.append('slots_disjoint_from_resident')
        else:
            resident_end = start + footprint
            checks['slots_disjoint_from_resident'] = all(
                (s.get('offset') or 0) >= resident_end
                or (s.get('offset') or 0) + (s.get('capacity_bytes') or 0) <= start
                for s in slots)

    layout = obs.get('streaming_layout')
    if isinstance(layout, dict) and 'host_backing_policy' in layout:
        policy = layout['host_backing_policy']
        checks['host_backing_declared'] = policy in ('pinned', 'bounded')
        streamed = sum(b['bytes'] for b in blocks if not b.get('resident'))
        if policy == 'bounded':
            # Bounded must not have pinned a per-block copy of the model; its
            # host payload is the checkpoint's own slices.
            checks['host_backing_consistent'] = (
                layout.get('pinned_host_bytes') == 0
                and layout.get('host_source_bytes') == streamed)
        else:
            checks['host_backing_consistent'] = (
                layout.get('pinned_host_bytes') == streamed
                and layout.get('host_source_bytes') == 0)
    else:
        unknown.append('host_backing_declared')

    if not isinstance(layout, dict):
        unknown += ['layout_partition', 'slot_geometry']
    else:
        resident = sum(b['bytes'] for b in blocks if b.get('resident'))
        streamed = sum(b['bytes'] for b in blocks if not b.get('resident'))
        checks['layout_partition'] = (
            layout.get('resident_weight_bytes') == resident
            and layout.get('streamed_weight_bytes_per_pass') == streamed)
        slots = obs.get('ring_slots')
        capacity = obs.get('ring_capacity_bytes')
        if not isinstance(slots, list) or not slots or type(capacity) is not int:
            unknown.append('slot_geometry')
        else:
            spans = sorted((s.get('offset'), s.get('capacity_bytes')) for s in slots)
            ok = all(type(o) is int and type(c) is int and o >= 0 and c > 0
                     and o + c <= capacity for o, c in spans)
            for (o1, c1), (o2, _) in zip(spans, spans[1:]):
                ok = ok and o1 + c1 <= o2
            checks['slot_geometry'] = bool(ok) and len(slots) == layout.get('allocated_slots')
    return checks, unknown


def guard_checks(capture, guard_root, role):
    """Bind one guard report to the capture and role it actually launched."""
    checks, unknown = {}, []
    g = json.loads((guard_root/'guard.json').read_text())
    checks[role+'_guard_pass'] = g.get('status') == 'PASS' and not g.get('owned_gpu_remaining')
    if g.get('schema') != 'a40-capacity-guard/2':
        # A v1 guard report carries no role, command or teardown observation,
        # so a guard from another arm could be presented for this one.
        unknown += [role+'_guard_role', role+'_guard_binds_capture', role+'_guard_teardown']
        return checks, unknown, g
    checks[role+'_guard_role'] = g.get('runner') == role
    out = g.get('capture_out')
    # Captures get archived and re-reduced from a different root (the preserved
    # native reference lives in another checkout), so an absolute-path identity
    # would fail on a correctly relocated tree. Stay strict wherever the
    # recorded path still resolves -- that is the case a swapped guard is in,
    # because the capture it really belongs to is still sitting there -- and
    # fall back to the acquisition-chosen directory name only when the original
    # location is genuinely gone.
    if out is None:
        checks[role+'_guard_binds_capture'] = False
    elif Path(out).exists():
        checks[role+'_guard_binds_capture'] = Path(out).resolve() == capture.resolve()
    else:
        checks[role+'_guard_binds_capture'] = Path(out).name == capture.resolve().name
    teardown = g.get('teardown') or {}
    checks[role+'_guard_teardown'] = (
        teardown.get('cleared') is True and teardown.get('monitor_error') is None)
    return checks, unknown, g


def native_source_checks(capture, guard_root, report):
    """Bind the native oracle to its captured runner and recorded helpers.

    The guard's source inventory is the authority for its shipped tree. This
    checks that inventory's bytes and the runner identity shared with the native
    scope; it does not invent missing source or certify a prospective work order.
    """
    import hashlib
    checks, unknown = {}, []
    scope = json.loads((capture/'scope.json').read_text())
    declared, launched = scope.get('source_sha256'), report.get('runner_sha256')
    if declared is None or launched is None:
        unknown.append('native_guard_runner_hash')
    else:
        checks['native_guard_runner_hash'] = declared == launched
    manifest = report.get('source_hashes')
    root = guard_root/'executed_source'
    if (not isinstance(manifest, dict)
            or not {'run.py', 'checkpoint.py'} <= set(manifest)
            or any(not isinstance(name, str) or Path(name).name != name
                   or Path(name).suffix not in {'.py', '.md'} for name in manifest)
            or any(not (root/name).is_file() for name in manifest)):
        unknown.append('native_source_validated')
    else:
        checks['native_source_validated'] = (
            all(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
                for name, digest in manifest.items())
            and manifest['run.py'] == launched == declared)
    return checks, unknown


def paired_host_policy_checks(reports):
    """Compare the reported effective host limit, without approving a budget.

    Both raw RSS and committed-memory diagnostics remain representable. Equal
    alternative policies establish consistency only; choosing an allowed policy
    prospectively and binding its complete deadline/resource contract is separate.
    """
    checks, unknown, policies = {}, [], {}
    fields = {'raw-rss': 'rss_limit_bytes', 'committed': 'committed_limit_bytes'}
    for role, report in reports.items():
        mode = report.get('limit_mode')
        field = fields.get(mode) if isinstance(mode, str) else None
        budget = report.get(field) if field else None
        policies[role] = dict(limit_mode=mode, effective_limit_field=field,
                              effective_limit_bytes=budget,
                              rss_limit_bytes=report.get('rss_limit_bytes'),
                              committed_limit_bytes=report.get('committed_limit_bytes'))
        name = role + '_host_limit_declared'
        if mode is None or (field is not None and budget is None):
            unknown.append(name)
        else:
            checks[name] = field is not None and type(budget) is int and budget > 0
    if unknown:
        unknown.append('paired_host_limit')
    else:
        public, native = policies['public'], policies['native']
        checks['paired_host_limit'] = all(checks.values()) and all(
            public[key] == native[key] for key in ('limit_mode', 'effective_limit_bytes'))
    return checks, unknown, policies


def compare_v3(public, native, public_guard, native_guard, snapshot=None, *, alias_permission=None):
    import torch
    def read(p, n): return json.loads((p/n).read_text())
    p, n = read(public,'result.json'), read(native,'result.json')
    ps, ns = read(public,'scope.json'), read(native,'scope.json')
    logits = torch.load(native/'raw_logits.pt', map_location='cpu', weights_only=True)
    tokens = ps['tokens']
    if type(tokens) is not int or not 1 <= tokens <= ns['tokens'] or logits.shape[0] != ns['tokens']:
        raise ValueError('invalid public prefix or native history')

    numerical = numerical_checks(p, n['generated_ids'][:tokens], logits[tokens-1], tokens)
    numerical['native_finite'] = bool(torch.isfinite(logits).all())
    numerical['native_greedy'] = logits.argmax(-1).tolist() == n['generated_ids']
    # A second pass through the same placement, in a fresh session. One correct
    # token cycle leaves slot reuse and repeated cache lookup unexercised.
    repeat_path = public/'result_repeat.json'
    if not repeat_path.exists():
        unknown_repeat = True
    else:
        unknown_repeat = False
        repeat = json.loads(repeat_path.read_text())
        numerical['repeat_pass_agrees'] = (
            repeat.get('generated_ids') == p.get('generated_ids')
            and repeat.get('logits_last') == p.get('logits_last')
            and repeat.get('session_closed') is True)
        numerical.update({
            'repeat_' + name: passed for name, passed in numerical_checks(
                repeat, n['generated_ids'][:tokens], logits[tokens-1], tokens).items()})

    identity = read(public,'client_identity.json')
    source = {
        'same_identity': all(ps[k] == ns[k] for k in ['model','revision','torch','transformers']),
        'native_eos_disabled': n.get('eos_disabled') is True,
        'same_checkpoint': read(public,'checkpoint.json') == read(native,'checkpoint.json'),
        'same_inputs': read(public,'inputs.json') == read(native,'inputs.json'),
        'ghost_client': identity['ghost'] is True,
        'revision_resolved': identity['resolved_revision'] == ps['revision'],
    }
    unknown = ['repeat_pass_agrees'] if unknown_repeat else []
    validated, manifest_note = _validate_manifest(public)
    if validated is None:
        unknown.append('source_manifest_validated')
    else:
        source['source_manifest_validated'] = validated
    manifest = {}
    if (public/'source_manifest.json').exists():
        manifest = json.loads((public/'source_manifest.json').read_text())
    source['manifest_covers_runtime'] = any(
        k.startswith('djinn/') for k in manifest) and any(
        k.endswith('public_qualification.py') for k in manifest)

    guards, reports = {}, {}
    for role, root, capture in [('public', public_guard, public), ('native', native_guard, native)]:
        gc, gu, report = guard_checks(capture, root, role)
        reports[role] = report
        guards.update(gc); unknown += gu
        if role == 'public':
            entry = next((v for k, v in manifest.items()
                          if k.endswith('public_qualification.py')), None)
            if entry is None or report.get('runner_sha256') is None:
                unknown.append('public_guard_runner_hash')
            else:
                guards['public_guard_runner_hash'] = entry == report['runner_sha256']
        if role == 'native':
            sc, su = native_source_checks(capture, root, report)
            source.update(sc); unknown += su
    hc, hu, resource_policies = paired_host_policy_checks(reports)
    guards.update(hc); unknown += hu

    server_source = ''
    if (public/'server_executed.py').exists():
        server_source = (public/'server_executed.py').read_text()
    inventory, geometry_verified = _checkpoint_inventory(public, snapshot)
    if alias_permission is not None and inventory is not None:
        inventory = dict(inventory)
        for name, canonical in alias_permission['checkpoint_derived_names'].items():
            inventory[name] = dict(inventory[canonical])
    persistent = _persistent_names(public, snapshot)
    declared_policy, policy_source = declared_host_backing(
        json.loads((public_guard/'guard.json').read_text()).get('args'), ps)
    physical, punknown = physical_checks(
        read(public,'worker_observations.json'), ps, server_source, inventory,
        persistent=persistent, geometry_verified=geometry_verified,
        declared_policy=declared_policy)
    unknown += punknown

    checks = {**numerical, **source, **guards, **physical}
    return dict(schema='capacity-public-native-comparison/3', checks=checks,
        unknown=sorted(set(unknown)),
        checkpoint_geometry=('verified against the checkpoint' if geometry_verified
                             else ('recorded but UNVERIFIED' if inventory is not None
                                   else 'unavailable')),
        runtime_persistent_tensors=(None if persistent is None
                                    else len(persistent['persistent'])),
        host_backing_declared_by=policy_source,
        source_manifest=manifest_note,
        resource_policies=resource_policies,
        resource_contract=dict(paired_reported_limits_only=True,
                               prospective_work_order_verified=False,
                               requested_guard_deadline_verified=False),
        limitations=[
            'Matching reported host limits establish paired consistency, not prospective work-order approval.',
            'The requested guard deadline and cross-component host reservations are not qualified.'],
        public_tokens=tokens, native_tokens=ns['tokens'], prefix_only=tokens < ns['tokens'],
        status='QUALIFIED' if all(checks.values()) and not unknown else 'NOT_ESTABLISHED',
        prospective_qualification=False,
        publication_performance=False,
        independent_decode_implementations=(
            source.get('native_guard_runner_hash') is True
            and source.get('native_source_validated') is True
            and source.get('source_manifest_validated') is True
            and source.get('manifest_covers_runtime') is True
            and guards.get('public_guard_runner_hash') is True))


def compare_v4(public, native, public_guard, native_guard, snapshot=None, *,
               alias_permission=None, checkpoint_expected=None, permitted_alias_groups=()):
    """Preserve /3 and add checkpoint-bound observations at actual block use."""
    import hashlib
    from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import (
        RECEIPT_FILES, checkpoint_tensor_digests, physical_use_checks)
    result = compare_v3(public, native, public_guard, native_guard, snapshot=snapshot,
                        alias_permission=alias_permission)
    result['schema'] = 'capacity-public-native-comparison/4'
    checks = result['checks']
    required = [public/name for name in RECEIPT_FILES] + [public/'acquisition_receipt.json']
    if not all(p.is_file() for p in required) or snapshot is None:
        result['unknown'].append('physical_use_source_receipt')
    else:
        receipt = json.loads((public/'acquisition_receipt.json').read_text())
        files = receipt.get('files', {})
        checks['acquisition_receipt'] = (
            receipt.get('schema') == 'capacity-acquisition-receipt/1'
            and set(files) == set(RECEIPT_FILES)
            and all(files.get(name) == hashlib.sha256((public/name).read_bytes()).hexdigest()
                    for name in RECEIPT_FILES))
        expected = checkpoint_tensor_digests(snapshot) if checkpoint_expected is None else checkpoint_expected
        checks['use_independent_source'] = expected == json.loads((public/'physical_expected.json').read_text())
        events = [json.loads(line) for line in (public/'physical_use.jsonl').read_text().splitlines()]
        observations = json.loads((public/'worker_observations.json').read_text())
        control = json.loads((public/'control_result.json').read_text())
        applied = json.loads((public/'physical_control.applied.json').read_text())
        checks.update(physical_use_checks(events, expected, observations[0], result['public_tokens'],
                                         applied=applied, permitted_alias_groups=permitted_alias_groups))
        checks['use_control_endpoint'] = ('error' in control
            and 'E0_PHYSICAL_SOURCE_MISMATCH' in json.dumps(control)
            and applied.get('checkpoint_modified') is False
            and applied.get('pass_id') == 2 * result['public_tokens'] + 1)
        guard_args = json.loads((public_guard/'guard.json').read_text()).get('args', [])
        checks['use_guard_contract'] = '--physical-use' in guard_args
        manifest = json.loads((public/'source_manifest.json').read_text())
        checks['use_observer_source'] = all(
            'OSDI_Evaluation/resubmission_replay/capacity_a40/' + name in manifest
            for name in ('physical_use.py', 'public_reduce.py'))
    result['reader_identity'] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('public_reduce.py', 'physical_use.py')}
    result['status'] = 'QUALIFIED' if all(checks.values()) and not result['unknown'] else 'NOT_ESTABLISHED'
    return result


def compare_v5(public, native, public_guard, native_guard, *, snapshot=None,
               contract_path=None, contract_sha256=None):
    """Qualify only against the caller's contract frozen before both launches."""
    import hashlib
    from OSDI_Evaluation.resubmission_replay.capacity_a40.acquisition_contract import load, digest
    from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import derive_semantics, qualify
    from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import checkpoint_tensor_digests
    from OSDI_Evaluation.resubmission_replay.capacity_a40.prospective_checks import (
        contract_checks, alias_placement_checks, placement_valid)
    if contract_path is None or contract_sha256 is None or snapshot is None:
        return dict(schema='capacity-public-native-comparison/5', checks={},
                    unknown=['expected_prospective_contract_and_snapshot_required'],
                    status='NOT_ESTABLISHED', prospective_qualification=False, publication_performance=False)
    contract = load(contract_path, contract_sha256)
    scope = json.loads((public/'scope.json').read_text())
    mode = 'physical' if scope.get('physical_use') else ('profile' if scope.get('service_profile') else 'normal')
    expected = checkpoint_tensor_digests(snapshot)
    alias_error = None
    try:
        permission, expected = qualify(derive_semantics(snapshot), expected)
    except (ValueError, TypeError, RuntimeError, OSError, ImportError) as exc:
        permission = None
        alias_error = f'{type(exc).__name__}: {exc}'
    allowed = permission['groups'] if permission is not None and contract['placement']['resident_aliases'] == 'exact' else []
    if mode == 'physical':
        result = compare_v4(public, native, public_guard, native_guard, snapshot=snapshot,
                            alias_permission=permission, checkpoint_expected=expected, permitted_alias_groups=allowed)
    else:
        result = compare_v3(public, native, public_guard, native_guard, snapshot=snapshot, alias_permission=permission)
    result['schema'] = 'capacity-public-native-comparison/5'
    checks, unknown = contract_checks(contract, public, native, public_guard, native_guard, mode=mode)
    result['checks'].update(checks); result['unknown'] += unknown
    if alias_error is not None:
        result['unknown'].append('independent_alias_semantics')
        result['alias_semantics_error'] = alias_error
    for name, value in (('alias_permission.json', permission), ('physical_expected.json', expected)):
        path = public/name
        key = 'independent_' + name.removesuffix('.json')
        if value is None or not path.is_file():
            result['unknown'].append(key)
        else:
            result['checks'][key] = json.loads(path.read_text()) == value
    observations = json.loads((public/'worker_observations.json').read_text())
    if len(observations) == 1:
        observation = observations[0]
        if permission is not None:
            result['checks'].update(alias_placement_checks(observation, permission, expected,
                                                           contract['placement']['resident_aliases']))
        placement = observation.get('placement_identity') or {}
        result['checks']['prospective_placement_identity'] = placement_valid(placement, observation.get('fingerprint'))
        budget = observation.get('host_payload_budget') or {}
        limit = contract['placement']['host_payload_limit_bytes']
        if limit is not None:
            result['checks']['managed_host_payload_budget'] = (
                budget.get('schema') == 'host-payload-budget/1' and budget.get('limit_bytes') == limit
                and type(budget.get('reserved_bytes')) is int
                and type(budget.get('peak_reserved_bytes')) is int
                and 0 <= budget['reserved_bytes'] <= budget['peak_reserved_bytes'] <= limit
                and budget.get('rss_bytes') is None and budget.get('physical_resident_bytes') is None
                and isinstance(budget.get('coverage'), str) and bool(budget['coverage']))
        result['host_payload_coverage'] = budget.get('coverage')
        if mode == 'physical':
            events = [json.loads(line) for line in (public/'physical_use.jsonl').read_text().splitlines()]
            result['checks']['use_placement_incarnation'] = bool(events) and all(
                event.get('placement_identity') == placement for event in events)
    else:
        result['checks']['prospective_placement_identity'] = False
    if mode == 'profile':
        profile_path = public/'service_profile.json'
        result['checks']['profile_artifact_present'] = profile_path.is_file()
        try:
            profile = json.loads(profile_path.read_text())
            profile_valid = (isinstance(profile, dict)
                and profile.get('schema') == 'capacity-service-profile/1'
                and profile.get('status') == 'COMPLETE')
        except (OSError, ValueError):
            profile_valid = False
        result['checks']['profile_artifact_schema'] = profile_valid
    result['contract_sha256'] = digest(contract)
    result['observation_mode'] = mode
    result['physical_use_qualified'] = mode == 'physical'
    result['resource_contract'] = dict(paired_reported_limits_only=False,
        prospective_work_order_verified=all(checks.values()) and not unknown,
        requested_guard_deadline_verified=all(checks.get(role + '_prospective_guard') is True
                                             for role in ('public', 'native')))
    result['limitations'] = [
        'Integrity is checked under the caller-selected expected contract, not whole-chain authenticity.',
        'Sampled resource observations do not prove absence of sub-sample transients.',
        'Managed host-payload reservations cover participating owners and are separate from RSS.',
        'This acquisition does not qualify publication performance.']
    result['reader_identity'] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('public_reduce.py', 'physical_use.py', 'acquisition_contract.py', 'alias_evidence.py', 'prospective_checks.py')}
    result['unknown'] = sorted(set(result['unknown']))
    result['status'] = 'QUALIFIED' if all(result['checks'].values()) and not result['unknown'] else 'NOT_ESTABLISHED'
    result['prospective_qualification'] = result['status'] == 'QUALIFIED'
    result['physical_use_qualified'] = mode == 'physical' and result['status'] == 'QUALIFIED'
    return result


def main(argv=None):
    """Reduce with the CURRENT acceptance boundary.

    This entry point invoked `compare` (version 2) and exited before the /3
    definitions were even reached, so running the module emitted the old
    28-check verdict while the tests -- which import `compare_v3` directly --
    reported the new one. The executable path is what an operator actually runs.
    """
    p = argparse.ArgumentParser()
    for k in ['public','native','public-guard','native-guard','out']:
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--snapshot', type=Path, default=None,
                   help='checkpoint snapshot; without it the geometry gates '
                        'cannot be established and the capture cannot qualify')
    p.add_argument('--contract', type=Path)
    p.add_argument('--contract-sha256')
    p.add_argument('--schema', choices=['2', '3', '4', '5'], default=None,
                   help='5 is prospective and requires a contract; without one default 4 is historical/nonprospective')
    a = p.parse_args(argv)
    a.schema = a.schema or ('5' if a.contract is not None or a.contract_sha256 is not None else '4')
    if (a.contract is not None or a.contract_sha256 is not None) and a.schema != '5':
        p.error('a supplied prospective contract requires schema 5')
    if a.schema == '2':
        # Kept so recorded /2 verdicts stay reproducible. It accepts evidence /3
        # refuses; that is the point of having replaced it.
        result = compare(a.public, a.native, a.public_guard, a.native_guard)
    elif a.schema == '3':
        result = compare_v3(a.public, a.native, a.public_guard, a.native_guard,
                            snapshot=a.snapshot)
    elif a.schema == '4':
        result = compare_v4(a.public, a.native, a.public_guard, a.native_guard,
                            snapshot=a.snapshot)
    else:
        result = compare_v5(a.public, a.native, a.public_guard, a.native_guard,
                            snapshot=a.snapshot, contract_path=a.contract, contract_sha256=a.contract_sha256)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'QUALIFIED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
