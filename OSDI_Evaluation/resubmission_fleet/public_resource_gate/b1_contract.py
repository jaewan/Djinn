"""Prospective, fixed B1 useful-work comparison; no GPU imports or execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GIB = 1024 ** 3
VOCAB = 152064
BALLAST_BYTES = 23687331840
MAX_GPU_BYTES = 41 * GIB
KV_CACHE_BYTES = 2 * GIB
HISTORY_NAMES = ('warm', 'a0', 'a1', 'a2', 'a3', 'b')
ARMS = ('incumbent_apc', 'djinn_phase', 'djinn_resident')
CONDITIONS = ('no_pressure', 'pressure')
BASELINE_PYTHON = Path('/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311/bin/python')
PUBLIC_PYTHON = Path('/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python')


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def validate_fixture(fixture):
    require(fixture.get('n') == 1 and fixture.get('context') == 8192 and
            fixture.get('generated_tokens') == 2 and fixture.get('visits') == 2,
            'only the prospectively selected original B1 geometry is allowed')
    require(fixture.get('model') == 'Qwen/Qwen2.5-7B-Instruct' and
            fixture.get('revision') == 'a09a35458c702b33eeacc393d103063234e8bc28', 'wrong fixed model')
    rows = fixture.get('rows')
    require(type(rows) is list and len(rows) == 1 and rows[0].get('id') == 'r9r-s000', 'wrong original case')
    for key, size in [('prompt_ids', 8192), ('tool_ids', 8)]:
        ids = rows[0].get(key)
        require(type(ids) is list and len(ids) == size and
                all(type(x) is int and 0 <= x < VOCAB for x in ids), 'invalid ' + key)
    return fixture


def public_environment():
    return {'DJINN_HOST_PAYLOAD_LIMIT_BYTES': str(32 * GIB),
        'DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES': str(16 * 1024 ** 2),
        'DJINN_RETAIN_IMMUTABLE_HOST_SOURCES': '0', 'DJINN_ENABLE_RING_TURNOVER': '0',
        'DJINN_RING_TURNOVER_ALLOWED_MODELS': '', 'DJINN_OFFLOOP_MODEL_LAUNCH': '0',
        'DJINN_HASH_MAPPED_PAGEOUT': '0'}


def producer_identity(frozen):
    excluded = {str(Path(__file__).with_name(name).resolve())
                for name in ('b1_compare.py', 'test_b1_comparison.py')}
    return identity({path: sha for path, sha in frozen.items() if path not in excluded})


def public_shutdown_copy_inventory(arm):
    require(arm in ('djinn_phase', 'djinn_resident'), 'public shutdown policy requires a selected public arm')
    return 'observed_positive' if arm == 'djinn_phase' else 'exactly_zero'


def contract(fixture):
    validate_fixture(fixture)
    return {'schema': 'b1-capable-comparison-contract/1', 'fixture_sha256': identity(fixture),
        'model': fixture['model'], 'revision': fixture['revision'], 'arms': list(ARMS),
        'conditions': list(CONDITIONS), 'history_names': list(HISTORY_NAMES),
        'prompt_tokens': 8192, 'tool_tokens': 8, 'generated_tokens_per_visit': 2, 'visits': 2,
        'ballast_bytes': BALLAST_BYTES, 'max_gpu_allocated_bytes': MAX_GPU_BYTES,
        'raw_host_rss_gib': 96, 'min_host_available_gib': 8, 'deadline_seconds': 900,
        'baseline_gpu_kv_capacity_bytes': KV_CACHE_BYTES,
        'baseline_host_kv_cache_bytes': 0, 'public_participating_payload_limit_bytes': 32 * GIB,
        'public_loader_allowance_bytes': 16 * 1024 ** 2,
        'public_environment': public_environment(),
        'public_shutdown_copy_inventory': {arm: public_shutdown_copy_inventory(arm)
                                          for arm in ('djinn_phase', 'djinn_resident')},
        'common_host_scope': 'The common enforced physical policy is sampled owned RSS96GiB and MemAvailable8GiB. The Djinn participating ledger is an additional arm-local policy; vLLM does not participate in that ledger.',
        'baseline_policy': 'Compiled vLLM; automatic prefix caching; all ready A requests may batch; demand eviction/recomputation and normal request-boundary release remain legal. No LMCache heap, cache reset, forced duplicate prefix storage, or forced refusal.',
        'baseline_environment': {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'VLLM_PLUGINS': '', 'VLLM_ALLOW_INSECURE_SERIALIZATION': '0', 'CUDA_HOME': '/usr/local/cuda-12.9'},
        'public_policy': 'Existing public FP16 selected generation; phase arm parks A before B, resident arm retains A until B completes or a typed resource refusal is recorded.',
        'work_order': ['warm.first', 'warm.second', 'warm.close', 'A.first_ready', 'pressure.install',
                       'optional_A.IO_WAIT', 'B.first', 'B.second', 'B.close', 'A.second_ready',
                       'A.close', 'pressure.release'],
        'refusal_policy': 'A typed public physical preflight refusal is a complete observed resource outcome, not numerical success; no retry under changed pressure. B.second is not offered after B.first refuses; A continuations remain offered under the same ballast. The incumbent has no equivalent typed preflight contract: its execution/resource failure invalidates that cell and the comparison, and is never scored as a loss.',
        'endpoint': 'Each successful G2 response delivers generated IDs and its complete final FP32 CPU vocabulary vector; continuation submits the actual earlier generated tokens plus the fixed tool suffix.',
        'numerical_rule': {'task': 'per-token independent full-projection FP32 regret', 'limit_nats': .05,
                           'native_bit_exact': 'reported separately, never imposed on an optimized alternate engine'},
        'warmup_information': 'All arms receive the same exact warm history. Legal APC may retain it and share all identical A/B prefixes.',
        'pressure_preparation': 'One allocator empty_cache at the completed A.first boundary in every arm; live APC/model/private-state objects are retained. No logical prefix-cache reset.',
        'comparison_scope': 'One constructed-pressure feasibility contrast and a no-pressure control. Full-vector diagnostic I/O is included; no latency/throughput or application-capacity claim.'}


def expected_batches():
    return [['warm.v0'], ['warm.v1'], [f'a{i}.v0' for i in range(4)],
            ['b.v0'], ['b.v1'], [f'a{i}.v1' for i in range(4)]]


def run_incumbent_protocol(case, condition, request, emit):
    """Ready A batches and actual first-output continuation; no cache controls."""
    require(condition in CONDITIONS, 'unknown condition')
    rows, first, batches = [], {}, []

    def generate(names, visit):
        offered = [{'id': name + f'.v{visit}', 'prompt_ids': list(case['prompt_ids']) +
                    (first[name]['generated_ids'] + case['tool_ids'] if visit else [])} for name in names]
        emit('batch_offered', rows=offered, visit=visit)
        result = request('generate', rows=offered)
        returned = result['rows']
        require([r['id'] for r in returned] == [r['id'] for r in offered], 'missing/reordered completion')
        for wanted, row, name in zip(offered, returned, names, strict=True):
            require(not row.get('error') and row.get('finished') is True and row.get('finish_reason') == 'length', 'incomplete engine response')
            require(row['full_prompt_ids'] == wanted['prompt_ids'] and len(row['generated_ids']) == 2,
                    'engine response violates actual transcript')
            row.update(owner=name, visit=visit)
            if not visit:
                first[name] = row
        rows.extend(returned)
        batches.append([r['id'] for r in returned])
        emit('batch_complete', ids=batches[-1])

    generate(['warm'], 0)
    generate(['warm'], 1)
    emit('history_released', owner='warm', cache_release='finished request; APC entries retained')
    generate([f'a{i}' for i in range(4)], 0)
    request('b1_ballast', bytes=BALLAST_BYTES if condition == 'pressure' else 0)
    emit('pressure_installed', condition=condition)
    observations = {'before_b': request('metrics')}
    generate(['b'], 0)
    generate(['b'], 1)
    emit('history_released', owner='b', cache_release='finished request; APC entries retained')
    generate([f'a{i}' for i in range(4)], 1)
    for i in range(4):
        emit('history_released', owner=f'a{i}', cache_release='finished request; APC entries retained')
    observations['after_a'] = request('metrics')
    request('b1_release')
    observations['after_release'] = request('metrics')
    return {'rows': rows, 'batches': batches, 'observations': observations,
            'completed_histories': list(HISTORY_NAMES), 'all_offered_complete': True}
