"""One R9-Z capable LMCache screen with two explicit GPU-memory settings.

Reuse X's worker/managed launcher and Y's immutable-byte client. Only the actual
engine-config factory changes: 2 GiB GPU KV capacity and .45 startup utilization.
These settings do not impose or prove a total-GPU-memory cap. The main-owned
monitor/auditor measures the separate 20 GiB sampled process-memory envelope.
Importing this module loads neither torch nor vLLM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence_buffering import incumbent as buffered
from small_matched import incumbent as shared

KV_CACHE_BYTES = 2 * 2**30
GPU_UTILIZATION = .45
OVERRIDES = {'kv_cache_memory_bytes': KV_CACHE_BYTES,
             'gpu_memory_utilization': GPU_UTILIZATION}
RESOLVED_FIELDS = (*OVERRIDES, 'num_gpu_blocks', 'block_size')
ORIGINAL_ENGINE_CONFIG = shared.base.engine_config
client = buffered.client


def engine_config():
    """Return the qualified capable configuration with exactly two changes."""
    return dict(ORIGINAL_ENGINE_CONFIG(), **OVERRIDES)


def read_resolved_budget(llm):
    cache = llm.llm_engine.vllm_config.cache_config
    # MPClient._apply_ready_response copies num_gpu_blocks and block_size from
    # the actual initialized engine. They are not derived from our requested
    # byte budget. Missing observations remain None and fail the ready gate.
    return {key: getattr(cache, key, None) for key in RESOLVED_FIELDS}


def require_budget(value):
    shared.require(type(value) is dict and set(value) == set(RESOLVED_FIELDS)
        and all(type(value[key]) is type(wanted) and value[key] == wanted
                for key, wanted in OVERRIDES.items())
        and type(value['block_size']) is int and value['block_size'] == 16
        and type(value['num_gpu_blocks']) is int and value['num_gpu_blocks'] >= 528
        and value['num_gpu_blocks'] * value['block_size'] * 57344 <= KV_CACHE_BYTES,
        'actual engine GPU budget did not resolve to the two selected settings')


def worker(out, fixture, connector):
    """Observe the real constructor and validate after X owns its cleanup.

    The constructor observer retains primitive configuration, never another
    model/engine reference. A missing/wrong resolved value refuses before ready,
    inside X's existing try/finally, so its held engine/backing still shut down.
    """
    shared.require(connector == 'lmcache', 'only the selected LMCache arm is allowed')
    import vllm  # Worker role only; the parent/client remain GPU-free.
    original_llm, original_write = vllm.LLM, shared.write_json
    original_observe = shared.observe_engine
    resolved = {}

    def construct(*args, **kwargs):
        shared.require(not args and all(type(kwargs.get(key)) is type(value)
            and kwargs[key] == value for key, value in engine_config().items()),
            'actual LLM constructor lost or changed the selected configuration')
        llm = original_llm(*args, **kwargs)
        try:
            resolved.update(read_resolved_budget(llm))
        except Exception as exc:
            # Do not raise after construction but before X assigns llm: that
            # would bypass its engine cleanup. The ready gate below refuses.
            resolved['observation_error'] = repr(exc)
        return llm

    def write(path, value):
        if Path(path) == out / 'ready.json':
            receipt = {'schema': 'r9z-resolved-gpu-budget/1',
                'requested': dict(OVERRIDES), 'resolved': dict(resolved),
                'source': 'actual constructed llm.llm_engine.vllm_config.cache_config',
                'total_gpu_cap_established': False}
            original_write(out / 'gpu_budget_resolution.json', receipt)
            require_budget(resolved)
            shared.require(value.get('config') == engine_config(), 'actual ready request differs')
            value = dict(value, resolved=dict(value['resolved'], **resolved), gpu_budget=receipt)
        original_write(path, value)

    def observe(llm, kind):
        result = original_observe(llm, kind)
        actual = read_resolved_budget(llm)
        require_budget(actual)
        result['gpu_budget'] = {'requested': dict(OVERRIDES), 'resolved': actual,
            'source': 'actual constructed llm.llm_engine.vllm_config.cache_config',
            'total_gpu_cap_established': False}
        return result

    with buffered.bindings(shared.base, engine_config=engine_config), \
            buffered.bindings(vllm, LLM=construct), \
            buffered.bindings(shared, write_json=write, observe_engine=observe):
        return shared.worker(out, fixture, connector)


def run(out, fixture_path, fixture, connector):
    """Keep the real X Popen/wait/episode path and truthfully capture the policy."""
    shared.require(connector == 'lmcache', 'only the selected LMCache arm is allowed')
    original_capture = shared.capture
    worker_source = Path(shared.__file__).resolve()
    client_source = Path(buffered.__file__).resolve()

    def capture_with_policy(path, extra=()):
        captured = original_capture(path, extra=[*extra, worker_source, client_source,
            Path(__file__).resolve(), HERE / 'test_incumbent.py',
            buffered.HERE / 'sink.py', buffered.HERE / 'test_incumbent.py'])
        shared.write_json(captured / 'evidence_buffering_protocol.json', {
            'schema': 'r9z-incumbent-buffered/1',
            'client_byte_limit': buffered.LIMIT_BYTES,
            'deferred_files': [buffered.CLIENT_JOURNAL, 'complete_receipt.json'],
            'new_endpoints': ['service_complete', 'evidence_durable'],
            'complete_cohort_retains_durable_meaning': True,
            'changed_engine_settings': dict(OVERRIDES),
            'shared_worker_source': str(worker_source),
            'shared_worker_source_sha256': shared.digest(worker_source),
            'shared_buffered_client_source': str(client_source),
            'shared_buffered_client_source_sha256': shared.digest(client_source),
            'worker_implementation': 'X worker with scoped engine factory and resolved-budget observation',
            'unchanged': ['sampling', 'warmup', 'batching', 'APC', 'LMCache host capacity',
                          'compiled execution', 'worker lifecycle events', 'managed cleanup',
                          'external monitor', 'Y client evidence buffering'],
            'scope': 'two-knob GPU-budget feasibility screen; not an unchanged-Y serving policy or a new matched pair'})
        shared.write_json(captured / 'gpu_budget_protocol.json', {
            'schema': 'r9z-gpu-budget/1', 'original_engine_config': ORIGINAL_ENGINE_CONFIG(),
            'engine_config': engine_config(), 'overrides': dict(OVERRIDES),
            'total_gpu_cap_established': False,
            'scope': '2GiB is GPU KV capacity, .45 is startup utilization; total GPU use is independently observed'})
        return captured

    with buffered.bindings(shared.base, engine_config=engine_config), \
            buffered.bindings(shared, __file__=str(Path(__file__).resolve()), capture=capture_with_policy):
        return shared.run(out, fixture_path, fixture, connector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--connector', choices=('lmcache',), default='lmcache')
    args = parser.parse_args()
    fixture = shared.strict_fixture(json.loads(args.fixture.read_text()))
    out = args.out.resolve()
    if args.role == 'run':
        return run(out, args.fixture.resolve(), fixture, args.connector)
    if args.role == 'worker':
        return worker(out, fixture, args.connector)
    return client(out, fixture, args.connector)


if __name__ == '__main__':
    raise SystemExit(main())
