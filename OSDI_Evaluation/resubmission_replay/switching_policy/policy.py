"""CPU-only switching trace/byte-LRU checks; no Torch, CUDA, or launch driver."""
from collections import OrderedDict
import argparse
import json

MIB = 1024 ** 2
TRACE = ('A', 'C', 'A', 'B', 'B', 'C', 'A', 'A', 'C', 'B', 'C', 'C')
FIXTURE_BYTES = {'A': 13 * MIB, 'B': 14 * MIB, 'C': 5 * MIB}
FIXTURE_BUDGET = 25 * MIB
MODELS = {'A': 'meta-llama/Llama-2-7b-hf',
          'B': 'mistralai/Mistral-7B-v0.1', 'C': 'microsoft/phi-2'}


def protocol():
    return {
        'schema': 'r9aa-switching-policy-preparation/1',
        'status': 'CPU_PREPARATION_ONLY',
        'trace': list(TRACE),
        'models': {key: {'name': name, 'revision': None, 'input_ids': None,
                         'measured_djinn_footprint_bytes': None,
                         'measured_baseline_footprint_bytes': None}
                   for key, name in MODELS.items()},
        'cpu_fixture': {'basis': 'synthetic_scaled_policy_geometry_not_model_measurement',
                        'bytes': dict(FIXTURE_BYTES), 'budget_bytes': FIXTURE_BUDGET},
        'execution': {'batch': 1, 'do_sample': False, 'generated_tokens': 50,
                      'stop_on_eos': False, 'observe_eos': True,
                      'contract': 'fixed_G50_controlled_work_not_early_EOS_quality_claim'},
        'measured_gpu_weight_budget_bytes': None,
        'measured_host_budget_bytes': None,
        'setup_peak_host_bytes': None,
        'warm_peak_host_bytes': None,
        'arms': ['djinn_quiescent_lru', 'pinned_host_retained_worker_lru',
                 'pinned_no_cache_explanatory_control'],
        'readiness': {
            'three_checkpoint_identities_and_actual_footprints': 'UNQUALIFIED',
            'public_G50_and_disjoint_resident_coexistence': 'UNQUALIFIED',
            'pinned_LRU_driver_and_native_G50_oracle': 'NOT_IMPLEMENTED',
            'host_cap_and_whole_worker_accounting': 'UNQUALIFIED',
            'GPU_launch': 'NOT_IMPLEMENTED'},
    }


def _validate(trace, footprints, budget, placement):
    if type(budget) is not int or budget <= 0:
        raise ValueError('positive integer byte budget required')
    if placement not in {'packed', 'contiguous'}:
        raise ValueError('placement must be packed or contiguous')
    if not trace or not footprints or any(model not in footprints for model in trace):
        raise ValueError('nonempty known-model trace required')
    if any(type(size) is not int or not 0 < size <= budget or size % 16
           for size in footprints.values()):
        raise ValueError('each declared footprint must fit and be 16-byte aligned')


def _first_fit(resident, size, budget, placement):
    if placement == 'packed':
        return 0 if sum(item[1] for item in resident.values()) + size <= budget else None
    cursor = 0
    for offset, length in sorted(resident.values()):
        if cursor + size <= offset:
            return cursor
        cursor = offset + length
    return cursor if cursor + size <= budget else None


def plan_lru(trace, footprints, budget, placement='contiguous'):
    """Deterministic policy plan, NOT observed device residency or transfer cost.

    Contiguous mode models the ring's non-moving whole-registration first fit.
    Packed mode represents a byte-budget cache without imposing that constraint
    on a capable alternative. Actual per-arm measured footprints may differ.
    """
    _validate(trace, footprints, budget, placement)
    resident, rows, seen = OrderedDict(), [], set()
    for ordinal, model in enumerate(trace):
        hit, evicted = model in resident, []
        if hit:
            resident.move_to_end(model)
            offset = resident[model][0]
        else:
            size = footprints[model]
            offset = _first_fit(resident, size, budget, placement)
            while offset is None:
                victim, _ = resident.popitem(last=False)
                evicted.append(victim)
                offset = _first_fit(resident, size, budget, placement)
            resident[model] = (offset, size)
        rows.append({'ordinal': ordinal, 'model': model, 'hit': hit, 'evicted': evicted,
                     'miss_class': 'hit' if hit else ('capacity' if model in seen else 'compulsory'),
                     'offset': offset if placement == 'contiguous' else None,
                     'loaded_weight_payload_bytes': 0 if hit else footprints[model],
                     'resident_lru_order': list(resident),
                     'resident_bytes': sum(value[1] for value in resident.values())})
        seen.add(model)
    return rows


def audit_lru_history(trace, footprints, budget, rows, placement='contiguous'):
    """Independently reconstruct outcomes; never trust producer hit counters.

    Uses last-use timestamps and candidate interval boundaries, not OrderedDict
    or the planner's first-fit implementation. These are policy conformance
    checks only: tensor correctness and physical placement require acquisition.
    """
    _validate(trace, footprints, budget, placement)
    if len(rows) != len(trace):
        raise ValueError('missing/duplicate request rows')
    resident, last_use, seen = {}, {}, set()

    def available(size):
        if placement == 'packed':
            return 0 if sum(end - start for start, end in resident.values()) + size <= budget else None
        candidates = sorted({0} | {end for _, end in resident.values()})
        valid = [start for start in candidates if start + size <= budget and
                 all(start + size <= left or start >= right for left, right in resident.values())]
        return min(valid) if valid else None

    for index, (model, row) in enumerate(zip(trace, rows)):
        if row['ordinal'] != index or row['model'] != model or type(row['hit']) is not bool:
            raise ValueError('request identity/order mismatch')
        hit = model in resident
        if row['hit'] != hit:
            raise ValueError('reported hit is not a derived cache hit')
        if row['miss_class'] != ('hit' if hit else ('capacity' if model in seen else 'compulsory')):
            raise ValueError('compulsory/capacity classification mismatch')
        evictions = row['evicted']
        if not isinstance(evictions, list) or len(set(evictions)) != len(evictions):
            raise ValueError('invalid eviction vector')
        size = footprints[model]
        for victim in evictions:
            if hit or available(size) is not None:
                raise ValueError('unnecessary eviction')
            expected = min(resident, key=lambda key: last_use[key])
            if victim != expected:
                raise ValueError('victim is not least recently used')
            del resident[victim]
            del last_use[victim]
        offset = resident[model][0] if hit else available(size)
        if offset is None:
            raise ValueError('request does not fit after recorded evictions')
        if not hit:
            resident[model] = (offset, offset + size)
        last_use[model] = index
        if row['offset'] != (offset if placement == 'contiguous' else None):
            raise ValueError('allocation does not match first fit')
        if row['loaded_weight_payload_bytes'] != (0 if hit else size):
            raise ValueError('loaded weight payload contradicts cache history')
        if row['resident_lru_order'] != sorted(resident, key=lambda key: last_use[key]):
            raise ValueError('resident order mismatch')
        if row['resident_bytes'] != sum(end - start for start, end in resident.values()):
            raise ValueError('resident byte accounting mismatch')
        seen.add(model)
    return {'requests': len(rows), 'hits': sum(row['hit'] for row in rows),
            'misses': sum(not row['hit'] for row in rows),
            'evictions': sum(len(row['evicted']) for row in rows),
            'compulsory_misses': sum(row['miss_class'] == 'compulsory' for row in rows),
            'capacity_misses': sum(row['miss_class'] == 'capacity' for row in rows),
            'loaded_weight_payload_bytes': sum(row['loaded_weight_payload_bytes'] for row in rows)}


def host_inventory_bytes(images):
    """Sum observed live storage identities, not per-name aliases or RSS guesses.

    The caller must supply the COMPLETE host image inventory at that boundary.
    Unknown bytes remain an error; zero is not a substitute for missing data.
    """
    sizes = {}
    for image in images:
        identity, size = image['storage_id'], image['bytes']
        if not isinstance(identity, str) or not identity or type(size) is not int or size < 0:
            raise ValueError('host storage identity and measured byte count required')
        if identity in sizes and sizes[identity] != size:
            raise ValueError('inconsistent host storage size')
        sizes[identity] = size
    return sum(sizes.values())


def validate_completed_request(row, oracle):
    """CPU schema checks for the future common-output/timing acquisition.

    A passing fake CPU fixture is not a qualified native model oracle. The
    actual driver must seal independently generated IDs and numerical checks.
    Durations come from common enclosing intervals, never a sum of overlapping
    component timers. Retirement costs cannot fall outside the service cycle.
    """
    for key in ('model', 'revision', 'input_ids'):
        if row[key] != oracle[key] or not row[key]:
            raise ValueError('native input/checkpoint identity mismatch')
    ids = row['generated_ids']
    if (not isinstance(ids, list) or len(ids) != 50
            or any(type(token) is not int or token < 0 for token in ids)
            or ids != oracle['generated_ids'] or row['generated_token_count'] != len(ids)):
        raise ValueError('fixed G50 native output mismatch')
    keys = ('setup_finished_ns', 'request_start_ns', 'output_received_ns',
            'close_ack_ns', 'service_cycle_end_ns')
    if any(type(row[key]) is not int or row[key] < 0 for key in keys):
        raise ValueError('observed integer monotonic timestamps required')
    setup, start, output, closed, cycle_end = (row[key] for key in keys)
    if not setup <= start < output < closed <= cycle_end or row['close_success'] is not True:
        raise ValueError('setup/request/output/close/cycle boundaries invalid')
    for key in ('weight_h2d_bytes', 'weight_d2h_bytes', 'buffer_h2d_bytes', 'buffer_d2h_bytes'):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError('unknown transfer bytes cannot be reported as zero')
    # These roles are acquisition obligations, not inferred from operation names.
    # In particular, victim retirement needed for admission cannot be relabelled
    # as completed-request cleanup merely to move it outside response latency.
    roles = {
        'generation': {'forward', 'synchronize'},
        'activation': {'reactivate', 'h2d', 'synchronize'},
        'victim_retirement': {'retire', 'd2h', 'synchronize'},
        'completed_request_cleanup': {'retire', 'd2h', 'synchronize'},
        'session_close': {'close'},
    }
    kinds, close_events = set(), 0
    if not row['operations']:
        raise ValueError('forward and lifecycle intervals must be observed')
    for event in row['operations']:
        kind, role = event['kind'], event['role']
        if role not in roles or kind not in roles[role]:
            raise ValueError('operation kind does not match its lifecycle role')
        begin, end = event['start_ns'], event['end_ns']
        if type(begin) is not int or type(end) is not int or not start <= begin < end <= cycle_end:
            raise ValueError('operation must have positive duration inside service cycle')
        if role in {'generation', 'activation', 'victim_retirement'} and end > output:
            raise ValueError('output-required work was reported after output delivery')
        if role == 'completed_request_cleanup' and begin < output:
            raise ValueError('post-response cleanup occurred before output delivery')
        if role == 'session_close':
            close_events += 1
            if begin < output or end != closed:
                raise ValueError('close interval must follow output and end at close ACK')
        kinds.add(kind)
    if 'forward' not in kinds or close_events != 1:
        raise ValueError('complete generation and close required')
    if row['weight_d2h_bytes'] + row['buffer_d2h_bytes'] and 'd2h' not in kinds:
        raise ValueError('incurred D2H lacks an observed interval')
    if row['weight_h2d_bytes'] + row['buffer_h2d_bytes'] and 'h2d' not in kinds:
        raise ValueError('incurred H2D lacks an observed interval')
    return {'response_ns': output - start, 'service_cycle_ns': cycle_end - start}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('dry-run', 'run'))
    args = parser.parse_args(argv)
    if args.command == 'run':
        print(json.dumps({'status': 'REFUSED', 'reason': 'CPU_PREPARATION_ONLY: no GPU driver, pinned model/oracle or resource qualification'}))
        return 2
    result = {'protocol': protocol(), 'policy_fixture_results': {}}
    for placement in ('contiguous', 'packed'):
        rows = plan_lru(TRACE, FIXTURE_BYTES, FIXTURE_BUDGET, placement)
        result['policy_fixture_results'][placement] = {
            'summary': audit_lru_history(TRACE, FIXTURE_BYTES, FIXTURE_BUDGET, rows, placement),
            'rows': rows}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
