"""Attribute inclusive spans without adding overlapping durations."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_episode import evaluate, read
from OSDI_Evaluation.resubmission_fleet.idle_signal.public_episode import write_json, seal, digest


def attribute(client, spans, *, fences=False):
    expected = [(c, a, p) for c in range(3) for a in ('s000', 's001') for p in ('IO_WAIT', 'COMPUTE')]
    if [(r['cycle'], r['agent'], r['phase']) for r in client] != expected:
        raise ValueError('missing, duplicate or reordered profile observations')
    rows = []
    for r in client:
        if not r['begin_ns'] <= r['ack_ns'] <= r['observation_end_ns']:
            raise ValueError('invalid client clock order')
        enclosed = [s for s in spans if s['session_id'] == r['session_id']
            and s['end_ns'] is not None and r['begin_ns'] <= s['start_ns'] <= s['end_ns'] <= r['ack_ns']]
        def one(name):
            values = [s for s in enclosed if s['name'] == name]
            if len(values) != 1 or values[0]['success'] is not True:
                raise ValueError('missing/duplicate/failed enclosed span: ' + name)
            return values[0]
        server = one('DjinnServer._handle_signal_phase')
        is_park = r['phase'] == 'IO_WAIT'
        if server.get('phase') != r['phase']:
            raise ValueError('wrong phase attribution')
        manager = one('KVSessionManager.' + ('evict_kv_to_host' if is_park else 'restore_kv_from_host'))
        pool = one('HostSwapPool.' + ('allocate_and_swap' if is_park else 'restore_and_copy'))
        if not server['start_ns'] <= manager['start_ns'] <= pool['start_ns'] <= pool['end_ns'] <= manager['end_ns'] <= server['end_ns']:
            raise ValueError('spans are not nested as assumed')
        if manager.get('returned_bytes') != 8193 * 57344:
            raise ValueError('phase did not move the selected complete KV state')
        ms = lambda s: (s['end_ns'] - s['start_ns']) / 1e6
        total = (r['ack_ns'] - r['begin_ns']) / 1e6
        rows.append(dict(cycle=r['cycle'], agent=r['agent'], phase=r['phase'], warmup=r['cycle'] == 0,
            client_ack_ms=total, server_ms=ms(server), kv_manager_ms=ms(manager), pool_ms=ms(pool),
            outside_server_ms=total-ms(server), manager_outside_pool_ms=ms(manager)-ms(pool),
            observation_ms=(r['observation_end_ns']-r['ack_ns'])/1e6))
        if fences:
            owned = one('owned_thread.join')
            fence = one('cuda.device_fence' if is_park else 'cuda.event_fence')
            if not manager['start_ns'] <= owned['start_ns'] <= fence['start_ns'] <= fence['end_ns'] <= owned['end_ns'] <= manager['end_ns']:
                raise ValueError('completion fence outside owned join')
            guards = [s for s in enclosed if s['name'] == 'gpu.guard_acquire']
            if not guards or not all(s['success'] for s in guards):
                raise ValueError('missing guard acquisition')
            rows[-1].update(fence_ms=ms(fence), owned_join_ms=ms(owned),
                after_fence_to_join_ms=(owned['end_ns']-fence['end_ns'])/1e6,
                guard_acquire_sum_ms=sum(ms(s) for s in guards))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root = a.capture.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        result = evaluate(root, phase_profile=True)
        client = read(root / 'acquisition/profile_client.json')
        if client != read(root / 'acquisition/client_report.json')['profile']:
            raise ValueError('profile report disagrees')
        expanded = read(root / 'scope.json').get('instrumentation') == 'existing-fence-and-guard-spans/2'
        result['attribution'] = attribute(client, read(root / 'acquisition/phase_spans.json')['spans'], fences=expanded)
        result['attribution_valid'] = result['diagnostic_valid']
    except Exception as exc:
        result = dict(diagnostic_valid=False, attribution_valid=False, error=repr(exc))
    result.update(capture_manifest_sha256=digest(root / 'manifest.json'), reader_sha256=digest(__file__),
        interpretation='inclusive CPU wall spans; pool is allocation/copy bookkeeping, not pure DMA; no speedup comparison')
    write_json(a.out / 'reduction.json', result)
    seal(a.out)
    print(json.dumps(result))
    return 0 if result['diagnostic_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
