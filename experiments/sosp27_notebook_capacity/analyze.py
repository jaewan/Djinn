"""Audit paired pilot workers, costs and the closed-or-released confirmation gate."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD = ROOT / 'workload_validation_20261203'


def read(path):
    return json.loads(path.read_text())


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def summarize(plan_path, results, chat_path):
    plan_data, chat = read(plan_path), read(chat_path)
    grid = read(WORKLOAD / 'worker_grid_a40/oracle.json')
    peer_path = WORKLOAD / 'scheduling_a40/peer_oracle.json'
    peer = read(peer_path)
    if chat['peer_oracle_sha256'] != hashlib.sha256(peer_path.read_bytes()).hexdigest():
        raise ValueError('resident-chat oracle is bound to a different peer input file')
    plans = plan_data['schedules']
    if len({p['block'] for p in plans}) != len(plans):
        raise ValueError('repeated worker block in plan')
    selected = {}
    for folder in results.iterdir():
        if not folder.is_dir() or not (folder / 'trial.json').exists() or not (folder / 'schedule.json').exists():
            continue
        metadata = read(folder / 'trial.json')
        plan = read(folder / 'schedule.json')
        if plan not in plans or metadata['action'] != 'trial' or metadata.get('status') != 'ok':
            continue
        key = (plan['block'], metadata['arm'])
        if key in selected:
            raise ValueError(f'multiple successful runs for the same registered arm: {key}')
        selected[key] = folder
    required = {(p['block'], arm) for p in plans for arm in score.ARMS}
    missing = sorted(required - selected.keys())
    report = dict(status='incomplete' if missing else 'auditing',
                  plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                  chat_oracle_sha256=hashlib.sha256(chat_path.read_bytes()).hexdigest(),
                  required_runs=len(required), completed_runs=len(selected), missing_runs=missing,
                  confirmation_released=False, blocks=[], arms={})
    if missing:
        report['reason'] = 'not all registered worker arms have complete terminal evidence'
        return report
    source_manifests = [read(folder / 'source-hashes.json') for folder in selected.values()]
    if any(m != source_manifests[0] for m in source_manifests):
        raise ValueError('pilot source changed between paired arms')
    blocks, all_costs, close_ok, trace_ok, resources_ok, wire_ok, exact_ok = [], [], True, True, True, True, True
    for plan in plans:
        block = dict(block=plan['block'], arms={}, resident_chat={})
        costs = {}
        for arm in score.ARMS:
            folder = selected[plan['block'], arm]
            metadata, obs = read(folder / 'trial.json'), read(folder / 'observations.json')
            if (metadata.get('gpu_after') or not metadata.get('complete') or
                    metadata.get('chat_oracle_sha256') != report['chat_oracle_sha256']):
                raise ValueError(f'worker teardown or oracle identity failed: {folder}')
            audited = score.audit_arm(plan, obs, grid, peer, arm, require_rpc_counts=True)
            block['arms'][arm] = audited
            guard_p95 = None
            exact_ok &= audited['incorrect_outputs'] == 0
            trace_ok &= audited['frontend_unavailable'] == 0
            close_ok &= all(row['close_ok'] or any(
                obs['offers'][row['id']][key].get('error') == 'frontend_unavailable'
                for key in ('workflow', 'peer'))
                for rows in audited['loads'].values() for row in rows)
            if arm != 'native':
                guard = score.audit_resident_chat(obs, chat, grid)
                block['resident_chat'][arm] = guard['latencies']
                trace_ok &= guard['invalid'] == 0
                guard_p95 = score._p95(guard['latencies'])
            samples, host_samples = metadata.get('samples'), obs.get('host_samples')
            resources_ok &= bool(samples and host_samples and metadata.get('release', {}).get('cuda_peak_allocated')
                                 and metadata['release']['cuda_peak_allocated'] <= 4 << 30)
            lines = [json.loads(line) for line in (folder / 'wire.jsonl').read_text().splitlines()]
            wire_ok &= bool(lines and lines[-1]['event'] == 'final' and not lines[-1]['active_connections'])
            if any(a['to_worker'] > b['to_worker'] or a['from_worker'] > b['from_worker']
                   for a, b in zip(lines, lines[1:])):
                raise ValueError('wire byte counter regressed')
            costs[arm] = metadata['elapsed_s']
            report['arms'][f"{plan['block']}/{arm}"] = dict(
                run=folder.name, seconds=metadata['elapsed_s'],
                peak_gpu_allocated=metadata['release'].get('cuda_peak_allocated'),
                peak_gpu_reserved=metadata['release'].get('cuda_peak_reserved'),
                peak_worker_rss=max((x['worker_rss'] or 0 for x in samples), default=0),
                peak_client_rss_sum=max((x.get('sum_rss_bytes', 0) for x in host_samples), default=0),
                to_worker=lines[-1]['to_worker'], from_worker=lines[-1]['from_worker'],
                incorrect_outputs=audited['incorrect_outputs'],
                frontend_unavailable=audited['frontend_unavailable'],
                resident_chat_p95_seconds=guard_p95,
                loads={str(load): dict(offered=len(rows), completed=sum(row['success'] for row in rows),
                                      peer_p95_seconds=score._p95([row['peer_seconds'] for row in rows]),
                                      # Equal-duration load phases receive an equal share of the
                                      # worker's entire reservation, including guard and drain.
                                      offered_per_gpu_hour=len(rows) * 10800 / metadata['elapsed_s'],
                                      completed_per_gpu_hour=sum(row['success'] for row in rows) * 10800 / metadata['elapsed_s'])
                       for load, rows in audited['loads'].items()})
        all_costs.append(sum(costs.values()))
        blocks.append(block)
        report['blocks'].append(dict(block=plan['block'], seconds_by_arm=costs))
    report['qualification'] = dict(exact=exact_ok, closed=close_ok, mechanism_and_frontend=trace_ok,
                                   memory=resources_ok, wire=wire_ok)
    # Attribute every charged development acquisition, including witness,
    # oracle, bring-up and failed starts, once across the nine arm/load cells.
    # This equal split of shared costs is a retrospective pilot convention;
    # the individual worker rates above include only that worker's reservation.
    ledger_paths = (HERE / 'qualification-witness/gpu-time.jsonl', results / 'gpu-time.jsonl')
    ledger = [json.loads(line) for path in ledger_paths for line in path.read_text().splitlines()]
    starts = [row['run'] for row in ledger if row['event'] == 'start']
    ends = [row for row in ledger if row['event'] == 'end']
    if (len(starts) != len(set(starts)) or len(ends) != len(starts)
            or set(starts) != {row['run'] for row in ends}
            or any(row.get('owners') or not 0 < row['seconds'] <= 7200 for row in ends)):
        raise ValueError('development ledger is incomplete, duplicated, or has a live GPU owner')
    total_seconds = sum(row['seconds'] for row in ends)
    worker_seconds = sum(all_costs)
    shared_seconds = total_seconds - worker_seconds
    if shared_seconds < -1e-6 or total_seconds > 7200:
        raise ValueError('pilot costs exceed the charged development ledger or its budget')
    report['development_cost'] = dict(total_seconds=total_seconds, paired_worker_seconds=worker_seconds,
                                      shared_seconds=shared_seconds, budget_seconds=7200,
                                      allocation='one third of shared development cost per arm; '
                                                 'one third of each arm total per load')
    report['fully_charged_load_rates'] = {}
    for arm in score.ARMS:
        arm_runs = [value for key, value in report['arms'].items() if key.endswith('/' + arm)]
        arm_seconds = sum(value['seconds'] for value in arm_runs) + shared_seconds / len(score.ARMS)
        report['fully_charged_load_rates'][arm] = {
            str(load): dict(
                offered=sum(value['loads'][str(load)]['offered'] for value in arm_runs),
                completed=sum(value['loads'][str(load)]['completed'] for value in arm_runs),
                offered_per_gpu_hour=sum(value['loads'][str(load)]['offered'] for value in arm_runs)
                                     * 10800 / arm_seconds,
                completed_per_gpu_hour=sum(value['loads'][str(load)]['completed'] for value in arm_runs)
                                       * 10800 / arm_seconds)
            for load in plans[0]['loads']}
    # Reserve 20 minutes for confirmation qualification and controls, then
    # budget a 25% premium on the slowest observed paired block for variation,
    # startup, failures, drain, and teardown.
    fixed_seconds, block_seconds = 1200, 1.25 * max(all_costs)
    future = max(0, int((21600 - fixed_seconds) // block_seconds))
    estimated_seconds = fixed_seconds + future * block_seconds
    report['confirmation_cost_projection'] = dict(fixed_seconds=fixed_seconds,
                                                   seconds_per_block=block_seconds,
                                                   feasible_blocks=future,
                                                   estimated_seconds=estimated_seconds)
    report['status'] = 'qualified' if all(report['qualification'].values()) else 'not_qualified'
    report['confirmation_gate'] = score.confirmation_gate(
        correct=exact_ok, closed=close_ok, traces=trace_ok, resources=resources_ok, wire=wire_ok,
        resident_chat=trace_ok, paired_blocks=len(blocks), projected_joint_power=None,
        estimated_confirmation_seconds=estimated_seconds if future >= 4 else None)
    if report['status'] == 'qualified' and len(blocks) >= 4 and future >= 4:
        # These are exploratory development intervals, not confirmation results.
        report['pilot_estimates'] = score.paired_estimates(blocks)
        # Choose the framework claim in advance; the performance-lead claim is
        # separately available if it is preregistered in a later protocol.
        projection = score.project_joint_power(blocks, future, 'framework')
        report['projection'] = projection
        report['confirmation_gate'] = score.confirmation_gate(
            correct=exact_ok, closed=close_ok, traces=trace_ok, resources=resources_ok, wire=wire_ok,
            resident_chat=True, paired_blocks=len(blocks),
            projected_joint_power=projection.get('projected_joint_power'),
            estimated_confirmation_seconds=estimated_seconds)
    report['confirmation_released'] = report['confirmation_gate']['confirmation_released']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--chat-oracle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.plan, args.results, args.chat_oracle)
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'confirmation_released': report['confirmation_released']}))


if __name__ == '__main__':
    main()
