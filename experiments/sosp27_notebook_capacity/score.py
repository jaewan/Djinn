"""Audit every pre-registered offer and calculate paired block statistics.

Confirmation is intentionally gated on separately collected resident-chat,
wire, resource, and acquisition-time observations; this file cannot create
those observations or make an unqualified pilot pass.
"""

from collections import Counter
import hashlib
import math
import struct

import numpy as np

ARMS = ('retained', 'release', 'native')
PAIR = struct.Struct('<if')
HARD_FAILURE_MARKERS = ('STATE_VERSION_CONFLICT', 'KV_READ_VERSION_CONFLICT',
                        'false receipt', 'completion is unknown',
                        'GPU_COMPLETION_UNKNOWN', 'MODEL_STEP_OUTCOME_UNKNOWN',
                        'wrong resident-chat opening version', 'wrong resident-chat continuation version',
                        'wrong donor version')


def _digest_display(rows):
    return hashlib.sha256(b''.join(PAIR.pack(r['id'], r['probability']) for r in rows)).hexdigest()


def _latency(observation, expected):
    if not isinstance(observation, dict) or observation.get('scheduled_ns') != expected:
        raise ValueError('missing operation or incorrect scheduled time')
    if 'error' in observation:
        error = str(observation['error'])
        if any(marker.lower() in error.lower() for marker in HARD_FAILURE_MARKERS):
            raise ValueError('unscorable version, receipt, or GPU completion: ' + error)
        return math.inf
    sent, received = observation.get('sent_ns'), observation.get('returned_ns')
    if type(sent) is not int or type(received) is not int or sent < expected or received < sent:
        raise ValueError('operation has invalid frontend timestamps')
    if not isinstance(observation.get('observation'), dict):
        raise ValueError('missing successful operation receipt')
    return (received - expected) / 1e9


def audit_arm(plan, record, grid_oracle, peer_oracle, arm, *, require_rpc_counts=False):
    if arm not in ARMS or record.get('arm') != arm or not record.get('completed'):
        raise ValueError('missing or incomplete arm')
    if record.get('registered') != plan or record.get('block') != plan['block']:
        raise ValueError('arm did not preserve the registered schedule')
    offers = plan['offers']
    if len({offer['id'] for offer in offers}) != len(offers):
        raise ValueError('duplicate offer')
    if set(record.get('offers', {})) != {offer['id'] for offer in offers}:
        raise ValueError('missing or extra offers')
    origin = record['origin_ns']
    by_load = {load: [] for load in plan['loads']}
    invalid_output = 0
    frontend_unavailable = 0
    for offer in offers:
        entry = record['offers'][offer['id']]
        due = {key: origin + round(offer[key + '_s'] * 1e9)
               for key in ('workflow', 'peer', 'inspect')}
        if entry.get('scheduled_ns') != due:
            raise ValueError('scheduled offer times changed')
        times = {key: _latency(entry.get(name), due[key]) for key, name in
                 (('workflow', 'workflow'), ('peer', 'peer'), ('inspect', 'inspection'))}
        for name in ('workflow', 'peer'):
            frontend_unavailable += entry[name].get('error') == 'frontend_unavailable'
        case = grid_oracle['primary'][offer['case']]
        main = entry['workflow'].get('observation', {})
        peer = entry['peer'].get('observation', {})
        inspection = entry['inspection'].get('observation', {})
        actuals = ((main, 'display_digest', _digest_display(case['rows'])),
                   (peer, 'row', peer_oracle['peer'][offer['peer']]['row']),
                   (inspection, 'full', case['rows'][len(case['rows']) // 2]['full']))
        for receipt, field, expected in actuals:
            if receipt and receipt.get(field) != expected:
                invalid_output += 1
        if arm != 'native' and main:
            versions = main.get('donor_versions_before')
            if (not versions or main.get('donor_versions_after') != versions
                    or any(v != 0 for v in versions.values())
                    or main.get('lifecycle') != arm
                    or main.get('display_metrics', {}).get('prepared_recipient') is not True):
                raise ValueError('wrong donor version or invalid preparation receipt')
            if require_rpc_counts and main.get('model_rpc_count') != 3:
                raise ValueError('preparation, display and lifecycle did not use three model RPCs')
            if inspection and (inspection.get('donor_versions') != versions
                               or inspection.get('metrics', {}).get('prepared_recipient')
                               is not (arm == 'retained')):
                raise ValueError('wrong donor version or unexpected inspection path')
            if require_rpc_counts and inspection and inspection.get('model_rpc_count') != 1:
                raise ValueError('inspection did not use one model RPC')
        close = entry.get('close', {})
        close_ok = close.get('observation', {}).get('status') == 'success' and 'error' not in close
        exact = all(receipt and receipt.get(field) == expected for receipt, field, expected in actuals)
        success = bool(exact and close_ok and times['workflow'] <= plan['workflow_deadline_s']
                       and times['inspect'] <= plan['workflow_deadline_s']
                       and times['peer'] <= plan['peer_deadline_s'])
        by_load[offer['load']].append(dict(id=offer['id'], success=success,
                                           peer_seconds=times['peer'], close_ok=close_ok))
    if any(not rows for rows in by_load.values()):
        raise ValueError('one or more load levels have no offers')
    return dict(arm=arm, block=plan['block'], loads=by_load, incorrect_outputs=invalid_output,
                frontend_unavailable=frontend_unavailable)


def audit_resident_chat(record, chat_oracle, grid_oracle):
    """Validate the separately scheduled resident-state guard on the same build."""
    arm = record.get('arm')
    if arm not in ('retained', 'release'):
        raise ValueError('resident-chat guard requires a same-build Djinn arm')
    reference = {row['index']: row['row'] for row in chat_oracle['rows']}
    intended, observations = record.get('resident_chat_intended'), record.get('resident_chat')
    if not isinstance(intended, list) or not isinstance(observations, list) or len(intended) != 12 \
            or len(observations) != 12 or set(reference) != set(range(520, 532)):
        raise ValueError('missing resident-chat guard or isolated oracle')
    latencies, invalid = [], 0
    for spec, item in zip(intended, observations):
        if (item.get('index') != spec['index'] or spec['chat_ns'] != spec['grid_ns'] + 25_000_000
                or item.get('expected') != reference[spec['index']]):
            raise ValueError('resident-chat registration or oracle mismatch')
        latency = _latency(item.get('chat'), spec['chat_ns'])
        peer = item['chat'].get('observation', {})
        if not peer:
            invalid += 1
        if peer and (peer.get('version') != 2 or peer.get('row') != reference[spec['index']]):
            raise ValueError('resident-chat output or version differs from isolation')
        open_receipt = item.get('open', {}).get('observation', {})
        close_receipt = item.get('chat_close', {}).get('observation', {})
        if (open_receipt.get('version') != 1 or close_receipt.get('status') != 'success'
                or item.get('alice_close', {}).get('observation', {}).get('status') != 'success'):
            invalid += 1
        case = grid_oracle['primary'][spec['case']]
        grid = item.get('grid', {}).get('observation', {})
        inspection = item.get('inspection', {}).get('observation', {})
        if (grid.get('display_digest') != _digest_display(case['rows'])
                or inspection.get('full') != case['rows'][len(case['rows']) // 2]['full']
                or inspection.get('metrics', {}).get('prepared_recipient') is not (arm == 'retained')
                or inspection.get('donor_versions') != grid.get('donor_versions_before')):
            invalid += 1
        latencies.append(latency)
    return dict(latencies=latencies, invalid=invalid)


def _p95(values):
    values = sorted(values)
    if not values:
        raise ValueError('p95 requires at least one offered peer')
    return values[math.ceil(.95 * len(values)) - 1]


def _ratio(numerator, denominator):
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        return math.inf
    return numerator / denominator


def paired_estimates(blocks, load=1.0, *, resamples=10000, seed=8083):
    """Cluster bootstrap full paired blocks; return one-sided 95% bounds.

    A missing guard, fewer than four blocks, or zero empirical block variation
    is explicitly indeterminate. A refusal contributes infinite peer latency.
    """
    if len(blocks) < 4 or resamples < 100:
        raise ValueError('at least four paired blocks and 100 resamples are required')
    ids = [b['block'] for b in blocks]
    if len(set(ids)) != len(ids):
        raise ValueError('worker block IDs must be independent')
    diff_release, diff_native, peer_ratio, chat_ratio, peers, chats = [], [], [], [], [], []
    for b in blocks:
        if set(b['arms']) != set(ARMS):
            raise ValueError('each paired block requires all three arms')
        rows = {arm: b['arms'][arm]['loads'][load] for arm in ARMS}
        if any([r['id'] for r in rows[arm]] != [r['id'] for r in rows['retained']]
               for arm in ARMS):
            raise ValueError('paired blocks must contain the same offers in the same order')
        if any(b['arms'][arm].get('incorrect_outputs') or b['arms'][arm].get('frontend_unavailable')
               for arm in ARMS):
            raise ValueError('incorrect results or client-pool refusals invalidate pilot qualification')
        chat = b.get('resident_chat')
        if not isinstance(chat, dict) or not all(chat.get(arm) for arm in ('retained', 'release')):
            raise ValueError('resident-chat guard is missing')
        rates = {a: sum(r['success'] for r in rows[a]) / len(rows[a]) for a in ARMS}
        diff_release.append(rates['retained'] - rates['release'])
        diff_native.append(rates['retained'] - rates['native'])
        peer_ratio.append(_ratio(_p95([r['peer_seconds'] for r in rows['retained']]),
                                 _p95([r['peer_seconds'] for r in rows['release']])))
        chat_ratio.append(_ratio(_p95(chat['retained']), _p95(chat['release'])))
        peers.append({arm: [r['peer_seconds'] for r in rows[arm]] for arm in ('retained', 'release')})
        chats.append({arm: list(chat[arm]) for arm in ('retained', 'release')})
    vectors = [diff_release, diff_native, peer_ratio, chat_ratio]
    if any(not all(math.isfinite(v) for v in xs) or len(set(xs)) < 2 for xs in vectors):
        return dict(status='indeterminate', reason='nonfinite or zero observed block variation')
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(blocks), size=(resamples, len(blocks)))
    boot = [np.asarray(xs)[samples].mean(axis=1) for xs in vectors[:2]]

    def pooled_ratio(group, indices):
        a = [value for i in indices for value in group[int(i)]['retained']]
        b = [value for i in indices for value in group[int(i)]['release']]
        return _ratio(_p95(a), _p95(b))

    peer_boot = [pooled_ratio(peers, sample) for sample in samples]
    chat_boot = [pooled_ratio(chats, sample) for sample in samples]
    peer_point = pooled_ratio(peers, range(len(blocks)))
    chat_point = pooled_ratio(chats, range(len(blocks)))
    return dict(status='estimated', blocks=len(blocks),
                release_difference=float(np.mean(diff_release)),
                native_difference=float(np.mean(diff_native)),
                release_lower=float(np.quantile(boot[0], .05)),
                native_lower=float(np.quantile(boot[1], .05)),
                peer_p95_ratio=peer_point, peer_p95_ratio_upper=_p95(peer_boot),
                chat_p95_ratio=chat_point, chat_p95_ratio_upper=_p95(chat_boot))


def project_joint_power(blocks, future_blocks, claim, *, outer=500, inner=1000, seed=90421):
    """Conditional block-resampling projection, including both latency guards.

    This estimates power under the empirical pilot distribution; it is not a
    guarantee about future schedules. Each simulation resamples whole matched
    blocks, then recomputes one-sided cluster-bootstrap bounds. Degenerate or
    nonfinite synthetic samples fail the gate rather than report false power.
    """
    if claim not in ('framework', 'performance_lead') or future_blocks < 4 or outer < 100 or inner < 100:
        raise ValueError('invalid claim, future block count, or simulation count')
    initial = paired_estimates(blocks, resamples=inner, seed=seed)
    if initial['status'] != 'estimated':
        return dict(status='indeterminate', reason=initial['reason'], projected_joint_power=None)
    if claim == 'framework' and initial['release_difference'] <= .05:
        return dict(status='stop',
                    reason='pilot retained-state difference is not above five points; power was not simulated',
                    projected_joint_power=None)
    rng = np.random.default_rng(seed + 1)
    passed = 0
    for trial in range(outer):
        indices = rng.integers(0, len(blocks), size=future_blocks)
        # A sampled schedule represents a new independent block in the
        # projected experiment; original IDs must not masquerade as uniqueness.
        synthetic = [dict(blocks[int(index)], block=i) for i, index in enumerate(indices)]
        estimate = paired_estimates(synthetic, resamples=inner, seed=seed + trial + 2)
        if estimate['status'] != 'estimated':
            continue
        release_ok = estimate['release_lower'] > .05
        native_ok = estimate['native_lower'] > (-.05 if claim == 'framework' else .05)
        guard_ok = estimate['peer_p95_ratio_upper'] <= 1.10 and estimate['chat_p95_ratio_upper'] <= 1.10
        passed += bool(native_ok and guard_ok and (release_ok if claim == 'framework' else True))
    return dict(status='estimated', claim=claim, future_blocks=future_blocks,
                projected_joint_power=passed / outer, successful_simulations=passed,
                simulations=outer, inner_resamples=inner, seed=seed)


def confirmation_gate(*, correct, closed, traces, resources, wire, resident_chat, paired_blocks,
                      projected_joint_power, estimated_confirmation_seconds):
    """Fail closed unless every independently measured prerequisite exists."""
    checks = dict(exact_outputs=correct is True, close_receipts=closed is True,
                  mechanism_traces=traces is True, memory_samples=resources is True,
                  wire_bytes=wire is True, resident_chat=resident_chat is True, paired_blocks=paired_blocks >= 4,
                  joint_power=(projected_joint_power is not None and
                               math.isfinite(projected_joint_power) and projected_joint_power >= .80),
                  budget=(estimated_confirmation_seconds is not None and
                          math.isfinite(estimated_confirmation_seconds) and
                          0 < estimated_confirmation_seconds <= 21600))
    return dict(confirmation_released=all(checks.values()), checks=checks)
