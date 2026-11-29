"""E0: owned-tree teardown is bounded, identity-checked and honestly reported.

The previous guard sampled `gpu_pids() & owned` once, immediately after the
leader returned, and called the result cleanup. That is not a completion fence:
a successful leader can leave a child that still holds a CUDA context, and an
empty PID list observed one moment later says nothing about the moment before.
`owned` was also a bare set of PID numbers, so a reused PID both laundered a
foreign GPU process into the owned set and made it a candidate for signalling.
"""
import unittest
from unittest import mock

from OSDI_Evaluation.resubmission_replay.capacity_a40.guard import (
    MonitorUnavailable,
    bounded_teardown,
    owned_alive,
    violation,
)


class Clock:
    """Deterministic time: sleeping is the only thing that advances it."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def scripted(*observations):
    """Return each observation once, then repeat the last one forever."""
    state = {'i': 0}

    def probe(*args, **kwargs):
        i = min(state['i'], len(observations) - 1)
        state['i'] += 1
        value = observations[i]
        if isinstance(value, Exception):
            raise value
        return set(value)
    return probe


def run(owned={1: 1.0}, processes=(()), contexts=(()), deadline_s=10, escalate=None):
    clock = Clock()
    return bounded_teardown(
        owned=owned, pgid=1, deadline_s=deadline_s,
        gpu_pids_fn=scripted(*contexts), alive_fn=scripted(*processes),
        monotonic=clock.monotonic, sleep=clock.sleep, escalate=escalate,
    )


class TeardownTests(unittest.TestCase):
    def test_already_clean_capture_clears_immediately(self):
        report = run(processes=[set()], contexts=[set()])
        self.assertTrue(report['cleared'])
        self.assertEqual(report['initial_processes'], [])
        self.assertEqual(report['final_gpu_contexts'], [])
        self.assertIsNone(report['monitor_error'])

    def test_surviving_descendant_is_waited_for_and_still_recorded(self):
        """The leader is gone; a child is not. Waiting is allowed, hiding is not."""
        report = run(processes=[{7}, {7}, set()], contexts=[set()])
        self.assertTrue(report['cleared'])
        # Preserved: this capture did not start clean.
        self.assertEqual(report['initial_processes'], [7])
        self.assertEqual(report['final_processes'], [])
        self.assertGreater(report['waited_s'], 0)

    def test_delayed_gpu_context_disappearance_is_recorded_not_erased(self):
        # 7 must be an owned PID: only contexts held by our own tree count.
        report = run(owned={1: 1.0, 7: 2.0}, processes=[set()],
                     contexts=[{7}, {7}, set()])
        self.assertTrue(report['cleared'])
        self.assertEqual(report['initial_gpu_contexts'], [7])
        self.assertEqual(report['final_gpu_contexts'], [])

    def test_context_that_never_clears_fails_within_the_deadline(self):
        report = run(owned={1: 1.0, 7: 2.0}, processes=[set()],
                     contexts=[{7}], deadline_s=4)
        self.assertFalse(report['cleared'])
        self.assertEqual(report['final_gpu_contexts'], [7])
        self.assertLessEqual(report['waited_s'], 4 + 0.5)

    def test_escalation_targets_the_group_only_and_is_reported(self):
        signalled = []
        report = run(processes=[{7}], contexts=[set()], deadline_s=4,
                     escalate=lambda pgid, pids: signalled.append((pgid, pids)))
        self.assertTrue(report['escalated'])
        self.assertEqual([pgid for pgid, _ in signalled], [1])
        self.assertFalse(report['cleared'])

    def test_no_escalation_when_the_tree_clears_on_its_own(self):
        signalled = []
        report = run(processes=[{7}, set()], contexts=[set()], deadline_s=10,
                     escalate=lambda pgid, pids: signalled.append(pgid))
        self.assertTrue(report['cleared'])
        self.assertFalse(report['escalated'])
        self.assertEqual(signalled, [])

    def test_unreadable_monitor_at_first_probe_is_failure_not_cleanliness(self):
        report = run(processes=[set()],
                     contexts=[MonitorUnavailable('nvidia-smi timed out')])
        self.assertFalse(report['cleared'])
        self.assertIn('nvidia-smi', report['monitor_error'])
        # Unknown, explicitly: not an empty list that reads as clean.
        self.assertIsNone(report['initial_gpu_contexts'])

    def test_unreadable_monitor_mid_wait_is_failure(self):
        report = run(processes=[{7}, set()],
                     contexts=[{7}, MonitorUnavailable('probe died')])
        self.assertFalse(report['cleared'])
        self.assertIn('probe died', report['monitor_error'])
        self.assertIsNone(report['final_gpu_contexts'])

    def test_partial_launch_with_no_owned_process_still_checks_contexts(self):
        """A run that died during launch is not automatically clean."""
        report = run(owned={1: 1.0}, processes=[set()], contexts=[{1}], deadline_s=2)
        self.assertFalse(report['cleared'])
        self.assertEqual(report['initial_gpu_contexts'], [1])


class OwnershipIdentityTests(unittest.TestCase):
    def test_reused_pid_is_not_owned(self):
        owned = {42: 100.0}
        with mock.patch(
            'OSDI_Evaluation.resubmission_replay.capacity_a40.guard.process_identity',
            return_value=999.0,
        ):
            self.assertEqual(owned_alive(owned), set())

    def test_live_owned_pid_is_owned(self):
        owned = {42: 100.0}
        with mock.patch(
            'OSDI_Evaluation.resubmission_replay.capacity_a40.guard.process_identity',
            return_value=100.0,
        ):
            self.assertEqual(owned_alive(owned), {42})

    def test_exited_pid_is_not_owned(self):
        owned = {42: 100.0}
        with mock.patch(
            'OSDI_Evaluation.resubmission_replay.capacity_a40.guard.process_identity',
            return_value=None,
        ):
            self.assertEqual(owned_alive(owned), set())

    def test_a_reused_pid_running_on_the_gpu_reads_as_foreign(self):
        """The control that matters: reuse must not launder a stranger.

        `foreign = gpu_pids() - owned_alive(owned)` in the monitoring loop.
        """
        owned = {42: 100.0}
        with mock.patch(
            'OSDI_Evaluation.resubmission_replay.capacity_a40.guard.process_identity',
            return_value=999.0,
        ):
            foreign = {42} - owned_alive(owned)
        self.assertEqual(foreign, {42})
        self.assertIsNotNone(violation(20 * 2**30, 0, 0, foreign))


if __name__ == '__main__':
    unittest.main()
