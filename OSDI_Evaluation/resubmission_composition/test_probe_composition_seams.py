"""Reducer mutation tests; these do not certify the production lifecycle."""
import copy
import unittest
from probe_composition_seams import assess


def fixture():
    one = dict(store_version=0, adoption_version_argument=0, reports=1, stored_mean=0.0,
               stale_borrow_rejected=False, entries_after_close=0, hooks_after_context=0)
    two = dict(one, store_version=1, reports=2, stored_mean=1.0, stale_borrow_rejected=True,
               report_versions=[None, None])
    before = dict(entries_before_close=0, expected_exception_observed=True,
                  entries_after_close=0, hooks_after_context=0)
    normal = dict(guard_held_during_compute=True, worker_finished_at_cleanup=True, worker_timed_out=False,
                  guard_free_after_cleanup=True, worker_done_at_observation=True,
                  second_guard_before_worker_finish=False)
    cancelled = dict(normal, worker_done_at_observation=False, handler_done_before_release=True,
                     guard_locked_at_observation=False, second_guard_before_worker_finish=True)
    return dict(cuda_initialized=False, executor_shutdown_complete=True, capture=dict(one=one, two=two),
                failure=dict(before=before, after=dict(before, entries_before_close=1)),
                handler=dict(normal=normal, cancelled=cancelled))


class ReducerTest(unittest.TestCase):
    def test_known_findings_are_not_correctness_pass(self):
        verdict = assess(fixture())
        self.assertTrue(verdict['diagnostic_confirmation'])
        self.assertFalse(verdict['runtime_correctness_qualified'])
        self.assertFalse(verdict['application_or_gpu_qualified'])

    def test_mutations_discriminate_findings_and_controls(self):
        mutations = [
            (('capture', 'two', 'adoption_version_argument'), 1),
            (('capture', 'two', 'stale_borrow_rejected'), False),
            (('capture', 'two', 'reports'), 1),
            (('failure', 'after', 'entries_before_close'), 0),
            (('failure', 'after', 'entries_after_close'), 1),
            (('failure', 'after', 'hooks_after_context'), 1),
            (('handler', 'cancelled', 'second_guard_before_worker_finish'), False),
            (('handler', 'cancelled', 'worker_done_at_observation'), True),
            (('handler', 'cancelled', 'worker_finished_at_cleanup'), False),
            (('handler', 'normal', 'guard_held_during_compute'), False),
            (('capture', 'one', 'stale_borrow_rejected'), True),
            (('failure', 'before', 'expected_exception_observed'), False),
            (('cuda_initialized',), True),
        ]
        for keys, value in mutations:
            with self.subTest(keys=keys):
                data = copy.deepcopy(fixture())
                target = data
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                self.assertFalse(assess(data)['diagnostic_confirmation'])

    def test_missing_groups_refused(self):
        for key in ('capture', 'failure', 'handler', 'cuda_initialized'):
            with self.subTest(key=key):
                data = fixture()
                del data[key]
                with self.assertRaises(KeyError):
                    assess(data)


if __name__ == '__main__':
    unittest.main()
