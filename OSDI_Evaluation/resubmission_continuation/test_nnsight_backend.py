"""Executed only in the existing isolated NNsight environment; no GPU."""
import copy
import numpy as np
import unittest
import torch
from fixtures import tiny_model
from nnsight_backend import Service, UPDATES
from nnsight_qualification import native


def check_wrapped_episode_real_skip_and_full_outputs(kind, cut):
    torch.set_num_threads(1)
    model = tiny_model(kind, 7); reference = copy.deepcopy(model)
    clean, ids = [1, 4, 9, 6, 8, 3, 10], [1, 4, 9, 2, 8, 3, 10]
    service = Service(model)
    response = service.episode(dict(owner='A', cut=cut, clean_ids=clean, corrupt_ids=ids))
    _, saved = native(reference, torch.tensor([clean]), cut)
    for index, update in enumerate(UPDATES):
        row = response['replies'][update]
        actual = torch.from_numpy(np.frombuffer(row['logits'], dtype=np.float32).copy()).reshape(row['shape'])
        expected, _ = native(reference, torch.tensor([ids]), cut, saved['hidden'][:, -1:, :], index)
        assert torch.equal(actual, expected)
        assert row['visits'] == list(range(cut + 1, 3))
    assert not service.states and not service.donors
    assert not any(response['replies']['closed'].values())


class BackendTests(unittest.TestCase):
    def test_six_architecture_cut_cases(self):
        for kind in ('gpt2', 'opt'):
            for cut in (0, 1, 2):
                with self.subTest(kind=kind, cut=cut):
                    check_wrapped_episode_real_skip_and_full_outputs(kind, cut)

    def test_foreign_or_closed_handle_refused(self):
        service = Service(tiny_model('opt', 7))
        args = dict(kind='capture', owner='A', cut=1, ids=[1, 4, 9, 2, 8, 3, 10])
        handle = service.execute(args)['handle']
        with self.assertRaises(KeyError): service.execute(dict(kind='park', owner='B', handle=handle))
        service.execute(dict(kind='close', owner='A'))
        with self.assertRaises(KeyError): service.execute(dict(kind='resume', owner='A', handle=handle, update='identity'))


if __name__ == '__main__': unittest.main(verbosity=2)
