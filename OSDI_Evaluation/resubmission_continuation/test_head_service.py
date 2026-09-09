import json
from pathlib import Path
from head_service import groups


def test_both_schedules_cover_exact_head_map_once_without_fake_work():
    protocol = json.loads(Path(__file__).with_name('head_patching_protocol.json').read_text())
    for schedule in ('layer', 'all'):
        batches = groups(protocol, {'split': 'development'}, {}, schedule)
        patches = [patch for _, batch in batches for patch in batch]
        assert patches == [[[layer, head]] for layer in range(12) for head in range(12)]
        assert len(batches) == (12 if schedule == 'layer' else 1)
    selection = {'selected': [[8, 10], [8, 6], [7, 9]], 'deepest': [[11, 8]], 'random': [[0, 10]]}
    for schedule in ('layer', 'all'):
        assert groups(protocol, {'split': 'confirmation'}, selection, schedule) == [
            ('confirmation', [selection[key] for key in ('selected', 'deepest', 'random')] + [[]])]
