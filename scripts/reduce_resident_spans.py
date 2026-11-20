"""Inclusive host spans and separate guard waits; no false additive total."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    trace = json.loads(Path(args.input).read_text())
    if trace['dropped'] or any(r['end_ns'] is None for r in trace['rows']):
        raise ValueError('incomplete observer spans')
    groups = defaultdict(list)
    for row in trace['rows']:
        if row['end_ns'] < row['start_ns']:
            raise ValueError('negative span')
        groups[row['name']].append(row)
    result = {}
    for name, rows in groups.items():
        durations = [(r['end_ns']-r['start_ns'])/1e6 for r in rows]
        entry = {'count': len(rows), 'inclusive_sum_ms': sum(durations), 'inclusive_max_ms': max(durations)}
        if all('granted_ns' in r for r in rows):
            waits = [(r['granted_ns']-r['start_ns'])/1e6 for r in rows]
            holds = [(r['end_ns']-r['granted_ns'])/1e6 for r in rows]
            if min(waits+holds) < 0:
                raise ValueError('invalid guard interval')
            entry.update(wait_sum_ms=sum(waits), wait_max_ms=max(waits),
                         hold_sum_ms=sum(holds), hold_max_ms=max(holds))
        result[name] = entry
    Path(args.output).write_text(json.dumps({'scope': __doc__, 'groups': result}, indent=2))


if __name__ == '__main__':
    main()
