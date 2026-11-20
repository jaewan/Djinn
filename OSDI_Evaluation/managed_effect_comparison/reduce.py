"""Strict complete-matrix performance reduction over shared evidence gates."""
import argparse
import json
from pathlib import Path
import statistics

from .validation import ARMS, validate_runs


def summarize(runs):
    """Consume immutable ValidatedRun records produced by the shared validator."""
    grouped = {}
    for run in runs:
        medians = {arm: statistics.median(value for name, value in run.timings if name == arm)
                   for arm in ARMS}
        grouped.setdefault((run.size, run.writes), []).append(dict(
            seed=run.seed, medians_ms=medians, djinn_over_ray=medians['djinn'] / medians['ray']))
    cells = []
    for (size, writes), repetitions in sorted(grouped.items()):
        cells.append(dict(size=size, writes=writes, repetitions=repetitions,
            median_of_run_medians_ms={arm: statistics.median(r['medians_ms'][arm] for r in repetitions)
                                     for arm in ARMS},
            ratio_range=[min(r['djinn_over_ray'] for r in repetitions),
                         max(r['djinn_over_ray'] for r in repetitions)]))
    return dict(scope='current managed groups vs independent Ray; resident successful N=1 transactions',
                measured_transactions=480, warmup_transactions=72, cells=cells)


def reduce_runs(runs, *, source=None):
    """Validate report contents; use the CLI/auditor for archive/acquisition proof.

    Missing historical profile fields require a source returned by verify_archive.
    New reports must explicitly state profile=false.
    """
    return summarize(validate_runs(runs, source=source))


def main():
    from .audit import validate_packet
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, help='optional new output file outside the packet')
    args = parser.parse_args()
    runs, _, _ = validate_packet(args.directory)
    rendered = json.dumps(summarize(runs), indent=2) + '\n'
    if args.output is not None:
        from .validation import require
        require(not args.output.resolve().is_relative_to(args.directory.resolve()),
                'output must be outside the frozen packet')
        with args.output.open('x') as output:
            output.write(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
