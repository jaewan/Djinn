"""Summarise owned host memory by category. Reports rules; does not pick one.

The second actual70B attempt was refused by the fixed 112 GiB owned-RSS guard at
120,426,921,984 bytes with only 473,083,904 anonymous bytes: the peak was
overwhelmingly file-backed, from reading a mapped checkpoint. That is a fact
about the guard condition, not a demonstration of host exhaustion.

Choosing which of those bytes a comparison should charge is an owner decision
about the common resource envelope, and it must be made prospectively, for both
arms, before another launch. This module therefore computes several candidate
accountings side by side and refuses to emit one "real" usage number. It also
does not read or alter the guard's limit.

Two things that must never be quietly rounded to zero:

* `RssFile` is not synonymous with safely reclaimable memory. Clean, file-backed
  pages are usually evictable, but dirty ones are not, and a page being backed
  by a file says nothing about whether reclaiming it would destroy the run's
  performance or its correctness assumptions.
* `VmLck` does not account for all CUDA-pinned memory. Pages pinned through the
  driver need not appear there, so a small `Locked` reading is not evidence of
  little pinning. Unknown pinning is recorded as unknown.
"""
import argparse
import json
from pathlib import Path

CATEGORIES = ('raw_rss', 'anonymous', 'file_backed', 'shmem', 'locked',
              'private_dirty', 'private_clean', 'shared_dirty', 'shared_clean',
              'pss', 'swap')

_STATUS = dict(raw_rss='VmRSS', anonymous='RssAnon', file_backed='RssFile',
               shmem='RssShmem', locked='VmLck', swap='VmSwap')
_ROLLUP = dict(private_dirty='Private_Dirty', private_clean='Private_Clean',
               shared_dirty='Shared_Dirty', shared_clean='Shared_Clean', pss='Pss')


def categorize(row):
    """Sum one observation across the owned tree.

    `missing` names every category some owned process could not report. A
    category with missing contributors is a lower bound, and is labelled so --
    partial sums must not be compared against a limit as if they were complete.
    """
    totals = {name: 0 for name in CATEGORIES}
    missing, processes = set(), row.get('processes') or []
    for process in processes:
        fields, rollup = process.get('fields') or {}, process.get('rollup') or {}
        for name, key in _STATUS.items():
            if key in fields:
                totals[name] += fields[key]
            else:
                missing.add(name)
        for name, key in _ROLLUP.items():
            if key in rollup:
                totals[name] += rollup[key]
            else:
                missing.add(name)
    return dict(time_ns=row.get('time_ns'), processes=len(processes),
                totals=totals, incomplete=sorted(missing),
                host=row.get('host') or {})


def accountings(totals, incomplete):
    """Candidate rules for "what this run costs the host", each named.

    None of these is authoritative. They exist so that a prospective envelope
    can be chosen with the difference between them visible, rather than by
    discovering after a refusal that the number happened to be mostly mapped
    file pages.
    """
    clean_file = totals['shared_clean'] + totals['private_clean']
    missing = set(incomplete)

    def rule(value, *inputs):
        """A rule is reported only when every category it needs was measured.

        Emitting a number computed from absent readings is how "unmeasured"
        becomes "zero": with no smaps_rollup, Pss sums to 0 and
        rss_less_clean_file_pages equals raw RSS, which reads as "nothing is
        reclaimable" when the truth is that nobody looked.
        """
        if missing.intersection(inputs):
            return dict(bytes=None, complete=False,
                        unmeasured=sorted(missing.intersection(inputs)))
        return dict(bytes=value, complete=True, unmeasured=[])

    rules = {
        # What the current work-order limit actually measures.
        'raw_owned_rss': rule(totals['raw_rss'], 'raw_rss'),
        # Anonymous plus dirty pages: what the host cannot simply drop.
        'irreclaimable_lower_bound': rule(
            totals['anonymous'] + totals['private_dirty'] + totals['shared_dirty'],
            'anonymous', 'private_dirty', 'shared_dirty'),
        # Proportional set size, which charges shared pages once across the tree.
        'proportional_pss': rule(totals['pss'], 'pss'),
        # Raw RSS less pages the kernel reports clean. An UPPER bound on what
        # could be reclaimed, not a promise that reclaiming them is safe or free.
        'rss_less_clean_file_pages': rule(
            max(0, totals['raw_rss'] - clean_file),
            'raw_rss', 'shared_clean', 'private_clean'),
    }
    caveats = [
        'RssFile and clean pages are not equivalent to safely reclaimable memory',
        'VmLck does not account for all CUDA-pinned memory; pinning is unknown, not zero',
        'no rule here is authoritative: the common envelope is an owner decision',
    ]
    if incomplete:
        caveats.append(
            'some owned processes did not report ' + ', '.join(incomplete)
            + '; every affected total is a lower bound')
    return dict(rules=rules, clean_file_pages=clean_file, caveats=caveats,
                complete=not incomplete)


def _irreclaimable(totals):
    return totals['anonymous'] + totals['private_dirty'] + totals['shared_dirty']


# Each rule's worst case lives at the peak of the quantity that rule is about.
RULE_ANCHORS = {
    'raw_owned_rss': lambda t: t['raw_rss'],
    'irreclaimable_lower_bound': _irreclaimable,
    'proportional_pss': lambda t: t['pss'],
    'rss_less_clean_file_pages': lambda t: max(
        0, t['raw_rss'] - t['shared_clean'] - t['private_clean']),
}


def summarize(rows):
    """Peak-by-category summary over a whole observation file.

    Every rule is evaluated at the peak of ITS OWN quantity, not at the
    peak-RSS sample. Those are different moments: in the 2026-09-12 70B
    diagnostic the peak-RSS sample and the peak-irreclaimable sample were 243
    seconds apart. Anchoring everything to peak RSS answers "what else was true
    when RSS was highest", which is the wrong question for a rule whose purpose
    is to bound committed memory -- and the gap matters most in exactly the
    phase this is for, where pinned staging peaks long after the mapped
    checkpoint does.
    """
    samples = [categorize(row) for row in rows]
    if not samples:
        raise ValueError('no host observations to summarise')
    peaks = {name: max(s['totals'][name] for s in samples) for name in CATEGORIES}
    at_peak_rss = max(samples, key=lambda s: s['totals']['raw_rss'])
    incomplete = sorted({c for s in samples for c in s['incomplete']})
    available = [s['host'].get('available') for s in samples
                 if isinstance(s['host'].get('available'), int)]

    rules, anchors, caveats = {}, {}, None
    for name, quantity in RULE_ANCHORS.items():
        anchor = max(samples, key=lambda s: quantity(s['totals']))
        # Two different questions, both worth answering separately:
        #   complete     -- could this number be computed at its anchor sample?
        #   peak_certain -- was every input measured in EVERY sample, so that
        #                   this really is the peak and not just the highest
        #                   value among the samples that happened to report?
        # A category with a gap anywhere can hide a higher true peak, so a
        # transient unreadable child weakens the peak claim even when the
        # anchor sample itself is complete.
        computed = accountings(anchor['totals'], anchor['incomplete'])
        entry = dict(computed['rules'][name])
        strict = accountings(anchor['totals'], incomplete)['rules'][name]
        entry['peak_certain'] = strict['complete']
        entry['unmeasured_in_some_sample'] = strict['unmeasured']
        rules[name] = entry
        anchors[name] = anchor['time_ns']
        caveats = computed['caveats'] if caveats is None else caveats
    return dict(schema='capacity-host-accounting/2', samples=len(samples),
                peaks=peaks, at_peak_raw_rss=at_peak_rss,
                rules=rules, rule_anchor_time_ns=anchors, caveats=caveats,
                complete=all(r['complete'] for r in rules.values()),
                min_host_available=min(available) if available else None,
                incomplete_any_sample=incomplete)


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--observations', type=Path, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    result = summarize(load(a.observations))
    if a.out:
        with a.out.open('x') as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
