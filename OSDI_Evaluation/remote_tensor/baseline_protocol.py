"""Baseline-only measurement decisions; never infer an optimization's benefit."""
from __future__ import annotations

import math
import statistics

SCHEMA = 'djinn.planner-baseline/3'
CELLS = ((2, 'off'), (128, 'fx'), (128, 'off'), (2, 'fx'))
WARMUPS = 256
BLOCK_SIZE = 32
BLOCKS = 16
REPEATS = 4
# Resolution targets precede baseline observations and candidate measurements.
# They describe a finite engineering screen, not a confidence interval.
ABS_RESOLUTION_MS = 0.25
REL_RESOLUTION = 0.03
MAX_NOISE_FRACTION = 0.05


def summarize(samples):
    if (len(samples) != BLOCK_SIZE * BLOCKS
            or any(not math.isfinite(x) or x <= 0 for x in samples)):
        raise ValueError('expected exactly 512 positive finite completed turns')
    blocks = [statistics.median(samples[i:i + BLOCK_SIZE])
              for i in range(0, len(samples), BLOCK_SIZE)]
    median = statistics.median(samples)
    # Fixed contiguous windows; no per-run trimming or adaptive warmup.
    quarters = [statistics.median(blocks[i:i + 4]) for i in range(0, BLOCKS, 4)]
    drift = max(quarters) - min(quarters)
    tolerance = max(ABS_RESOLUTION_MS, REL_RESOLUTION * median)
    return dict(median_ms=median, mean_ms=statistics.mean(samples),
                block_medians_ms=blocks, quarter_medians_ms=quarters, drift_ms=drift,
                drift_limit_ms=tolerance, stationary=drift <= tolerance)


def calibrate(runs):
    if len(runs) != REPEATS:
        raise ValueError('exactly four independent worker runs required')
    medians = [run['summary']['median_ms'] for run in runs]
    center = statistics.median(medians)
    resolution = max(ABS_RESOLUTION_MS, REL_RESOLUTION * center)
    spread = max(medians) - min(medians)
    noise_limit = max(ABS_RESOLUTION_MS, MAX_NOISE_FRACTION * center)
    # A nonzero practical floor prevents coincident A/A medians from implying
    # precision. Excess noise refuses qualification rather than widening forever.
    envelope = max(resolution, spread)
    return dict(center_ms=center, resolution_ms=resolution,
                run_medians_ms=medians, spread_ms=spread,
                noise_limit_ms=noise_limit, envelope_ms=envelope,
                qualified=(all(run['summary']['stationary'] for run in runs)
                           and envelope <= noise_limit))


def validate_holdout(calibration, runs):
    if len(runs) != REPEATS:
        raise ValueError('exactly four held-out worker runs required')
    errors = [abs(run['summary']['median_ms'] - calibration['center_ms']) for run in runs]
    return dict(qualified=(calibration['qualified']
                           and all(run['summary']['stationary'] for run in runs)
                           and all(error <= calibration['envelope_ms'] for error in errors)),
                deviations_ms=errors, envelope_ms=calibration['envelope_ms'],
                stationary=[run['summary']['stationary'] for run in runs])
