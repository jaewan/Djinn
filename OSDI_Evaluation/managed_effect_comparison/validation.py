"""Shared, CPU-only evidence gates. No production runtime imports or GPU calls."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import tarfile

ARMS = ('djinn', 'ray')
EXPECTED_CELLS = frozenset((size, writes, seed) for size in (512, 1024)
                           for writes in (1, 12) for seed in (92601, 92602, 92603))
# This archived harness predates --profile and wrote no profile config field.
# Only its exact verified source authorizes the historical missing-field adapter.
LEGACY_RUN = 'OSDI_Evaluation/managed_effect_comparison/run.py'
LEGACY_RUN_SHA256 = '889c6c4519dc1dff61484dd06aa3450c470303b929c7517b54fab86345913969'


class EvidenceError(ValueError):
    """Evidence does not meet the declared campaign contract."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f'{path}: duplicate JSON key {key!r}')
            result[key] = value
        return result
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=unique)
    except (OSError, json.JSONDecodeError) as error:
        raise EvidenceError(f'{path}: {error}') from error


@dataclass(frozen=True)
class VerifiedSource:
    hashes: tuple[tuple[str, str], ...]

    @property
    def legacy_profile_adapter(self):
        return dict(self.hashes).get(LEGACY_RUN) == LEGACY_RUN_SHA256


def verify_archive(directory):
    """Verify exact regular-file membership and hashes without extracting code."""
    directory = Path(directory)
    manifest = read_json(directory / 'SOURCE_MANIFEST.json')
    require(type(manifest) is dict and bool(manifest), 'invalid source manifest')
    for name, digest in manifest.items():
        path = PurePosixPath(name)
        require(not path.is_absolute() and '..' not in path.parts
                and str(path) == name and name not in ('', '.')
                and '\\' not in name, f'unsafe manifest member: {name}')
        require(type(digest) is str and re.fullmatch('[0-9a-f]{64}', digest),
                f'invalid source digest: {name}')
    seen = set()
    try:
        with tarfile.open(directory / 'source.tar.gz', 'r:*') as archive:
            for member in archive:
                require(member.name in manifest and member.name not in seen,
                        f'unexpected/duplicate archive member: {member.name}')
                require(member.isfile(), f'nonregular archive member: {member.name}')
                seen.add(member.name)
                source = archive.extractfile(member)
                require(source is not None, f'unreadable archive member: {member.name}')
                digest = hashlib.sha256()
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                require(digest.hexdigest() == manifest[member.name],
                        f'archive source mismatch: {member.name}')
    except (OSError, EOFError, tarfile.TarError) as error:
        raise EvidenceError(f'invalid source archive: {error}') from error
    require(seen == set(manifest), 'incomplete source archive')
    return VerifiedSource(tuple(sorted(manifest.items())))


@dataclass(frozen=True)
class ValidatedRun:
    size: int
    writes: int
    seed: int
    # Immutable rows in actual acquisition order, after every gate passes.
    timings: tuple[tuple[str, float], ...]

    @property
    def key(self):
        return self.size, self.writes, self.seed


def validate_run(run, *, source=None, expected_cells=EXPECTED_CELLS):
    try:
        cfg = run['config']
        key = tuple(cfg[k] for k in ('size', 'writes', 'seed'))
        require(all(type(v) is int for v in key) and key in expected_cells,
                'unexpected campaign cell')
        if 'profile' not in cfg:
            require(source is not None and source.legacy_profile_adapter,
                    'profile field missing without verified historical adapter')
        else:
            require(cfg['profile'] is False, 'performance campaign requires profile=false')
        require(type(cfg['warmup']) is int and cfg['warmup'] == 3
                and type(cfg['trials']) is int and cfg['trials'] == 20
                and run['smoke'] is False, 'invalid trial/warmup/smoke configuration')
        client = run['client']
        require(run['distinct_processes'] is True, 'process separation missing')
        require(client['cuda_initialized'] is False
                and type(client['cuda_device_count']) is int
                and client['cuda_device_count'] == 0, 'client is not GPU-free')
        exact = client['exact']
        require(type(exact) is dict and set(exact) == set(ARMS)
                and all(exact[a] is True for a in ARMS)
                and client['aliases'] is True, 'output/alias oracle failed')
        for inventory, field in ((client['djinn_final_inventory'], 'unique_tensor_bytes'),
                                 (client['ray_final_inventory'], 'handles'),
                                 (client['ray_final_inventory'], 'sessions')):
            require(type(inventory[field]) is int and inventory[field] == 0,
                    'final backing/handle/session drain failed')
        rows = client['raw']
        require(type(rows) is list and len(rows) == 40, 'incomplete measured requests')
        timings = []
        for iteration in range(20):
            pair = rows[2 * iteration:2 * iteration + 2]
            order = pair[0]['order']
            require(type(order) is list and sorted(order) == sorted(ARMS),
                    'invalid paired arm order')
            require(pair[1]['order'] == order and [row['arm'] for row in pair] == order,
                    'inconsistent paired arm order')
            for row in pair:
                require(type(row['iteration']) is int and row['iteration'] == iteration,
                        'invalid measured iteration order')
                elapsed = row['elapsed_ms']
                require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0,
                        'elapsed_ms must be finite and positive')
                if row['arm'] == 'ray':
                    require(row['staging_primitive'] == 'direct_unique_storage_clone'
                            and type(row['staged_unique_bytes']) is int
                            and row['staged_unique_bytes'] == cfg['size'] ** 2 * 4
                            and type(row['staged_unique_storages']) is int
                            and row['staged_unique_storages'] == 1, 'invalid native staging')
                else:
                    require(type(row['version']) is int
                            and row['version'] == (cfg['warmup'] + iteration + 1) * cfg['writes'],
                            'invalid managed version')
                timings.append((row['arm'], float(elapsed)))
        return ValidatedRun(*key, tuple(timings))
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise EvidenceError(f'malformed run evidence: {error}') from error


def validate_runs(runs, *, source=None, expected_cells=EXPECTED_CELLS):
    validated = tuple(validate_run(run, source=source, expected_cells=expected_cells) for run in runs)
    keys = [run.key for run in validated]
    require(len(set(keys)) == len(keys), 'duplicate campaign cell')
    require(set(keys) == expected_cells, 'incomplete campaign matrix')
    return validated


def validate_profile_flushes(summaries, expected_pids):
    """Diagnostic-only gate: each emitter must flush, outside measured timing."""
    require(type(summaries) is list, 'missing diagnostic flush summaries')
    require(type(expected_pids) in (list, tuple, set, frozenset)
            and bool(expected_pids)
            and all(type(pid) is int and pid > 0 for pid in expected_pids),
            'invalid expected emitter identities')
    expected = set(expected_pids)
    require(len(expected) == len(expected_pids), 'duplicate expected emitter identities')
    seen = set()
    for summary in summaries:
        try:
            pid = summary['pid']
            require(type(pid) is int and pid in expected and pid not in seen,
                    'unexpected/duplicate diagnostic emitter')
            seen.add(pid)
            require(summary['configured'] is True and summary['complete'] is True
                    and summary['flush_timed_out'] is False
                    and summary['configuration_changed'] is False,
                    'incomplete diagnostic flush')
            for field in ('accepted_events', 'written_events', 'dropped_events',
                          'failed_events', 'pending_events', 'pending_bytes', 'startup_drops'):
                require(type(summary[field]) is int and summary[field] >= 0,
                        f'invalid diagnostic count: {field}')
            active = summary.get('active_producers', 0)
            require(type(active) is int and active == 0,
                    'diagnostic producers have not quiesced')
            require(summary['written_events'] > 0
                    and summary['accepted_events'] == summary['written_events']
                    and all(summary[f] == 0 for f in ('dropped_events', 'failed_events',
                                                       'pending_events', 'pending_bytes', 'startup_drops')),
                    'diagnostic events lost or pending')
        except (KeyError, TypeError) as error:
            raise EvidenceError(f'malformed diagnostic flush: {error}') from error
    require(seen == expected, 'missing diagnostic emitter flush')
