"""Read-only packet audit, including the original source-frozen 2026-09-26 format.

python -m OSDI_Evaluation.managed_effect_comparison.audit PACKET [--checkout ROOT]
Reports go to stdout (or an explicitly requested external file), never into PACKET.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .validation import EvidenceError, read_json, require, validate_runs, verify_archive


def validate_packet(directory):
    directory = Path(directory)
    source = verify_archive(directory)
    paths = sorted((directory / 'runs').glob('*/result.json'))
    raw = [read_json(path) for path in paths]
    validated = validate_runs(raw, source=source)
    acquisition = read_json(directory / 'ACQUISITION.json')
    require(type(acquisition) is list and len(acquisition) == len(paths),
            'incomplete acquisition record')
    cells = {}
    try:
        for entry in acquisition:
            require(type(entry['cell']) is str and entry['cell'] not in cells,
                    'duplicate acquisition cell')
            require(type(entry['returncode']) is int and entry['returncode'] == 0
                    and entry['source_unchanged'] is True, 'failed/source-changed acquisition')
            cells[entry['cell']] = entry
        require(set(cells) == {path.parent.name for path in paths},
                'acquisition/result cell mismatch')
        processes = []
        for path, run, checked in zip(paths, raw, validated):
            require(path.parent.name == f'{checked.seed}_{checked.size}_{checked.writes}',
                    'cell directory/config identity mismatch')
            require(read_json(path.parent / 'config.json') == run['config'],
                    'config/result mismatch')
            require(read_json(path.parent / 'client.json') == run['client'],
                    'raw client/result mismatch')
            process = read_json(path.parent / 'process.json')
            require(process['worker_pid'] == run['worker_pid'], 'supervisor PID mismatch')
            require(not process['worker_environment'].get('DJINN_REMOTE_TENSOR_PROFILE_DIR'),
                    'profiling enabled in performance worker environment')
            matches = re.findall(r'WORKER_GENERATION_READY.*?pid=(\d+)',
                                 (path.parent / 'worker.log').read_text())
            require(len(matches) == 1, 'missing/ambiguous worker generation log')
            actual = int(matches[0])
            pids = (actual, run['worker_pid'], process['provisioner_pid'],
                    run['actor']['actor_pid'], run['client']['pid'])
            require(all(type(pid) is int and pid > 0 for pid in pids) and len(set(pids)) == 5,
                    'process separation not corroborated')
            processes.append(dict(cell=path.parent.name, execution_worker_pid=actual,
                                  supervisor_pid=run['worker_pid']))
    except (KeyError, TypeError, OSError) as error:
        raise EvidenceError(f'malformed acquisition evidence: {error}') from error
    return validated, source, processes


def audit_packet(directory, *, checkout=None):
    from .reduce import summarize
    runs, source, processes = validate_packet(directory)
    result = dict(archive_verified=True, complete_matrix=True,
                  profile_adapter='original_20260926' if source.legacy_profile_adapter else 'explicit',
                  source_files=len(source.hashes), process_identity=processes,
                  summary=summarize(runs))
    if checkout is not None:
        # Divergence is descriptive, not a retrospective acquisition failure.
        different = []
        for name, digest in source.hashes:
            path = Path(checkout) / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                different.append(name)
        result['current_checkout_differences'] = different
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--checkout', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_packet(args.directory, checkout=args.checkout), indent=2))


if __name__ == '__main__':
    main()
