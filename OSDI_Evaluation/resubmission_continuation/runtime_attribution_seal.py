"""Verify the CPU census captures and preserve their exact installed providers."""
import argparse
import json
from pathlib import Path

from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prefix = REPO / 'artifacts/resubmission/20260908_r9m_runtime_'
    suffixes = ('tests_d_v1', 'tests_nn_v1', 'tests_nn_v2', 'census_d_v1',
                'census_nn_v1', 'census_d_b12_v1', 'census_nn_b12_v1')
    records, providers, rows = [], {}, []
    for suffix in suffixes:
        capture = Path(str(prefix) + suffix)
        verify(capture)
        command = json.loads((capture / 'command.json').read_text())
        expected_exit = 1 if suffix == 'tests_nn_v1' else 0
        if command['returncode'] != expected_exit:
            raise ValueError('unexpected command result: ' + suffix)
        if suffix.startswith('census_'):
            row = json.loads((capture / 'stdout.log').read_text())
            provider = Path(row['source'])
            if digest(provider) != row['source_sha256']:
                raise ValueError('installed provider drifted: ' + str(provider))
            if row['cuda_initialized'] or not row['state_unchanged'] or not row['census_output_exact_to_uninstrumented']:
                raise ValueError('invalid CPU census: ' + suffix)
            providers[provider] = row['source_sha256']
            rows.append(row)
        records.append(dict(capture=str(capture), manifest_sha256=digest(capture / 'manifest.json'),
                            command=command))
    if len(providers) != 2 or len(rows) != 4 or len({row['state_sha256'] for row in rows}) != 1:
        raise ValueError('provider pair/state identity incomplete')
    if {(row['transformers'], row['batch'], row['length']) for row in rows} != {
            (version, batch, 13) for version in ('4.44.2', '5.15.0') for batch in (1, 12)}:
        raise ValueError('census cell set incomplete')
    out = snapshot(args.out, providers)
    source_manifest = json.loads((out / 'source_manifest.json').read_text())
    for provider, expected in providers.items():
        entry, = [entry for entry in source_manifest['files'] if entry['original'] == str(provider)]
        if digest(out / entry['file']) != expected:
            raise ValueError('provider copy does not match executed census')
    write_json(out / 'summary.json', dict(schema='r9m-provider-census-custody/1',
               inputs=records, providers={str(path): sha for path, sha in providers.items()},
               census_cells=4, tests_each_environment=4,
               interpretation='Different CPU provider graphs; no GPU/service latency attribution'))
    seal(out)
    verify(out)
    print(json.dumps(dict(capture=str(out), verified_inputs=len(records), copied_providers=len(providers))))


if __name__ == '__main__':
    main()
