"""Demonstrate the exit gate on the preserved real shutdown failure."""
import argparse
from pathlib import Path
from comparison_reduce import reduce_arm
from evidence import snapshot, seal, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = snapshot(args.out)
    audit, producer = reduce_arm(args.capture)
    discriminates = (producer['qualified'] and all(row['passed'] for row in audit['rows'])
                    and not audit['qualified'] and not all(audit['process_checks'].values()))
    write_json(out / 'result.json', {'real_failed_capture_rejected': discriminates,
        'producer_claim': producer['qualified'], 'audit': audit})
    seal(out)
    print({'real_failed_capture_rejected': discriminates, 'process_checks': audit['process_checks']})
    return 0 if discriminates else 2


if __name__ == '__main__': raise SystemExit(main())
