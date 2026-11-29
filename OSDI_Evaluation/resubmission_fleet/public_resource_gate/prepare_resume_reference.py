"""Prepare the fixed first 8K history on CPU; never loads model weights or CUDA."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from fleet_common import MODEL, REVISION, capture, digest, fixture, seal, write_json


def prepare(out):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    selected = fixture(1, 8192, tokenizer)
    selected.update(fixture_role='pressure_resume', fixture_policy='r9w-pressure-resume-first-case/1',
        selection='Original deterministic r9r-s000 only, selected before any new model execution.')
    out = capture(out, extra=[Path(__file__).resolve()])
    try:
        write_json(out / 'fixture.json', selected)
        write_json(out / 'input_contract.json', dict(schema='r9w-pressure-resume-reference/1',
            model=MODEL, revision=REVISION, fixture_sha256=digest(out / 'fixture.json'),
            cases=1, context_tokens=8192, visits=2, tokens_per_visit=2,
            fp16_repeats=2, fp32_projection='full', fp32_limit_nats=.05,
            historical_80_case_qualification=False, latency_or_throughput_claim=False))
    finally:
        seal(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    prepare(parser.parse_args().out.resolve())
