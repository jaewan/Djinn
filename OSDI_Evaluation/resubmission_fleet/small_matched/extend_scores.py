"""Score every missing actual-history witness; never repeat an acquisition.

Only the main agent launches this CLI on its idle GPU. Selection is CPU-only,
includes whole histories, and refuses any invalid previously acquired score.
This postprocessing helper deliberately is not an acquisition-source revision.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from small_matched import audit, reduce, run as launch
from small_matched.lineage import Seals, S_SOURCES, check_source_subset
from fleet_common import capture, digest, identity, seal, verify, write_json
from r9s_histories import extract_sealed
from r9s_oracle import canonical_histories, prepare_histories
from quick_pilot.monitor import Config, run as monitored_run
from resource_lifecycle.audit import monitor_facts

read, require = launch.read, launch.require


def missing_histories(histories, sources):
    """Select all rows with any absent exact prefix/token pair; keep worst ties."""
    checked, book = reduce.score_book(sources, audit.oracle_lineage())
    require(checked['valid'], 'known oracle source is invalid/nonfinite/outside 0.05 nats')
    rows, missing, covered = canonical_histories(histories), [], []
    selected = set()
    for index, history in enumerate(prepare_histories(histories)):
        for position, (prefix, token) in enumerate(zip(history['prefix_sha256s'], history['target_ids'], strict=True)):
            item = {'id': history['id'], 'visit': position // 2, 'step': position % 2,
                    'prefix_sha256': prefix, 'target_id': token}
            witnesses = book.get((prefix, token), [])
            if witnesses:
                regrets = [w['regret_nats'] for w in witnesses]
                require(all(type(r) in (int, float) and 0 <= r <= .05 for r in regrets),
                        'known numerical violation cannot be replaced with another score')
                covered.append(dict(item, witnesses=len(witnesses), worst_regret_nats=max(regrets)))
            else:
                missing.append(item)
                selected.add(index)
    return {'rows': [row for index, row in enumerate(rows) if index in selected],
            'missing': missing, 'covered': covered, 'offered_positions': 4 * len(rows),
            'reason': 'all whole histories containing any absent exact prefix/token witness; no success filtering'}


def bound_histories(outer, histories_capture, seals):
    outer, histories_capture = outer.resolve(), histories_capture.resolve()
    require(outer.parent == launch.ROOT, 'selected R9-X acquisition required')
    acquisition = outer / 'acquisition'
    for root in (outer, acquisition, histories_capture, launch.NATIVE):
        seals.check(root)
    selected = read(outer / 'result.json')
    require(selected.get('arm') in ('incumbent_lmcache', 'incumbent_none')
            and selected.get('stage') == selected['arm'] and selected.get('acquisition_completed') is True,
            'completed incumbent acquisition required')
    require(selected['frozen_sources'] == launch.freeze(), 'acquisition sources changed')
    launch.source_bound(outer, selected['frozen_sources'])
    require(read(outer / 'source_check.json') == {'unchanged': True, 'changed': []}, 'acquisition source drift')
    require(launch.cpu_gate(Path(selected['cpu_gate']['capture']), selected['frozen_sources']) == selected['cpu_gate'],
            'original CPU gate differs')
    status = read(outer / 'worker.status.json')
    require(status == selected['monitor'] and monitor_facts(status, audit.lines(outer / 'worker.events.jsonl'))['monitor_valid'],
            'original acquisition monitor failed')
    check_source_subset(histories_capture, read(histories_capture / 'source_manifest.json'), S_SOURCES)
    fresh = extract_sealed('incumbent', launch.NATIVE / 'fixture.json', acquisition)
    require(identity(fresh) == identity(read(histories_capture / 'histories.json')),
            'saved histories differ from full fresh acquisition extraction')
    require(len(fresh['rows']) == 80 and fresh['offered_cases'] == 80, 'full80 history required')
    return selected, fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--histories', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.out.resolve().parent == launch.ROOT, 'fresh selected R9-X output required')
    sources = [*launch.sources(), Path(__file__), HERE / 'test_extend_scores.py']
    frozen = {str(p.resolve()): digest(p) for p in sources}
    out = capture(args.out.resolve(), extra=[*sources, args.histories / 'histories.json',
        args.capture / 'result.json', args.capture / 'acquisition/client_report.json', launch.NATIVE / 'fixture.json'])
    result = {'schema': 'r9x-score-extension/1', 'qualified': False,
              'acquisition_rerun': False, 'full_arm_reaudit_required': True, 'scientific_verdict': 'NARROW'}
    originals = Seals()
    try:
        launch.source_bound(out, frozen)
        selected, histories = bound_histories(args.capture, args.histories, originals)
        roots = [launch.ORACLE, audit.SROOT / ('fp32_' + selected['arm'] + '_workload_8192_v2')]
        score_sources, receipts = [], []
        for root in roots:
            originals.check(root)
            source, receipt = audit.load_scores(root)
            score_sources.append(source)
            receipts.append(receipt)
        selection = missing_histories(histories, score_sources)
        write_json(out / 'selection.json', selection)
        require(selection['offered_positions'] == 320 and bool(selection['missing']),
                'no missing witness; another scoring run is not authorized')
        write_json(out / 'input.json', {'rows': selection['rows']})
        command = [sys.executable, '-B', str(HERE.parent / 'r9s_oracle.py'), '--input', str(out / 'input.json'),
                   '--out', str(out / 'oracle'), '--projection', 'full']
        environment = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        config = Config(timeout=600)
        write_json(out / 'invocation.json', {'command': command, 'environment_overrides': environment,
            'device': launch.device_record(), 'bounds': asdict(config), 'interpreter': sys.executable,
            'python_version': sys.version, 'source_freeze': frozen,
            'original_manifests': originals.manifests, 'score_sources': receipts,
            'scope': 'post-acquisition full-projection FP32 scoring; excluded from all serving timings'})
        originals.finish()
        require(all(digest(Path(path)) == sha for path, sha in frozen.items()), 'source drift before oracle launch')
        status = monitored_run(command, out / 'oracle.log', config=config, extra_env=environment)
        require(read(out / 'oracle.status.json') == status and status.get('command') == command
                and status.get('bounds') == asdict(config), 'oracle monitor command/bounds differ')
        result['monitor'] = monitor_facts(status, audit.lines(out / 'oracle.events.jsonl'))
        require(result['monitor']['monitor_valid'], 'oracle did not finish under the qualified monitor')
        source, receipt = audit.load_scores(out / 'oracle')
        require(canonical_histories(source['histories']) == selection['rows'], 'oracle scored different selected histories')
        coverage = missing_histories(histories, score_sources + [source])
        write_json(out / 'coverage.json', coverage)
        require(coverage['offered_positions'] == len(coverage['covered']) == 320 and not coverage['missing'],
                'all320 exact original-prefix/token witnesses still required')
        result.update(qualified=True, oracle_receipt=receipt, scored_histories=len(selection['rows']),
                      previously_missing_positions=len(selection['missing']), covered_positions=320)
    except BaseException as exc:
        result.update(qualified=False, error=repr(exc))
        write_json(out / 'failure.json', {'error': repr(exc)})
    finally:
        try:
            originals.finish()
            require(all(digest(Path(path)) == sha for path, sha in frozen.items()), 'postprocessing source drift')
            require(set(frozen) == {str(p.resolve()) for p in [*launch.sources(), Path(__file__), HERE / 'test_extend_scores.py']},
                    'postprocessing source inventory drift')
            launch.source_bound(out, frozen)
            result['source_manifests_verified'] = True
        except BaseException as exc:
            result.update(qualified=False, source_manifests_verified=False, source_error=repr(exc))
        result['original_manifests'] = originals.manifests
        write_json(out / 'result.json', result)
        seal(out)
    print(json.dumps({key: result.get(key) for key in ('qualified', 'scored_histories', 'previously_missing_positions', 'error', 'source_error')}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
