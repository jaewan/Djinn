"""One predeclared warmed phase attribution run, not an optimization campaign."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from OSDI_Evaluation.resubmission_fleet.idle_signal import public_episode as entry
from OSDI_Evaluation.resubmission_fleet.idle_signal.phase_spans import Spans


async def episode(io, cases, stage):
    adapter = entry.PublicAdapter(io, cases, hints=entry.previous.generation_hints,
        boundary=entry.previous.generation_boundary)
    io.report.update(schema='idle-phase-profile/1', stage='idle-phase-profile', profile=[])
    for name in ('s000', 's001'):
        await adapter.execute(name, 0)
    # Warm placement once, then two fixed observations per session. No chosen
    # fastest sample, no prefetch estimate, no extra device fence.
    for cycle in range(3):
        for name in ('s000', 's001'):
            for phase in ('IO_WAIT', 'COMPUTE'):
                row = dict(agent=name, session_id=adapter.sid(name), cycle=cycle,
                    warmup=cycle == 0, phase=phase, begin_ns=time.monotonic_ns())
                await io.phase(adapter.sid(name), phase)
                row['ack_ns'] = time.monotonic_ns()
                tag = f'profile_{cycle}_{name}_{phase}'
                await io.observe(tag)
                row.update(observation_end_ns=time.monotonic_ns(), observation=tag)
                io.report['profile'].append(row)
    # Supply the ordinary diagnostic reader's selected final placement tags.
    # Each tag comes from another actual transition/observation, not renaming.
    for name in ('s000', 's001'):
        await adapter.park(name)
        await adapter.restore(name)
        await adapter.execute(name, 1)
        await adapter.close(name)
    entry.write_json(io.out / 'profile_client.json', io.report['profile'])


def main():
    worker = len(sys.argv) > 1 and sys.argv[1] == 'worker'
    original_write = entry.write_json
    def write(path, value):
        if Path(path).name == 'scope.json':
            value = dict(value, attribution='warmed-phase-inclusive-cpu/1',
                warmup_cycles=1, measured_cycles=2, performance_comparison=False,
                instrumentation='existing-fence-and-guard-spans/2')
        return original_write(path, value)
    with patch.object(entry, '__file__', str(Path(__file__).resolve())), \
         patch.object(entry, 'acquire_episode', episode), patch.object(entry, 'write_json', write):
        if not worker:
            return entry.main()
        out = Path(sys.argv[sys.argv.index('--out') + 1])
        spans = Spans()
        try:
            with spans.install():
                return entry.main()
        finally:
            original_write(out / 'phase_spans.json', dict(schema='phase-cpu-spans/1', spans=spans.rows,
                added_cuda_fences=False, scope='inclusive CPU wall; allocation/copy/fence/lock may be included; not DMA timing'))


if __name__ == '__main__':
    raise SystemExit(main())
