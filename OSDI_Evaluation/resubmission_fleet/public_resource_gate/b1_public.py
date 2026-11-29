"""Fixed-pressure public B1 comparison adapter; original R9-W stages unchanged."""
from __future__ import annotations

import asyncio
import gc
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_contract as spec
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import public_gate as public
from OSDI_Evaluation.resubmission_fleet.public_resource_gate.pressure import PressureGate, primitive


def selection():
    arm = os.environ.get('DJINN_B1_COMPARISON_ARM')
    condition = os.environ.get('DJINN_B1_COMPARISON_CONDITION')
    spec.require(arm in ('djinn_phase', 'djinn_resident') and condition in spec.CONDITIONS,
                 'prospectively selected public arm/condition required')
    return arm, condition


class FixedPressure(PressureGate):
    async def diagnostic(self, command):
        if command['op'] != 'pressure_allocate':
            spec.require(command['op'] in ('pressure_observe', 'pressure_release'), 'adaptive pressure is prohibited')
            return await super().diagnostic(command)
        import torch
        from djinn.server.gpu_serialization import gpu_execution_guard
        from djinn.server.gpu_reservation import get_gpu_reservation_controller
        _, condition = selection()
        size = spec.BALLAST_BYTES if condition == 'pressure' else 0
        controller = get_gpu_reservation_controller()
        entry = {'command': dict(command), 'began_ns': time.monotonic_ns()}
        self.report['commands'].append(entry)
        try:
            async with gpu_execution_guard(phase='b1_fixed_pressure'):
                spec.require(not self._allocation_attempted, 'fixed ballast is one-shot')
                self._allocation_attempted = True
                gc.collect()
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
                before = self._snapshot('fixed_before_allocate', torch, controller)
                spec.require(before['allocated'] + size <= spec.MAX_GPU_BYTES, 'fixed ballast exceeds live GPU cap')
                remaining = size
                while remaining:
                    chunk = min(remaining, spec.GIB)
                    free, _ = torch.cuda.mem_get_info(0)
                    spec.require(free - chunk >= 256 * 1024 ** 2, 'fixed ballast spends physical reserve')
                    with controller.reservation(phase='b1_fixed_ballast', required_bytes=chunk, device=0):
                        value = torch.empty(chunk, dtype=torch.uint8, device='cuda:0')
                        value[0], value[-1] = 37, 73
                        self._ballast.append(value)
                        del value
                    remaining -= chunk
                answer = self._snapshot('ballast_allocated', torch, controller)
                spec.require(answer['ballast_bytes'] == size, 'fixed ballast ownership differs')
                self.report.update(allocated=True, prepared=True,
                    plan={'fixed_ballast_bytes': size, 'condition': condition, 'adaptive_calibration': False})
            entry['completed'] = True
            return primitive(answer)
        except Exception as exc:
            entry['error'] = repr(exc)
            self.report['failure'] = {'command': command['op'], 'error': repr(exc)}
            raise
        finally:
            entry['ended_ns'] = time.monotonic_ns()
            self._save()


class Extension(public.GateExtension):
    def __init__(self, out, stage):
        arm, _ = selection()
        super().__init__(out, stage, shutdown_copy_inventory=spec.public_shutdown_copy_inventory(arm))
        self.pressure = FixedPressure(out)


async def acquire(io, case, **_):
    arm, condition = selection()
    io.report.update(comparison_schema='b1-public-comparison/1', comparison_arm=arm,
                     comparison_condition=condition, blocked=[], offered_work=[])

    async def attempt(name, visit, previous=None):
        io.report['offered_work'].append(name + f'.v{visit}')
        try:
            if visit:
                return await public.resume(io, case, name, previous, opted_in=True)
            return await public.first(io, case, name, opted_in=True)
        except Exception:
            row = io.report['rows'][-1]
            # The independent reader must confirm the actual typed resource
            # refusal. Other errors never become expected capacity outcomes.
            decoded = row.get('decoded_responses', [])
            if len(decoded) != 1:
                raise
            receipt = decoded[0]
            # Use the row's public exception only to preserve the outcome here;
            # actual captured response tensors/metrics decide classification.
            if ((name != 'b' and not (visit == 1 and name.startswith('a'))) or
                    receipt.get('status') != 'error' or
                    not str(receipt.get('message', '')).startswith('RESOURCE_EXHAUSTED:') or
                    'ResourceExhaustedError' not in str(row.get('error', ''))):
                raise
            io.report['blocked'].append({'owner': name, 'visit': visit, 'label': row.get('label')})
            return None

    warm = await attempt('warm', 0)
    await attempt('warm', 1, warm)
    await io.close(public.session_id(io.run_id, 'warm'))
    earlier = [await attempt(f'a{i}', 0) for i in range(4)]
    await io.command('fixed_pressure_ready', 'pressure_allocate')
    if arm == 'djinn_phase':
        for i in range(4):
            await io.phase(public.session_id(io.run_id, f'a{i}'), 'IO_WAIT')
    await io.observe('comparison_before_b')
    target = await attempt('b', 0)
    if target is not None:
        await attempt('b', 1, target)
    await io.close(public.session_id(io.run_id, 'b'))
    await io.observe('comparison_b_closed')
    for i in range(4):
        name = f'a{i}'
        if arm == 'djinn_phase':
            await io.phase(public.session_id(io.run_id, name), 'COMPUTE')
        await attempt(name, 1, earlier[i])
        await io.close(public.session_id(io.run_id, name))
    await io.observe('comparison_after_a')
    await io.command('comparison_after_release', 'pressure_release')


def main():
    selection()
    # Existing driver, CPU owning-response observer, service worker, held child
    # cleanup and shutdown observer remain the acquisition implementation.
    public.__file__ = str(Path(__file__).resolve())
    public.acquire_pressure = acquire
    public.GateExtension = Extension
    public.offered_labels = lambda stage: ['warm_v0', 'warm_v1', *[f'a{i}_v0' for i in range(4)],
                                          'b_v0', 'b_v1', *[f'a{i}_v1' for i in range(4)]]
    return public.main()


if __name__ == '__main__':
    raise SystemExit(main())
