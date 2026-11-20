"""Opt-in QoS dispatch width matching the worker's serial execution capability.

Queued requests retain their existing V1 lifetime owner. Restoring state inside
one selected callback prevents queued callbacks from filling GPU memory before
execution. Explicit COMPUTE phase RPCs keep their immediate residency semantics.
"""
import os


def serial_residency_dispatch(qos_config, capabilities):
    """Validate the bounded profile before any fallback can disable its queue."""
    value = os.environ.get('DJINN_SERIAL_RESIDENCY_DISPATCH', '0')
    if value == '0':
        return False
    if value != '1':
        raise ValueError('DJINN_SERIAL_RESIDENCY_DISPATCH must be 0 or 1')
    if qos_config is None or not getattr(qos_config, 'enable_qos', False):
        raise ValueError('serial residency dispatch requires the QoS scheduler')
    if os.environ.get('DJINN_REQUEST_LIFETIME_V1', '0') != '1':
        raise ValueError('serial residency dispatch requires V1 request ownership')
    from .gpu_serialization import gpu_serialization_enabled
    if not gpu_serialization_enabled():
        raise ValueError('serial residency dispatch requires serialized GPU execution')
    if any(os.environ.get(flag, '0') == '1' for flag in
           ('DJINN_CPU_DECODE_COHORT', 'DJINN_CUDA_DECODE_COHORT')):
        raise ValueError('serial residency dispatch is incompatible with cohort batching')
    devices = getattr(capabilities, 'gpu_indices', None)
    if capabilities is not None and (devices is None or len(devices) != 1):
        raise ValueError('serial residency dispatch is qualified for one GPU worker')
    return True
