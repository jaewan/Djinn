"""Verified concrete-state publication shared by binary and chunk producers.

The caller owns the per-fingerprint registration lock. This helper creates no
catalog or placement policy: ModelCacheV23 remains the publication authority.
"""
import time


async def publish_concrete_registration(server, request, state, registration_start):
    fingerprint = request['fingerprint']
    descriptor = request['descriptor']
    weight_ids = request['weight_ids']
    identity = server._registration_identity(request, kind='concrete')

    # Cache hints cannot prove concrete identity. Both formats must supply the
    # full state, including buffers, with one unambiguous name per tensor.
    names = list(weight_ids) if isinstance(weight_ids, (list, dict)) else None
    if names is None or len(set(names)) != len(names) or set(names) != set(state):
        raise ValueError('binary registration requires complete unique state names')
    from .model_cache_v23 import get_model_cache_v23
    cache = get_model_cache_v23()
    content_match = await server._run_registration_cpu(
        cache.validate_cached_registration, fingerprint, state_dict=state)
    if content_match is not None:
        descriptor_match = cache.validate_cached_registration(
            fingerprint, registration_identity=identity)
        if not content_match or descriptor_match is not True:
            return server._registration_conflict(fingerprint)
        return {
            'status': 'success', 'fingerprint': fingerprint,
            'message': 'already_registered',
            'registration_time_ms': (time.time() - registration_start) * 1000.,
        }

    if ('transformers' in request.get('model_class', '')
            or descriptor.get('framework') == 'transformers'):
        return {
            'status': 'error', 'code': 'UNSUPPORTED_CONCRETE_HF_REGISTRATION',
            'message': ('Concrete Transformers reconstruction is not qualified; '
                        'use an immutable pinned ghost checkpoint. Offered binary '
                        'weights will not be replaced by pretrained hub values.'),
        }

    model = await server._run_registration_cpu(
        server._reconstruct_registration_model_sync, fingerprint, descriptor,
        request.get('architecture_data'), state)
    if not server._publish_verified_registration(
            cache, fingerprint, model, request.get('model_id'), identity):
        return server._registration_conflict(fingerprint)
    return {
        'status': 'success', 'fingerprint': fingerprint,
        'registration_time_ms': (time.time() - registration_start) * 1000.,
    }
