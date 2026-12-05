"""Bounded, metadata-only control frames shared by model and tensor workers."""

MAX_CONTROL_FRAME_BYTES = 64 * 1024


class InvalidActivationControl(ValueError):
    code = "INVALID_ACTIVATION_CONTROL"


def bounded_control_fields(payload):
    """Decode one bounded JSON object and reject duplicate fields and trailing bytes."""
    import json
    import struct
    from djinn.core.secure_serializer import PROTOCOL_VERSION
    if not 5 <= len(payload) <= MAX_CONTROL_FRAME_BYTES or payload[0] != PROTOCOL_VERSION:
        return None
    size = struct.unpack_from(">I", payload, 1)[0]
    if size != len(payload) - 5:
        return None
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate control field")
            result[key] = value
        return result
    try:
        value = json.loads(payload[5:], object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return None
    return value if type(value) is dict else None


def model_activation_control(payload, opcode, *, require_epoch=True):
    """Decode only the two flat control frames of an activation-enabled model worker."""
    return model_activation_control_fields(bounded_control_fields(payload), opcode, require_epoch=require_epoch)


def model_activation_control_fields(fields, opcode, *, require_epoch=True):
    from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID, MessageType
    if type(fields) is not dict:
        return None
    required = {'type', 'state_id', 'session_id'}
    if require_epoch:
        required.add('epoch')
    if opcode == MessageType.RELEASE_ACTIVATION:
        required.add('expected_version')
        if (fields.get('type') != 'RELEASE_ACTIVATION' or type(fields.get('expected_version')) is not int
                or fields['expected_version'] < 0 or fields.get('state_id') == LEASE_RENEW_STATE_ID):
            return None
    elif (opcode != MessageType.RELEASE_STATE or fields.get('type') != 'LEASE_RENEW'
          or fields.get('state_id') != LEASE_RENEW_STATE_ID):
        return None
    if (not required <= fields.keys() <= required | {'_request_id', '_worker_id', 'epoch'}
            or ('epoch' in fields and (type(fields['epoch']) is not int or fields['epoch'] < 0))
            or any(type(fields[k]) is not str or not fields[k]
                   for k in fields.keys() - {'expected_version', 'epoch'})):
        return None
    return fields
