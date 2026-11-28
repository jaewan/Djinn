"""Bounded same-worker identities for replayable continuation captures.

The monotone attempt/version machinery is shared with model steps, but this
ledger is separate: its version counts committed protected captures, not KV
updates. A handle is usable only while its exact session incarnation lives.
"""
from .model_step import ModelStepError, ModelStepIdentity, ModelStepLedger

SCHEMA = 'djinn.capture-attempt/1'
_IDENTITY_FIELDS = {'worker_epoch', 'sequence', 'base_version', 'acknowledged'}
MAX_SESSION_BYTES = 256
MAX_COUNTER = (1 << 63) - 1


def capture_error(error):
    """Give the shared state machine a distinct public protocol namespace."""
    message = str(error).replace('KV version', 'capture version').replace(
        'model-step', 'capture-attempt').replace('model_step', 'capture_attempt')
    return ModelStepError(error.code.replace('MODEL_STEP_', 'CAPTURE_ATTEMPT_', 1), message)


def parse_identity(value, session_id, session_epoch, worker_epoch):
    if type(value) is not dict or set(value) != _IDENTITY_FIELDS | {'schema'} or value.get('schema') != SCHEMA:
        raise ModelStepError('CAPTURE_ATTEMPT_INVALID', 'capture attempt requires its schema and four identity fields')
    try:
        valid_session = isinstance(session_id, str) and 0 < len(session_id.encode('utf-8')) <= MAX_SESSION_BYTES
    except UnicodeEncodeError:
        valid_session = False
    if not valid_session or any(type(value[key]) is not int or not 0 <= value[key] <= MAX_COUNTER
                                for key in ('sequence', 'base_version', 'acknowledged')):
        raise ModelStepError('CAPTURE_ATTEMPT_INVALID', 'capture session or counters exceed protocol bounds')
    try:
        return ModelStepIdentity.parse({key:value[key] for key in _IDENTITY_FIELDS},
                                       session_id, session_epoch, worker_epoch)
    except ModelStepError as error:
        raise capture_error(error) from error


class CaptureAttemptLedger(ModelStepLedger):
    """One bounded protected-capture attempt per session incarnation."""

    def current_for(self, session_id, epoch):
        with self._lock:
            state = self._sessions.get(session_id)
            return state.current if state is not None and state.epoch == epoch else None
