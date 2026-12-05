"""TCP message types shared by Djinn clients and workers."""

from enum import IntEnum


# Reserved state identifier used to tunnel a liveness-only operation through
# RELEASE_STATE without consuming another wire byte.  User state ids are
# rejected if they equal this value.
LEASE_RENEW_STATE_ID = "__djinn_internal_lease_renew__"

# Capture-time marker for a subgraph input that the WORKER resolves from its
# persistent-state store instead of receiving as bytes. It exists so a
# computation can consume designated state without a worker->client->worker
# round trip; the client never sees the tensor.
STATE_REF_OPERATION = "djinn::state_ref"

# This is the version of the message/schema contract negotiated during
# GET_CAPABILITIES.  It is intentionally distinct from the framing versions in
# SecureSerializer and ModelExecutionSerializer: those describe codecs, while
# this value describes the operation set and semantics shared by a client and
# worker.  A worker must reject a client when these ranges do not intersect.
WIRE_PROTOCOL_VERSION = 6
WIRE_PROTOCOL_MIN_VERSION = 5


class MessageType(IntEnum):
    """Stable byte values used by the model and tensor TCP protocols."""

    SINGLE_TENSOR = 0x01
    MULTI_TENSOR = 0x02
    # Client-captured subgraph execution. This byte was already on the wire
    # (DjinnCoordinator.execute_remote_subgraph sends it) but was undeclared, so
    # the server rejected it as an invalid protocol. Replies use the distinct
    # SubgraphReplyType namespace below.
    EXECUTE_SUBGRAPH = 0x03
    CACHE_QUERY = 0x04
    REGISTER_MODEL = 0x05
    EXECUTE_MODEL = 0x06
    INIT_MODEL = 0x07
    WARMUP_GPU = 0x08
    REGISTER_MODEL_CHUNKED = 0x09
    REGISTER_MODEL_CHUNK = 0x0A
    REGISTER_MODEL_FINALIZE = 0x0B
    QUERY_RESULT = 0x0C
    EXECUTE_BATCH = 0x0D
    EXECUTE_STAGE = 0x0E
    EXECUTE_WITH_BREAKPOINT = 0x0F
    SIGNAL_PHASE = 0x10
    RESUME_FROM_CHECKPOINT = 0x11
    GET_CAPABILITIES = 0x12
    # Explicitly designated private session state. Parking and restoration are
    # runtime decisions, so there is deliberately no PARK/UNPARK message: the
    # application only creates, reads, writes and releases.
    PERSIST_STATE = 0x13
    READ_STATE = 0x14
    WRITE_STATE = 0x15
    RELEASE_STATE = 0x16
    FENCE = 0x17
    RESOURCE_REPORT = 0x18
    EXPORT_STATE = 0x19
    IMPORT_STATE = 0x1A
    CLOSE_SESSION = 0x1B
    COMPARE_AND_SWAP_STATE = 0x1C
    EXECUTE_STATE_PROGRAM = 0x1D
    TENSOR_PROCESS_ADOPT = 0x1E
    TENSOR_PROCESS_EXECUTE = 0x1F
    # Optional, separately schema-negotiated eager tensor-handle extension.
    REMOTE_TENSOR = 0x20
    REMOTE_TENSOR_RENEW = 0x21
    RELEASE_ACTIVATION = 0x22  # Exact handle release; an older worker must refuse before mutation.
    ERROR = 0xFF

    @classmethod
    def is_chunked_protocol(cls, message_type: int) -> bool:
        """Return whether ``message_type`` participates in chunked registration."""
        return message_type in (
            cls.REGISTER_MODEL_CHUNKED,
            cls.REGISTER_MODEL_CHUNK,
            cls.REGISTER_MODEL_FINALIZE,
        )


class SubgraphReplyType(IntEnum):
    """Non-overlapping replies for the self-framed subgraph stream."""

    RESULT = 0x80
    ERROR = 0x81
