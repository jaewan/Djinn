"""Compatibility checks for the client-safe TCP message-type contract."""

from djinn.wire.transport.protocol import MessageType, SubgraphReplyType


def test_model_protocol_message_values_match_existing_worker_contract():
    # Every value below 0x13 is the pre-existing worker contract and must not
    # move. 0x13-0x16 were added for the explicit persistent-state contract and
    # are new byte assignments, not changes to existing ones. Note that the
    # Subgraph replies are separately typed and non-overlapping.
    expected = {
        "SINGLE_TENSOR": 0x01,
        "MULTI_TENSOR": 0x02,
        "EXECUTE_SUBGRAPH": 0x03,
        "CACHE_QUERY": 0x04,
        "REGISTER_MODEL": 0x05,
        "EXECUTE_MODEL": 0x06,
        "INIT_MODEL": 0x07,
        "WARMUP_GPU": 0x08,
        "REGISTER_MODEL_CHUNKED": 0x09,
        "REGISTER_MODEL_CHUNK": 0x0A,
        "REGISTER_MODEL_FINALIZE": 0x0B,
        "QUERY_RESULT": 0x0C,
        "EXECUTE_BATCH": 0x0D,
        "EXECUTE_STAGE": 0x0E,
        "EXECUTE_WITH_BREAKPOINT": 0x0F,
        "SIGNAL_PHASE": 0x10,
        "RESUME_FROM_CHECKPOINT": 0x11,
        "GET_CAPABILITIES": 0x12,
        "PERSIST_STATE": 0x13,
        "READ_STATE": 0x14,
        "WRITE_STATE": 0x15,
        "RELEASE_STATE": 0x16,
        "FENCE": 0x17,
        "RESOURCE_REPORT": 0x18,
        "EXPORT_STATE": 0x19,
        "IMPORT_STATE": 0x1A,
        "CLOSE_SESSION": 0x1B,
        "COMPARE_AND_SWAP_STATE": 0x1C,
        "EXECUTE_STATE_PROGRAM": 0x1D,
        "TENSOR_PROCESS_ADOPT": 0x1E,
        "TENSOR_PROCESS_EXECUTE": 0x1F,
        "REMOTE_TENSOR": 0x20,
        "REMOTE_TENSOR_RENEW": 0x21,
        "ERROR": 0xFF,
    }

    assert {message.name: message.value for message in MessageType} == expected
    assert MessageType.is_chunked_protocol(MessageType.REGISTER_MODEL_CHUNKED)
    assert MessageType.is_chunked_protocol(MessageType.REGISTER_MODEL_CHUNK)
    assert MessageType.is_chunked_protocol(MessageType.REGISTER_MODEL_FINALIZE)
    assert not MessageType.is_chunked_protocol(MessageType.REGISTER_MODEL)
    assert SubgraphReplyType.RESULT == 0x80
    assert SubgraphReplyType.ERROR == 0x81
    assert not ({item.value for item in MessageType} & {item.value for item in SubgraphReplyType})
