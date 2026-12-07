"""
ModelExecutionSerializer: High-Performance Binary Protocol for Djinn v2.3

Replaces pickle with a secure, fast binary protocol optimized for model execution.
Achieves 2-3x performance improvement over pickle while maintaining security.

Protocol Format:
[Header: 9 bytes]
  1B: Protocol version (0x02)
  4B: Metadata length (big-endian)
  4B: Tensor count (big-endian)

[Metadata: JSON]
  {"fingerprint": "...", "tensor_keys": [...], ...}

[Tensor Data: Binary]
  [4B key_len][key][8B data_len][numpy_data]...
"""

import struct
import json
import torch
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass
import logging

# Bound once at import (dtype_registry depends only on numpy/torch). A relative
# import inside _serialize_tensor re-ran the import machinery for every tensor.
# Calls still go through the module attribute, so patching
# djinn.core.dtype_registry.tensor_to_bytes keeps working.
from . import dtype_registry as _dtype_registry

logger = logging.getLogger(__name__)

# Protocol constants
PROTOCOL_VERSION = 0x02
RESULT_TYPE_TENSOR = 0x01
RESULT_TYPE_DICT = 0x02
RESULT_TYPE_TUPLE = 0x03
RESULT_TYPE_CUSTOM = 0x04


@dataclass
class SerializedMessage:
    """Container for serialized message components."""
    header: bytes
    metadata: bytes
    tensor_data: List[bytes]
    # Ordered tensor keys, carried alongside the message so _assemble_message does
    # not have to re-parse them out of the metadata JSON on every call. Optional so
    # older construction sites keep working (assembly falls back to the metadata).
    tensor_keys: Optional[List[str]] = None

    @property
    def total_size(self) -> int:
        return len(self.header) + len(self.metadata) + sum(len(data) for data in self.tensor_data)


class ModelExecutionSerializer:
    """
    High-performance binary serializer for model execution requests/responses.

    Key optimizations:
    - Binary protocol (no pickle overhead)
    - Numpy tensor serialization (44% faster than torch.save)
    - Structured metadata (JSON for readability/debugging)
    - Length-prefixed framing (streaming-friendly)
    """

    @staticmethod
    def serialize_execute_request(
        fingerprint: str,
        inputs: Dict[str, torch.Tensor],
        profile_id: Optional[str] = None,
        qos_class: Optional[str] = None,
        deadline_ms: Optional[int] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """
        Serialize EXECUTE_MODEL request to binary protocol.

        Args:
            fingerprint: Model fingerprint
            inputs: Input tensors
            profile_id: Optional profile ID

        Returns:
            Serialized binary data
        """
        # Prepare metadata (lightweight JSON)
        tensor_keys = list(inputs.keys())
        metadata = {
            'fingerprint': fingerprint,
            'profile_id': profile_id,
            'tensor_keys': tensor_keys,
            'tensor_shapes': [list(inputs[k].shape) for k in tensor_keys],
            'tensor_dtypes': [str(inputs[k].dtype) for k in tensor_keys],
        }
        if qos_class:
            metadata['qos_class'] = qos_class
        if deadline_ms is not None:
            metadata['deadline_ms'] = deadline_ms
        if extra_metadata:
            metadata.update(extra_metadata)
        metadata_json = json.dumps(metadata).encode('utf-8')

        # Serialize tensors to numpy format (zero-copy for CPU tensors)
        tensor_data = []
        for key in tensor_keys:
            tensor = inputs[key]

            # Convert GPU tensors to CPU (necessary for numpy serialization)
            if tensor.device.type == 'cuda':
                tensor = tensor.cpu()

            # Serialize via the shared helper (bf16-safe, H1)
            numpy_bytes = ModelExecutionSerializer._serialize_tensor(tensor)
            tensor_data.append(numpy_bytes)

        # Build message
        message = SerializedMessage(
            header=ModelExecutionSerializer._build_header(len(metadata_json), len(tensor_keys)),
            metadata=metadata_json,
            tensor_data=tensor_data,
            tensor_keys=tensor_keys,
        )

        # Concatenate into final binary message
        return ModelExecutionSerializer._assemble_message(message)

    @staticmethod
    def deserialize_execute_request(data: bytes) -> Tuple[str, Dict[str, torch.Tensor], Optional[str], Dict[str, Any]]:
        """
        Deserialize EXECUTE_MODEL request from binary protocol.

        Returns:
            (fingerprint, inputs, profile_id)
        """
        # Parse header
        if len(data) < 9:
            raise ValueError(f"Message too short: {len(data)} bytes")

        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        metadata_len = struct.unpack('>I', data[1:5])[0]
        tensor_count = struct.unpack('>I', data[5:9])[0]

        offset = 9

        # Parse metadata
        metadata_end = offset + metadata_len
        if metadata_end > len(data):
            raise ValueError(f"Metadata length exceeds message: {metadata_len} > {len(data) - offset}")

        metadata_json = data[offset:metadata_end]
        metadata = json.loads(metadata_json.decode('utf-8'))
        offset = metadata_end

        fingerprint = metadata['fingerprint']
        profile_id = metadata.get('profile_id')
        tensor_keys = metadata['tensor_keys']
        tensor_shapes = metadata['tensor_shapes']
        tensor_dtypes = metadata['tensor_dtypes']

        # Parse tensors
        inputs = {}
        for i, key in enumerate(tensor_keys):
            if i >= tensor_count:
                break

            # Read key (for validation)
            key_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4

            actual_key = data[offset:offset+key_len].decode('utf-8')
            if actual_key != key:
                raise ValueError(f"Key mismatch: expected {key}, got {actual_key}")
            offset += key_len

            # Read tensor data
            data_len = struct.unpack('>Q', data[offset:offset+8])[0]
            offset += 8

            tensor_bytes = data[offset:offset+data_len]
            offset += data_len

            # Deserialize tensor via the shared helper (bf16-safe, fails
            # closed on unknown dtypes, H1)
            shape = tuple(tensor_shapes[i])
            dtype_str = tensor_dtypes[i]
            inputs[key] = ModelExecutionSerializer._deserialize_tensor(
                tensor_bytes, shape, dtype_str
            )

        extras = {
            'qos_class': metadata.get('qos_class'),
            'deadline_ms': metadata.get('deadline_ms'),
            'stage': metadata.get('stage'),
            'stage_options': metadata.get('stage_options'),
            'session_id': metadata.get('session_id'),
            'state_handle': metadata.get('state_handle'),
            'session_finalize': metadata.get('session_finalize'),
            # Explicit async identity and fencing metadata. This decoder is an
            # allowlist, so new request fields must be named here.
            'execution_id': metadata.get('execution_id'),
            'async_mode': metadata.get('async_mode'),
            'epoch': metadata.get('epoch'),
            'request_timeout_ms': metadata.get('request_timeout_ms'),
            # djinn.capture_activation / djinn.patch_activation directives. This
            # dict is an allowlist, so a key missing from it is dropped even though
            # the client serialized it -- which is how the first activation-patching
            # run reached the worker with no directives at all and ran a forward
            # pass that was silently unpatched.
            'activation_directives': metadata.get('activation_directives'),
            'continuation': metadata.get('continuation'),
            # Opt-in response reduction (djinn.last_token_logits). Same allowlist
            # hazard as above: absent here, the client's request is dropped and the
            # worker silently returns the full sequence.
            'logits_reduction': metadata.get('logits_reduction'),
            # Exactness tier (djinn.exactness). Allowlisted for the same reason.
            'exactness': metadata.get('exactness'),
            # Phase 3: Extract semantic hints from metadata
            'priority': metadata.get('priority'),
            'kv_cache_size_mb': metadata.get('kv_cache_size_mb'),
            'expected_tokens': metadata.get('expected_tokens'),
            # OSDI FIX: Extract generation parameters for causal LM fair comparison
            'use_generate': metadata.get('use_generate'),
            'max_new_tokens': metadata.get('max_new_tokens'),
            'pad_token_id': metadata.get('pad_token_id'),
            'top_k': metadata.get('top_k'),
            'top_p': metadata.get('top_p'),
            'temperature': metadata.get('temperature'),
            'do_sample': metadata.get('do_sample'),
            'num_beams': metadata.get('num_beams'),
            # Same allowlist hazard as activation_directives above, and it bit
            # the same way: these were added to the server's normalizer first,
            # where they could never arrive because this dict dropped them on
            # the client. A generation option must be listed in BOTH places.
            'stop_on_eos': metadata.get('stop_on_eos'),
            'eos_token_id': metadata.get('eos_token_id'),
            'generation_response': metadata.get('generation_response'),
        }
        # Presence is meaningful for this enum: absent means legacy behavior,
        # explicit null/False/unknown values must reach validation, not vanish.
        if 'generation_projection' in metadata:
            extras['generation_projection'] = metadata['generation_projection']
        if 'patch_grid' in metadata:
            extras['patch_grid'] = metadata['patch_grid']
        if 'model_step' in metadata:
            extras['model_step'] = metadata['model_step']
        if 'model_step_receipt' in metadata:
            extras['model_step_receipt'] = metadata['model_step_receipt']
        if 'prepare_capture' in metadata:
            extras['prepare_capture'] = metadata['prepare_capture']
        if 'capture_attempt' in metadata:
            extras['capture_attempt'] = metadata['capture_attempt']
        # Step 4c probe mark. Same allowlist hazard: dropped here, a hooked
        # probe reaches the server as a hooked publishing step and is refused.
        if 'kv_probe' in metadata:
            extras['kv_probe'] = metadata['kv_probe']
        if 'kv_read' in metadata:
            extras['kv_read'] = metadata['kv_read']
        if 'choice_ids' in metadata:
            extras['choice_ids'] = metadata['choice_ids']
        # Presence matters for the strict model contract: null is invalid and
        # an internal spelling must be rejected, not silently treated as delta.
        for key in ('session_prompt', '_session_prompt', 'execution_phase', '_execution_phase', '_worker_id'):
            if key in metadata:
                extras[key] = metadata[key]

        return fingerprint, inputs, profile_id, extras

    @staticmethod
    def serialize_execute_response_segments(
        result: Any, metrics=None, status='success', message=None,
    ):
        """Encode wire-v2 metadata and retain completed CPU tensor views.

        Tensor, flat tensor dict/tuple/list, and None control responses are
        supported. Unsupported structures are refused before a frame starts.
        The caller owns all result values until transmission completes.
        """
        from .dtype_registry import tensor_byte_view, resolve_torch_dtype
        from djinn.wire.result_segments import ResultSegments

        if isinstance(result, torch.Tensor):
            kind, structure, values = RESULT_TYPE_TENSOR, None, [result]
        elif isinstance(result, dict):
            if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
                   for key, value in result.items()):
                raise ValueError('model response dictionaries must map strings to tensors')
            kind = RESULT_TYPE_DICT
            structure = {'keys': list(result), 'types': [type(v).__name__ for v in result.values()]}
            values = list(result.values())
        elif isinstance(result, (tuple, list)):
            if any(not isinstance(value, torch.Tensor) for value in result):
                raise ValueError('model response sequences must contain only tensors')
            kind = RESULT_TYPE_TUPLE
            structure = {'length': len(result), 'types': [type(v).__name__ for v in result]}
            values = list(result)
        elif result is None:
            kind, structure, values = RESULT_TYPE_CUSTOM, {'type': 'NoneType'}, []
        else:
            raise ValueError('unsupported model response structure')
        if len(values) > 256:
            raise ValueError('too many model response tensors')
        metadata = {'status': status, 'metrics': metrics or {}, 'result_structure': structure}
        if message:
            metadata['message'] = message
        raw = json.dumps(metadata, allow_nan=False).encode('utf-8')
        if len(raw) > 1024**2:
            raise ValueError('model response metadata exceeds limit')
        parts = [ModelExecutionSerializer._build_response_header(len(raw), kind), raw]
        owners = []
        if kind in (RESULT_TYPE_DICT, RESULT_TYPE_TUPLE):
            parts.append(struct.pack('>I', len(values)))
        planned = []
        total = sum(len(part) for part in parts)
        for index, value in enumerate(values):
            if (value.device.type != 'cpu' or value.layout != torch.strided
                    or resolve_torch_dtype(str(value.dtype)) is None):
                raise ValueError('supported completed strided CPU result required')
            prefix = []
            if kind == RESULT_TYPE_DICT:
                key = structure['keys'][index].encode('utf-8')
                if len(key) > 65536:
                    raise ValueError('model response key exceeds limit')
                prefix.extend((struct.pack('>I', len(key)), key))
            shape = json.dumps(list(value.shape)).encode('utf-8')
            dtype = str(value.dtype).encode('utf-8')
            if value.ndim > 32 or len(shape) > 4096 or any(dim > 1024**3 for dim in value.shape):
                raise ValueError('model response rank exceeds limit')
            size = value.numel() * value.element_size()
            prefix.extend((struct.pack('>I', len(shape)), shape,
                           struct.pack('>I', len(dtype)), dtype, struct.pack('>Q', size)))
            total += sum(len(part) for part in prefix) + size
            if total > 1024**3:
                raise ValueError('model response exceeds 1 GiB frame limit')
            planned.append((value, prefix, size))
        # Validate every logical tensor and aggregate footprint BEFORE any
        # noncontiguous layout materialization can allocate a payload copy.
        for value, prefix, size in planned:
            owner, view = tensor_byte_view(value)
            if len(view) != size:
                raise ValueError('model result changed during response preparation')
            owners.append(owner)
            parts.extend((*prefix, view))
        encoded = ResultSegments(tuple(parts), tuple(owners))
        return encoded

    @staticmethod
    def serialize_execute_response(
        result: Any,
        metrics: Optional[Dict[str, float]] = None,
        status: str = 'success',
        message: Optional[str] = None,
    ) -> bytes:
        """
        Serialize EXECUTE_MODEL response to binary protocol.

        Args:
            result: Model output (Tensor, dict, tuple, or custom object)
            metrics: Execution metrics
            status: Response status

        Returns:
            Serialized binary data
        """
        # Determine result type
        if isinstance(result, torch.Tensor):
            result_type = RESULT_TYPE_TENSOR
            result_structure = None
        elif isinstance(result, dict):
            result_type = RESULT_TYPE_DICT
            result_structure = {
                'keys': list(result.keys()),
                'types': [type(v).__name__ for v in result.values()]
            }
        elif isinstance(result, (tuple, list)):
            result_type = RESULT_TYPE_TUPLE
            result_structure = {
                'length': len(result),
                'types': [type(v).__name__ for v in result]
            }
        else:
            result_type = RESULT_TYPE_CUSTOM
            result_structure = {'type': type(result).__name__}

        # Prepare metadata
        metadata = {
            'status': status,
            'metrics': metrics or {},
            'result_structure': result_structure
        }
        if message:
            metadata['message'] = message
        metadata_json = json.dumps(metadata).encode('utf-8')

        # Serialize result data
        result_data = bytearray()

        if result_type == RESULT_TYPE_TENSOR:
            # Single tensor: [shape_len][shape_json][dtype_len][dtype_str][data_len][data]
            shape_json = json.dumps(list(result.shape)).encode('utf-8')
            dtype_str = str(result.dtype).encode('utf-8')
            tensor_bytes = ModelExecutionSerializer._serialize_tensor(result)
            # Preserve the binary protocol and owning bytes result while
            # avoiding bytearray -> bytes -> final-concatenation payload copies.
            # The tensor codec and client-side owning reconstruction are unchanged.
            header = ModelExecutionSerializer._build_response_header(len(metadata_json), result_type)
            return b''.join((header, metadata_json,
                struct.pack('>I', len(shape_json)), shape_json,
                struct.pack('>I', len(dtype_str)), dtype_str,
                struct.pack('>Q', len(tensor_bytes)), tensor_bytes))

        elif result_type == RESULT_TYPE_DICT:
            # Dictionary of tensors
            result_data.extend(struct.pack('>I', len(result)))
            for key, value in result.items():
                if isinstance(value, torch.Tensor):
                    key_bytes = key.encode('utf-8')
                    shape_json = json.dumps(list(value.shape)).encode('utf-8')
                    dtype_str = str(value.dtype).encode('utf-8')
                    tensor_bytes = ModelExecutionSerializer._serialize_tensor(value)

                    result_data.extend(struct.pack('>I', len(key_bytes)))
                    result_data.extend(key_bytes)
                    result_data.extend(struct.pack('>I', len(shape_json)))
                    result_data.extend(shape_json)
                    result_data.extend(struct.pack('>I', len(dtype_str)))
                    result_data.extend(dtype_str)
                    result_data.extend(struct.pack('>Q', len(tensor_bytes)))
                    result_data.extend(tensor_bytes)

        elif result_type == RESULT_TYPE_TUPLE:
            # Tuple of tensors
            result_data.extend(struct.pack('>I', len(result)))
            for item in result:
                if isinstance(item, torch.Tensor):
                    shape_json = json.dumps(list(item.shape)).encode('utf-8')
                    dtype_str = str(item.dtype).encode('utf-8')
                    tensor_bytes = ModelExecutionSerializer._serialize_tensor(item)

                    result_data.extend(struct.pack('>I', len(shape_json)))
                    result_data.extend(shape_json)
                    result_data.extend(struct.pack('>I', len(dtype_str)))
                    result_data.extend(dtype_str)
                    result_data.extend(struct.pack('>Q', len(tensor_bytes)))
                    result_data.extend(tensor_bytes)

        # Build message
        header = ModelExecutionSerializer._build_response_header(len(metadata_json), result_type)
        return header + metadata_json + bytes(result_data)

    @staticmethod
    def deserialize_execute_response(data: bytes) -> Tuple[Any, Dict[str, float], str, Optional[str]]:
        """
        Deserialize EXECUTE_MODEL response from binary protocol.

        Returns:
            (result, metrics, status)
        """
        # Parse header
        if len(data) < 6:  # version + metadata_len + result_type
            raise ValueError(f"Response too short: {len(data)} bytes")

        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        metadata_len = struct.unpack('>I', data[1:5])[0]
        result_type = data[5]

        offset = 6

        # Parse metadata
        metadata_end = offset + metadata_len
        if metadata_end > len(data):
            raise ValueError(f"Metadata length exceeds message: {metadata_len} > {len(data) - offset}")

        metadata_json = data[offset:metadata_end]
        metadata = json.loads(metadata_json.decode('utf-8'))
        offset = metadata_end

        status = metadata['status']
        metrics = metadata.get('metrics', {})
        message = metadata.get('message')

        # Parse result
        if result_type == RESULT_TYPE_TENSOR:
            # Read shape
            shape_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            shape_json = data[offset:offset+shape_len].decode('utf-8')
            shape = tuple(json.loads(shape_json))
            offset += shape_len

            # Read dtype
            dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            dtype_str = data[offset:offset+dtype_len].decode('utf-8')
            offset += dtype_len

            # Read tensor data
            data_len = struct.unpack('>Q', data[offset:offset+8])[0]
            offset += 8
            tensor_bytes = data[offset:offset+data_len]

            result = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)

        elif result_type == RESULT_TYPE_DICT:
            dict_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4

            result = {}
            for _ in range(dict_len):
                key_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4

                key = data[offset:offset+key_len].decode('utf-8')
                offset += key_len

                # Read shape
                shape_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                shape_json = data[offset:offset+shape_len].decode('utf-8')
                shape = tuple(json.loads(shape_json))
                offset += shape_len

                # Read dtype
                dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                dtype_str = data[offset:offset+dtype_len].decode('utf-8')
                offset += dtype_len

                # Read tensor data
                data_len = struct.unpack('>Q', data[offset:offset+8])[0]
                offset += 8
                tensor_bytes = data[offset:offset+data_len]
                offset += data_len

                result[key] = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)

        elif result_type == RESULT_TYPE_TUPLE:
            tuple_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4

            items = []
            for _ in range(tuple_len):
                # Read shape
                shape_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                shape_json = data[offset:offset+shape_len].decode('utf-8')
                shape = tuple(json.loads(shape_json))
                offset += shape_len

                # Read dtype
                dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                dtype_str = data[offset:offset+dtype_len].decode('utf-8')
                offset += dtype_len

                # Read tensor data
                data_len = struct.unpack('>Q', data[offset:offset+8])[0]
                offset += 8
                tensor_bytes = data[offset:offset+data_len]
                offset += data_len

                items.append(ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str))

            result = tuple(items)

        elif result_type == RESULT_TYPE_CUSTOM:
            result = None
        else:
            raise ValueError(f"Unsupported result type: {result_type}")

        return result, metrics, status, message

    @staticmethod
    def _build_header(metadata_len: int, tensor_count: int) -> bytes:
        """Build request header: version + metadata_len + tensor_count"""
        return struct.pack('>BII', PROTOCOL_VERSION, metadata_len, tensor_count)

    @staticmethod
    def _build_response_header(metadata_len: int, result_type: int) -> bytes:
        """Build response header: version + metadata_len + result_type"""
        return struct.pack('>BIB', PROTOCOL_VERSION, metadata_len, result_type)

    @staticmethod
    def _assemble_message(message: SerializedMessage) -> bytes:
        """Assemble message components into final binary blob."""
        # One join builds the final bytes directly; growing a bytearray and
        # then copying it with bytes() produced the same bytes with an extra
        # full-message copy.
        parts = [message.header, message.metadata]

        # Add tensor data with framing: [key_len][key][data_len][data].
        # Prefer the keys carried on the message; fall back to parsing them out of
        # the metadata JSON for callers that did not populate tensor_keys.
        tensor_keys = message.tensor_keys
        if tensor_keys is None:
            tensor_keys = json.loads(message.metadata.decode('utf-8'))['tensor_keys']

        for key, tensor_bytes in zip(tensor_keys, message.tensor_data):
            # Frame: [key_len][key][data_len][data]
            key_bytes = key.encode('utf-8')
            parts.append(struct.pack('>I', len(key_bytes)))  # key_len (4 bytes)
            parts.append(key_bytes)                          # key
            parts.append(struct.pack('>Q', len(tensor_bytes)))  # data_len (8 bytes)
            parts.append(tensor_bytes)                       # data

        return b''.join(parts)

    @staticmethod
    def _serialize_tensor(tensor: torch.Tensor) -> bytes:
        """Serialize tensor to numpy bytes (bf16-safe; single source of truth
        in djinn.core.dtype_registry)."""
        return _dtype_registry.tensor_to_bytes(tensor)

    @staticmethod
    def _deserialize_tensor(data: bytes, shape: tuple, dtype_str: str) -> torch.Tensor:
        """Deserialize tensor from numpy bytes with known shape and dtype
        (bf16-safe, fails closed on unknown dtypes; via dtype_registry)."""
        return _dtype_registry.tensor_from_bytes(data, shape, dtype_str)

    @staticmethod
    def serialize_execute_batch(batch_requests: List[Dict]) -> bytes:
        """
        Serialize batch of execution requests (for future batching optimization).

        Format:
        [header][batch_count][request_1][request_2]...[request_N]

        Each request is a full execute_request message.
        """
        message = bytearray()
        message.append(PROTOCOL_VERSION)
        message.extend(struct.pack('>I', len(batch_requests)))

        for req in batch_requests:
            req_bytes = ModelExecutionSerializer.serialize_execute_request(
                req['fingerprint'],
                req['inputs'],
                req.get('profile_id')
            )
            message.extend(struct.pack('>I', len(req_bytes)))
            message.extend(req_bytes)

        return bytes(message)

    @staticmethod
    def deserialize_execute_batch(data: bytes) -> List[Tuple[str, Dict[str, torch.Tensor], Optional[str]]]:
        """
        Deserialize batch of execution requests.
        """
        if len(data) < 5:  # version + batch_count
            raise ValueError(f"Batch message too short: {len(data)} bytes")

        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        batch_count = struct.unpack('>I', data[1:5])[0]
        offset = 5

        results = []
        for _ in range(batch_count):
            req_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4

            req_data = data[offset:offset+req_len]
            offset += req_len

            result = ModelExecutionSerializer.deserialize_execute_request(req_data)
            results.append(result)

        return results

    @staticmethod
    def serialize_execute_with_breakpoint_request(
        fingerprint: str,
        inputs: Dict[str, torch.Tensor],
        breakpoint_layer_index: int,
        wait_for_resume: bool = True,
        session_id: Optional[str] = None,
        profile_id: Optional[str] = None,
        qos_class: Optional[str] = None,
        deadline_ms: Optional[int] = None,
        return_activation: bool = True,
        return_last_token_only: bool = False,
    ) -> bytes:
        """
        Serialize EXECUTE_WITH_BREAKPOINT request to binary protocol.

        Args:
            fingerprint: Model fingerprint
            inputs: Input tensors
            breakpoint_layer_index: Layer to pause at
            wait_for_resume: Whether to wait for resume signal
            session_id: Optional session ID
            profile_id: Optional profile ID
            qos_class: Optional QoS class
            deadline_ms: Optional deadline
            return_activation: Whether to return checkpoint activation (default True for backward compat)
            return_last_token_only: Whether to return only last token logits (not full sequence)

        Returns:
            Serialized binary data
        """
        # Prepare metadata
        tensor_keys = list(inputs.keys())
        metadata = {
            'fingerprint': fingerprint,
            'breakpoint_layer_index': breakpoint_layer_index,
            'wait_for_resume': wait_for_resume,
            'profile_id': profile_id,
            'tensor_keys': tensor_keys,
            'tensor_shapes': [list(inputs[k].shape) for k in tensor_keys],
            'tensor_dtypes': [str(inputs[k].dtype) for k in tensor_keys],
            'return_activation': return_activation,
            'return_last_token_only': return_last_token_only,
        }
        if session_id:
            metadata['session_id'] = session_id
        if qos_class:
            metadata['qos_class'] = qos_class
        if deadline_ms is not None:
            metadata['deadline_ms'] = deadline_ms
        
        metadata_json = json.dumps(metadata).encode('utf-8')

        # Serialize tensors to numpy format
        tensor_data = []
        for key in tensor_keys:
            tensor = inputs[key]
            # Serialize via the shared helper (bf16-safe, H1)
            numpy_bytes = ModelExecutionSerializer._serialize_tensor(tensor)
            tensor_data.append(numpy_bytes)

        # Build message
        message = SerializedMessage(
            header=ModelExecutionSerializer._build_header(len(metadata_json), len(tensor_keys)),
            metadata=metadata_json,
            tensor_data=tensor_data,
            tensor_keys=tensor_keys,
        )

        return ModelExecutionSerializer._assemble_message(message)

    @staticmethod
    def deserialize_execute_with_breakpoint_request(data: bytes) -> Tuple[str, Dict[str, torch.Tensor], int, bool, Optional[str], Optional[str], Dict[str, Any]]:
        """
        Deserialize EXECUTE_WITH_BREAKPOINT request from binary protocol.

        Returns:
            (fingerprint, inputs, breakpoint_layer_index, wait_for_resume, session_id, profile_id, extras)
        """
        # Parse header
        if len(data) < 9:
            raise ValueError(f"Message too short: {len(data)} bytes")

        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        metadata_len = struct.unpack('>I', data[1:5])[0]
        tensor_count = struct.unpack('>I', data[5:9])[0]

        offset = 9

        # Parse metadata
        metadata_end = offset + metadata_len
        if metadata_end > len(data):
            raise ValueError(f"Metadata length exceeds message: {metadata_len} > {len(data) - offset}")

        metadata_json = data[offset:metadata_end].decode('utf-8')
        metadata = json.loads(metadata_json)
        offset = metadata_end

        # Extract metadata
        fingerprint = metadata.get('fingerprint')
        breakpoint_layer_index = metadata.get('breakpoint_layer_index', 0)
        wait_for_resume = metadata.get('wait_for_resume', True)
        session_id = metadata.get('session_id')
        profile_id = metadata.get('profile_id')
        tensor_keys = metadata.get('tensor_keys', [])
        tensor_shapes = metadata.get('tensor_shapes', [])
        tensor_dtypes = metadata.get('tensor_dtypes', [])

        # Parse tensors (with key framing for validation)
        inputs = {}
        for i, key in enumerate(tensor_keys):
            # Read key (for validation) - matches _assemble_message format
            if offset + 4 > len(data):
                raise ValueError(f"Key length data too short at index {i}")
            
            key_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4

            if offset + key_len > len(data):
                raise ValueError(f"Key data incomplete at index {i}")
            
            actual_key = data[offset:offset+key_len].decode('utf-8')
            if actual_key != key:
                raise ValueError(f"Key mismatch: expected {key}, got {actual_key}")
            offset += key_len

            # Read tensor length
            if offset + 8 > len(data):
                raise ValueError(f"Tensor data length too short at index {i}")
            
            tensor_len = struct.unpack('>Q', data[offset:offset+8])[0]
            offset += 8

            # Read tensor data
            if offset + tensor_len > len(data):
                raise ValueError(f"Tensor data incomplete at index {i}")
            
            tensor_bytes = data[offset:offset+tensor_len]
            offset += tensor_len

            # Reconstruct tensor
            shape = tuple(tensor_shapes[i])
            dtype_str = tensor_dtypes[i]
            tensor = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)
            inputs[key] = tensor

        extras = {
            'qos_class': metadata.get('qos_class'),
            'deadline_ms': metadata.get('deadline_ms'),
            'return_activation': metadata.get('return_activation', True),
            'return_last_token_only': metadata.get('return_last_token_only', False),
        }

        return fingerprint, inputs, breakpoint_layer_index, wait_for_resume, session_id, profile_id, extras

    @staticmethod
    def serialize_execute_with_breakpoint_response(
        result: Any,
        checkpoint_time_ms: float = 0.0,
        restore_time_ms: float = 0.0,
        checkpoint_size_mb: float = 0.0,
        overhead_percent: float = 0.0,
        metrics: Optional[Dict[str, float]] = None,
        status: str = 'success',
        message: Optional[str] = None,
    ) -> bytes:
        """
        Serialize EXECUTE_WITH_BREAKPOINT response to binary protocol.

        Args:
            result: Model output
            checkpoint_time_ms: Checkpoint duration
            restore_time_ms: Restore duration
            checkpoint_size_mb: Checkpoint size
            overhead_percent: Overhead percentage
            metrics: Additional metrics
            status: Response status
            message: Optional message

        Returns:
            Serialized binary data
        """
        # Determine result type
        if isinstance(result, torch.Tensor):
            result_type = RESULT_TYPE_TENSOR
            result_structure = None
        elif isinstance(result, dict):
            result_type = RESULT_TYPE_DICT
            result_structure = {
                'keys': list(result.keys()),
                'types': [type(v).__name__ for v in result.values()]
            }
        elif isinstance(result, (tuple, list)):
            result_type = RESULT_TYPE_TUPLE
            result_structure = {
                'length': len(result),
                'types': [type(v).__name__ for v in result]
            }
        else:
            result_type = RESULT_TYPE_CUSTOM
            result_structure = {'type': type(result).__name__}

        # Prepare metadata with breakpoint-specific metrics
        # Note: metrics dict already contains checkpoint_time_ms, restore_time_ms, etc.
        # from BreakpointExecutor, so we don't duplicate them
        all_metrics = {
            'checkpoint_time_ms': checkpoint_time_ms,
            'restore_time_ms': restore_time_ms,
            'checkpoint_size_mb': checkpoint_size_mb,
            'overhead_percent': overhead_percent,
        }
        if metrics:
            # Merge additional metrics without overwriting the primary ones
            for key, value in metrics.items():
                if key not in all_metrics:
                    all_metrics[key] = value

        metadata = {
            'status': status,
            'metrics': all_metrics,
            'result_structure': result_structure
        }
        if message:
            metadata['message'] = message
        metadata_json = json.dumps(metadata).encode('utf-8')

        # Serialize result data
        result_data = bytearray()

        if result_type == RESULT_TYPE_TENSOR and result is not None:
            shape_json = json.dumps(list(result.shape)).encode('utf-8')
            dtype_str = str(result.dtype).encode('utf-8')
            tensor_bytes = ModelExecutionSerializer._serialize_tensor(result)

            result_data.extend(struct.pack('>I', len(shape_json)))
            result_data.extend(shape_json)
            result_data.extend(struct.pack('>I', len(dtype_str)))
            result_data.extend(dtype_str)
            result_data.extend(struct.pack('>Q', len(tensor_bytes)))
            result_data.extend(tensor_bytes)

        elif result_type == RESULT_TYPE_DICT and result is not None:
            result_data.extend(struct.pack('>I', len(result)))
            for key, value in result.items():
                if isinstance(value, torch.Tensor):
                    key_bytes = key.encode('utf-8')
                    shape_json = json.dumps(list(value.shape)).encode('utf-8')
                    dtype_str = str(value.dtype).encode('utf-8')
                    tensor_bytes = ModelExecutionSerializer._serialize_tensor(value)

                    result_data.extend(struct.pack('>I', len(key_bytes)))
                    result_data.extend(key_bytes)
                    result_data.extend(struct.pack('>I', len(shape_json)))
                    result_data.extend(shape_json)
                    result_data.extend(struct.pack('>I', len(dtype_str)))
                    result_data.extend(dtype_str)
                    result_data.extend(struct.pack('>Q', len(tensor_bytes)))
                    result_data.extend(tensor_bytes)

        # Build message
        header = ModelExecutionSerializer._build_response_header(len(metadata_json), result_type)
        return header + metadata_json + bytes(result_data)

    @staticmethod
    def deserialize_execute_with_breakpoint_response(data: bytes) -> Tuple[Any, float, float, float, float, Dict[str, Any], str, Optional[str]]:
        """
        Deserialize EXECUTE_WITH_BREAKPOINT response from binary protocol.

        Returns:
            (result, checkpoint_time_ms, restore_time_ms, checkpoint_size_mb, overhead_percent, metrics, status, message)
            
        Note: When wait_for_resume=False, result will be a dict with 'checkpoint_activation' key
              Client code should check for this and extract the activation if needed.
        """
        # Parse header
        if len(data) < 6:
            raise ValueError(f"Response too short: {len(data)} bytes")

        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        metadata_len = struct.unpack('>I', data[1:5])[0]
        result_type = data[5]

        offset = 6

        # Parse metadata
        metadata_end = offset + metadata_len
        if metadata_end > len(data):
            raise ValueError(f"Metadata length exceeds message: {metadata_len} > {len(data) - offset}")

        metadata_json = data[offset:metadata_end].decode('utf-8')
        metadata = json.loads(metadata_json)
        offset = metadata_end

        status = metadata.get('status', 'success')
        message = metadata.get('message')
        metrics = metadata.get('metrics', {})

        checkpoint_time_ms = metrics.get('checkpoint_time_ms', 0.0)
        restore_time_ms = metrics.get('restore_time_ms', 0.0)
        checkpoint_size_mb = metrics.get('checkpoint_size_mb', 0.0)
        overhead_percent = metrics.get('overhead_percent', 0.0)

        # Parse result
        result = None
        if result_type == RESULT_TYPE_TENSOR and offset < len(data):
            shape_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            shape_json = data[offset:offset+shape_len].decode('utf-8')
            shape = tuple(json.loads(shape_json))
            offset += shape_len

            dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            dtype_str = data[offset:offset+dtype_len].decode('utf-8')
            offset += dtype_len

            data_len = struct.unpack('>Q', data[offset:offset+8])[0]
            offset += 8
            tensor_bytes = data[offset:offset+data_len]

            result = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)

        elif result_type == RESULT_TYPE_DICT and offset < len(data):
            # ✅ CRITICAL FIX: Deserialize dict results (e.g., transformer outputs)
            # With bounds checking for large tensors (e.g., Mistral-7B 32MB+ responses)
            if offset + 4 > len(data):
                raise ValueError(f"Truncated dict header: need 4 bytes for num_entries, have {len(data) - offset}")
            num_entries = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            logger.debug(f"Deserializing dict with {num_entries} entries, total data size {len(data)}, starting at offset {offset}")
            result = {}
            
            for entry_idx in range(num_entries):
                # Parse key
                if offset + 4 > len(data):
                    raise ValueError(f"Truncated dict entry {entry_idx}: need 4 bytes for key_len at offset {offset}, data len {len(data)}")
                key_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                
                if offset + key_len > len(data):
                    raise ValueError(f"Truncated dict entry {entry_idx}: need {key_len} bytes for key at offset {offset}, data len {len(data)}")
                key = data[offset:offset+key_len].decode('utf-8')
                offset += key_len
                
                # Parse value (tensor)
                if offset + 4 > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need 4 bytes for shape_len at offset {offset}, data len {len(data)}")
                shape_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                
                if offset + shape_len > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need {shape_len} bytes for shape at offset {offset}, data len {len(data)}")
                shape_json = data[offset:offset+shape_len].decode('utf-8')
                shape = tuple(json.loads(shape_json))
                offset += shape_len
                
                if offset + 4 > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need 4 bytes for dtype_len at offset {offset}, data len {len(data)}")
                dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                
                if offset + dtype_len > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need {dtype_len} bytes for dtype at offset {offset}, data len {len(data)}")
                dtype_str = data[offset:offset+dtype_len].decode('utf-8')
                offset += dtype_len
                
                if offset + 8 > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need 8 bytes for data_len at offset {offset}, data len {len(data)}")
                data_len = struct.unpack('>Q', data[offset:offset+8])[0]
                offset += 8
                
                if offset + data_len > len(data):
                    raise ValueError(f"Truncated dict entry '{key}': need {data_len} bytes for tensor data at offset {offset}, data len {len(data)}")
                tensor_bytes = data[offset:offset+data_len]
                offset += data_len
                
                result[key] = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)
                logger.debug(f"Deserialized dict entry '{key}': shape={shape}, dtype={dtype_str}, size={data_len} bytes")

        return result, checkpoint_time_ms, restore_time_ms, checkpoint_size_mb, overhead_percent, metrics, status, message

    @staticmethod
    def serialize_resume_from_checkpoint_request(
        session_id: str,
        fingerprint: str,
        modified_activation: Optional[torch.Tensor],
        layer_index: int,
        use_stored_activation: bool = False,
        return_last_token_only: bool = False,
    ) -> bytes:
        """
        Serialize a resume-from-checkpoint request (activation steering).
        
        Args:
            session_id: Session ID to resume
            modified_activation: Modified activation tensor (or None if use_stored_activation=True)
            layer_index: Layer to resume from
            use_stored_activation: If True, use server-side checkpoint (don't transfer tensor)
            return_last_token_only: If True, return only last token logits (not full sequence)
        
        Returns:
            Serialized binary data
        """
        # Serialize metadata
        metadata = {
            'session_id': session_id,
            'fingerprint': fingerprint,
            'layer_index': layer_index,
            'use_stored_activation': use_stored_activation,
            'return_last_token_only': return_last_token_only,
        }
        
        if modified_activation is not None:
            metadata['activation_shape'] = list(modified_activation.shape)
            metadata['activation_dtype'] = str(modified_activation.dtype)
        
        metadata_json = json.dumps(metadata).encode('utf-8')
        
        # Serialize activation tensor only if provided
        if modified_activation is not None:
            activation_bytes = ModelExecutionSerializer._serialize_tensor(modified_activation)
        else:
            activation_bytes = b''
        
        # Build header
        header = bytearray()
        header.append(PROTOCOL_VERSION)
        header.extend(struct.pack('>I', len(metadata_json)))
        header.extend(struct.pack('>Q', len(activation_bytes)))
        
        return bytes(header) + metadata_json + activation_bytes

    @staticmethod
    def deserialize_resume_from_checkpoint_request(data: bytes) -> Tuple[str, str, Optional[torch.Tensor], int, bool, bool]:
        """
        Deserialize a resume-from-checkpoint request.
        
        Returns:
            (session_id, fingerprint, modified_activation, layer_index, use_stored_activation, return_last_token_only)
            modified_activation will be None if use_stored_activation=True
        """
        offset = 0
        
        # Parse header
        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")
        
        metadata_len = struct.unpack('>I', data[1:5])[0]
        activation_len = struct.unpack('>Q', data[5:13])[0]
        offset = 13
        
        # Parse metadata
        metadata_json = data[offset:offset+metadata_len].decode('utf-8')
        metadata = json.loads(metadata_json)
        offset += metadata_len
        
        # Check if using stored activation
        use_stored_activation = metadata.get('use_stored_activation', False)
        return_last_token_only = metadata.get('return_last_token_only', False)
        
        # Parse activation tensor only if provided
        modified_activation = None
        if activation_len > 0 and not use_stored_activation:
            activation_bytes = data[offset:offset+activation_len]
            activation_shape = tuple(metadata['activation_shape'])
            activation_dtype = metadata['activation_dtype']
            modified_activation = ModelExecutionSerializer._deserialize_tensor(
                activation_bytes, activation_shape, activation_dtype
            )
        
        return (
            metadata['session_id'],
            metadata.get('fingerprint', ''),
            modified_activation,
            metadata['layer_index'],
            use_stored_activation,
            return_last_token_only,
        )

    @staticmethod
    def serialize_resume_from_checkpoint_response(
        result: Any,
        status: str = 'success',
        message: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """
        Serialize a resume-from-checkpoint response.
        
        Args:
            result: Model output tensor or dict
            status: Response status
            message: Optional error message
        
        Returns:
            Serialized binary data
        """
        # Determine result type
        if isinstance(result, torch.Tensor):
            result_type = RESULT_TYPE_TENSOR
            result_structure = None
        elif isinstance(result, dict):
            result_type = RESULT_TYPE_DICT
            result_structure = {
                'keys': list(result.keys()),
                'types': [type(v).__name__ for v in result.values()]
            }
        else:
            result_type = RESULT_TYPE_CUSTOM
            result_structure = {'type': type(result).__name__}
        
        # Prepare metadata
        metadata = {
            'status': status,
            'result_structure': result_structure,
        }
        if metrics:
            metadata['metrics'] = metrics
        if message:
            metadata['message'] = message
        metadata_json = json.dumps(metadata).encode('utf-8')
        
        # Serialize result data
        result_data = bytearray()
        
        if result_type == RESULT_TYPE_TENSOR and result is not None:
            shape_json = json.dumps(list(result.shape)).encode('utf-8')
            dtype_str = str(result.dtype).encode('utf-8')
            tensor_bytes = ModelExecutionSerializer._serialize_tensor(result)
            
            result_data.extend(struct.pack('>I', len(shape_json)))
            result_data.extend(shape_json)
            result_data.extend(struct.pack('>I', len(dtype_str)))
            result_data.extend(dtype_str)
            result_data.extend(struct.pack('>Q', len(tensor_bytes)))
            result_data.extend(tensor_bytes)
        
        elif result_type == RESULT_TYPE_DICT and result is not None:
            result_data.extend(struct.pack('>I', len(result)))
            for key, value in result.items():
                if isinstance(value, torch.Tensor):
                    key_bytes = key.encode('utf-8')
                    shape_json = json.dumps(list(value.shape)).encode('utf-8')
                    dtype_str = str(value.dtype).encode('utf-8')
                    tensor_bytes = ModelExecutionSerializer._serialize_tensor(value)
                    
                    result_data.extend(struct.pack('>I', len(key_bytes)))
                    result_data.extend(key_bytes)
                    result_data.extend(struct.pack('>I', len(shape_json)))
                    result_data.extend(shape_json)
                    result_data.extend(struct.pack('>I', len(dtype_str)))
                    result_data.extend(dtype_str)
                    result_data.extend(struct.pack('>Q', len(tensor_bytes)))
                    result_data.extend(tensor_bytes)
        
        # Build header
        header = bytearray()
        header.append(PROTOCOL_VERSION)
        header.extend(struct.pack('>I', len(metadata_json)))
        header.append(result_type)
        
        return bytes(header) + metadata_json + bytes(result_data)

    @staticmethod
    def deserialize_resume_from_checkpoint_response(data: bytes) -> Tuple[Any, Dict[str, Any], str, Optional[str]]:
        """
        Deserialize a resume-from-checkpoint response.
        
        Returns:
            (result, metrics, status, message)
        """
        offset = 0
        
        # Parse header
        if len(data) < 9:
            raise ValueError(f"Response too short: {len(data)} bytes")
        
        version = data[0]
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")
        
        metadata_len = struct.unpack('>I', data[1:5])[0]
        result_type = data[5]
        offset = 6
        
        # Parse metadata
        metadata_end = offset + metadata_len
        if metadata_end > len(data):
            raise ValueError(f"Metadata length exceeds message: {metadata_len}")
        
        metadata_json = data[offset:metadata_end].decode('utf-8')
        metadata = json.loads(metadata_json)
        offset = metadata_end
        
        # Parse result
        result = None
        metrics = metadata.get('metrics', {})
        status = metadata.get('status', 'success')
        message = metadata.get('message')
        if result_type == RESULT_TYPE_TENSOR and offset < len(data):
            shape_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            shape_json = data[offset:offset+shape_len].decode('utf-8')
            shape = tuple(json.loads(shape_json))
            offset += shape_len
            
            dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            dtype_str = data[offset:offset+dtype_len].decode('utf-8')
            offset += dtype_len
            
            data_len = struct.unpack('>Q', data[offset:offset+8])[0]
            offset += 8
            tensor_bytes = data[offset:offset+data_len]
            
            result = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)
        
        elif result_type == RESULT_TYPE_DICT and offset < len(data):
            num_entries = struct.unpack('>I', data[offset:offset+4])[0]
            offset += 4
            result = {}
            
            for _ in range(num_entries):
                key_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                key = data[offset:offset+key_len].decode('utf-8')
                offset += key_len
                
                shape_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                shape_json = data[offset:offset+shape_len].decode('utf-8')
                shape = tuple(json.loads(shape_json))
                offset += shape_len
                
                dtype_len = struct.unpack('>I', data[offset:offset+4])[0]
                offset += 4
                dtype_str = data[offset:offset+dtype_len].decode('utf-8')
                offset += dtype_len
                
                data_len = struct.unpack('>Q', data[offset:offset+8])[0]
                offset += 8
                tensor_bytes = data[offset:offset+data_len]
                offset += data_len
                
                result[key] = ModelExecutionSerializer._deserialize_tensor(tensor_bytes, shape, dtype_str)
        
        return result, metrics, status, message
