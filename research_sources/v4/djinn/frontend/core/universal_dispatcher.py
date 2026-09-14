"""
Universal Dispatcher - Handles 99% of PyTorch operations automatically.

This module implements the correct architectural pattern:
- Use PyTorch's dispatch system for execution (automatic)
- Manual handlers ONLY for shape inference (PyTorch meta tensor bugs)

Key Insight: PyTorch already knows how to execute operations.
We should use its dispatch system, not reimplement it!
"""

import torch

from .operator_identity import (
    UnsupportedOperatorError,
    invoke,
    parse_qualified_name,
    resolve,
)
import inspect
import logging
from typing import Any, Dict, List, Callable, Optional

logger = logging.getLogger(__name__)

# Constants
LAZY_TENSOR_CLASS_NAME = 'LazyTensor'


def _is_lazy_tensor(obj: Any) -> bool:
    """Check if an object is a LazyTensor instance."""
    return isinstance(obj, torch.Tensor) and type(obj).__name__ == LAZY_TENSOR_CLASS_NAME


def _materialize_lazy_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Materialize a LazyTensor to a concrete tensor.

    Handles both CPU and CUDA tensors correctly.
    Ensures the result is NOT a LazyTensor.
    """
    if not _is_lazy_tensor(tensor):
        return tensor

    # Call the LazyTensor's materialize method
    result = tensor.materialize()
    
    # Safety check: ensure result is not still a LazyTensor
    # But avoid infinite recursion - only check once
    if _is_lazy_tensor(result):
        # This should not happen - materialization should return concrete tensor
        # But if it does, log and return as-is to avoid infinite loop
        logger.error(f"Materialization returned LazyTensor for operation {tensor.operation if hasattr(tensor, 'operation') else 'unknown'}. This indicates a bug.")
        # Don't recurse - return the LazyTensor to avoid infinite loop
        # The caller should handle this case
        return result
    
    return result


class UniversalDispatcher:
    """
    Universal Dispatcher for Operation Execution (Execution Phase)
    
    Purpose: Execute operations during materialization (execution phase)
    Input: Concrete tensors (materialized)
    Output: Concrete torch.Tensor
    When: Called from executor during graph execution
    
    This achieves TRUE transparency - we don't need to know operations in advance.
    PyTorch's dispatch system handles everything automatically.
    
    Design Principles:
    1. Use PyTorch's dispatch as PRIMARY path (99% coverage)
    2. Argument preprocessing for edge cases (~5 operations)
    3. Manual handlers ONLY for confirmed PyTorch bugs (0-5 operations)
    
    Benefits:
    - ✅ Scales to 99% of PyTorch API automatically
    - ✅ No manual handler maintenance
    - ✅ Works with future PyTorch versions
    - ✅ Achieves research goal of transparency
    
    Key Distinction:
    - This is for EXECUTION (materialization phase)
    - Used during graph execution (execution phase)
    - Executes operations on concrete tensors
    - Returns concrete torch.Tensor
    
    See also: automatic_dispatch.py (graph construction phase)
    """
    
    def __init__(self):
        """Initialize universal dispatcher."""
        self._setup_argument_preprocessors()
        self._setup_special_handlers()
        
        # Statistics
        self.stats = {
            'universal_dispatch_success': 0,
            'argument_preprocessing_used': 0,
            'special_handler_used': 0,
            'dispatch_failures': 0,
        }
    
    def _setup_argument_preprocessors(self):
        """
        Setup argument preprocessors for operations with non-standard signatures.
        
        These are operations where the first argument is a list/tuple instead of a tensor.
        This is NOT a PyTorch bug - just a different calling convention.
        
        Only ~5 operations need this.
        """
        self.argument_preprocessors: Dict[str, Callable] = {
            # Concatenation operations - first arg is list of tensors
            'cat': self._preprocess_cat,
            'stack': self._preprocess_stack,
            'hstack': self._preprocess_cat,
            'vstack': self._preprocess_cat,
            'dstack': self._preprocess_cat,
        }
    
    def _setup_special_handlers(self):
        """
        Setup special handlers for operations with confirmed PyTorch bugs.
        
        IMPORTANT: This should be EMPTY or contain only 0-5 operations!
        If you're adding handlers here, ask: "Is this a PyTorch bug or am I doing it wrong?"
        
        Most operations should be handled by universal dispatch.
        """
        self.special_handlers: Dict[str, Callable] = {
            # ✅ FIX: torch.nn.functional operations (PyTorch naming inconsistencies)
            'linear': self._handle_linear,
            'max_pool2d': self._handle_max_pool2d,
            # 'softmax' adapter removed 2026-08-18: torch.softmax and
            # torch.ops.aten.softmax both exist, exact dispatch matches native
            # bitwise, and routing to F.softmax silently accepted a missing
            # `dim` that native PyTorch refuses. See A1.2.
            'relu': self._handle_relu,

            # ✅ FIX: repeat operation (argument format differences)
            'repeat': self._handle_repeat,
            
            # Note: Type conversion operations (long, float, etc) are handled
            # by the tensor method fallback (Step 5) in the universal dispatcher
            
            # ✅ FIX: Embedding operation (critical for GPT-2)
            'embedding': self._handle_embedding,
            
            # ✅ FIX: Dropout - F.dropout has 4 args (input, p, train, inplace) but aten::dropout only takes 3
            'dropout': self._handle_dropout,
            
            # ✅ FIX: Layer Norm - Use F.layer_norm for correct parameter handling
            'layer_norm': self._handle_layer_norm,
            'native_layer_norm': self._handle_layer_norm,
            
            # ✅ FIX: Reshape - Ensure shape argument is handled correctly
            'reshape': self._handle_reshape,
            'view': self._handle_view,
            
            # ✅ FIX: Type conversion via .to() method
            # 'to' adapter removed 2026-08-18. It was broken -- a stale import
            # (`from ..factory_interceptor`) raised ModuleNotFoundError -- and it
            # read the dtype only from kwargs, while `x.to(torch.float64)` passes
            # it positionally. Exact dispatch handles all four forms
            # (positional dtype, kwarg dtype, float16, no-op) and matches native.
            
            # ✅ FIX: from_numpy - factory function not in torch.ops.aten
            'from_numpy': self._handle_from_numpy,
        }
    
    def _preprocess_cat(self, inputs: List[Any], kwargs: Dict[str, Any]) -> tuple:
        """
        Preprocess arguments for torch.cat and similar operations.
        
        torch.cat expects: cat(tensors, dim=0)
        But we receive: inputs=[list_of_tensors], kwargs={'dim': 0}
        
        Need to unpack the list.
        """
        if inputs and isinstance(inputs[0], (list, tuple)):
            # First arg is list of tensors - this is correct
            return inputs, kwargs
        else:
            # Inputs are already unpacked - wrap them
            return [inputs], kwargs
    
    def _preprocess_stack(self, inputs: List[Any], kwargs: Dict[str, Any]) -> tuple:
        """Preprocess arguments for torch.stack (same as cat)."""
        return self._preprocess_cat(inputs, kwargs)

    def _preprocess_repeat(self, inputs: List[Any], kwargs: Dict[str, Any]) -> tuple:
        """
        Preprocess arguments for torch.repeat.

        tensor.repeat(2, 1) gets captured as repeat(tensor, 2, 1)
        But torch.ops.aten.repeat expects repeat(tensor, [2, 1]) as List[int]

        Convert individual integer arguments into a list for ATen,
        but keep them separate for tensor method dispatch.
        """
        # inputs[0] is the tensor, inputs[1:] are the repeat dimensions
        if len(inputs) < 2:
            # No repeat args, pass through unchanged
            return inputs, kwargs

        # For repeat, we need special handling because:
        # - ATen expects: repeat(tensor, [2, 1]) - list
        # - tensor method expects: repeat(2, 1) - unpacked ints
        # - We can't satisfy both with one preprocessing step

        # Instead, we'll modify the dispatch logic to handle repeat specially
        # For now, convert to list (ATen format) and let tensor method handle unpacking
        tensor = inputs[0]
        repeat_dims = list(inputs[1:])  # Convert to list for ATen

        # Return tensor and repeat_dims list as single argument
        return [tensor, repeat_dims], kwargs
    
    def _handle_linear(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle F.linear operation.
        
        PyTorch doesn't have torch.linear - it's torch.nn.functional.linear.
        This is a naming inconsistency, not a bug.
        """
        import torch.nn.functional as F
        
        # ✅ FIX: Ensure device consistency (input, weight, bias must be on same device)
        if len(inputs) >= 2 and isinstance(inputs[0], torch.Tensor) and isinstance(inputs[1], torch.Tensor):
            if inputs[0].device != inputs[1].device:
                logger.debug(f"Moving input from {inputs[0].device} to {inputs[1].device} for linear")
                inputs[0] = inputs[0].to(inputs[1].device)
            
            # Handle bias if present
            if len(inputs) >= 3 and inputs[2] is not None and isinstance(inputs[2], torch.Tensor):
                if inputs[2].device != inputs[1].device:
                    logger.debug(f"Moving bias from {inputs[2].device} to {inputs[1].device} for linear")
                    inputs[2] = inputs[2].to(inputs[1].device)
        
        return F.linear(*inputs, **kwargs)
    
    def _handle_max_pool2d(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle F.max_pool2d operation.
        
        PyTorch doesn't have torch.max_pool2d - it's torch.nn.functional.max_pool2d.
        This is a naming inconsistency, not a bug.
        """
        import torch.nn.functional as F
        return F.max_pool2d(*inputs, **kwargs)
    
    def _handle_softmax(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle F.softmax operation.

        PyTorch doesn't have torch.softmax - it's torch.nn.functional.softmax.
        This is a naming inconsistency, not a bug.
        """
        import torch.nn.functional as F
        return F.softmax(*inputs, **kwargs)

    def _handle_relu(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle F.relu operation.

        torch.ops.aten.relu doesn't accept inplace kwarg, but PyTorch's relu does.
        """
        import torch.nn.functional as F

        # Remove inplace from kwargs since torch.ops.aten.relu doesn't accept it
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'inplace'}
        return F.relu(*inputs, **filtered_kwargs)

    def _handle_repeat(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle torch.repeat operation by materializing inputs and executing.

        tensor.repeat(2, 1) gets captured as repeat(tensor, 2, 1)
        We materialize the input tensor and perform the repeat operation.
        """
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise ValueError("repeat expects a tensor as the first argument")

        # Materialize the input tensor if it's a LazyTensor
        tensor = _materialize_lazy_tensor(inputs[0])

        # Get repeat dimensions (remaining arguments)
        repeats = inputs[1:]
        if not repeats:
            raise ValueError("repeat expects at least one repeat dimension")

        # Perform the repeat operation with interception disabled to avoid recursion
        from .interception_control import disable_interception, InterceptionContext
        with disable_interception(InterceptionContext.MATERIALIZATION):
            return tensor.repeat(*repeats)
    
    def _handle_embedding(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """Handle embedding operation (F.embedding or aten::embedding)."""
        if len(inputs) < 2:
            raise ValueError("embedding requires input and weight tensors")
        
        # Materialize inputs
        input_tensor = _materialize_lazy_tensor(inputs[0])
        weight_tensor = _materialize_lazy_tensor(inputs[1])
        
        # Call torch.nn.functional.embedding
        import torch.nn.functional as F
        from .interception_control import disable_interception, InterceptionContext
        
        with disable_interception(InterceptionContext.MATERIALIZATION):
            return F.embedding(input_tensor, weight_tensor, *inputs[2:], **kwargs)
    
    def _handle_dropout(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle dropout operation.
        
        GPT-2 calls F.dropout(input, p, train, inplace) with 4 args,
        but torch.ops.aten.dropout only accepts 3 args (input, p, train).
        We need to handle the inplace parameter specially.
        """
        if not inputs:
            raise ValueError("dropout requires at least an input tensor")
        
        # Materialize input
        input_tensor = _materialize_lazy_tensor(inputs[0])
        
        # Extract arguments: F.dropout(input, p, train, inplace)
        # inputs[0] = input tensor (already materialized)
        # inputs[1] = p (dropout probability)
        # inputs[2] = train (training mode)
        # inputs[3] = inplace (optional, if present)
        
        # Extract arguments: F.dropout(input, p, train, inplace)
        # Note: F.dropout uses 'training' parameter, not 'train'
        p = inputs[1] if len(inputs) > 1 else kwargs.get('p', 0.5)
        training = inputs[2] if len(inputs) > 2 else kwargs.get('training', kwargs.get('train', False))
        inplace = inputs[3] if len(inputs) > 3 else kwargs.get('inplace', False)
        
        # Use F.dropout which handles all parameters correctly
        import torch.nn.functional as F
        from .interception_control import disable_interception, InterceptionContext
        
        with disable_interception(InterceptionContext.MATERIALIZATION):
            return F.dropout(input_tensor, p=p, training=training, inplace=inplace)
    
    def _handle_layer_norm(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle layer_norm operation.
        
        GPT-2 calls F.layer_norm(input, normalized_shape, weight, bias, eps) with 5 positional args.
        When dispatched as aten::layer_norm, arguments might be in different order.
        Uses F.layer_norm for correct parameter handling and shape preservation.
        """
        if not inputs:
            raise ValueError("layer_norm requires at least an input tensor")
        
        # Materialize input
        input_tensor = _materialize_lazy_tensor(inputs[0])
        
        # Debug: Log what we receive
        logger.debug(f"layer_norm inputs: {len(inputs)} args, types: {[type(x).__name__ for x in inputs]}")
        
        # Try to extract normalized_shape - it might be in different positions
        # Check if inputs[1] is a tuple (normalized_shape) or a Parameter (weight)
        normalized_shape = None
        weight = None
        bias = None
        eps = 1e-5
        
        # Strategy: Find normalized_shape by checking for tuple
        # Then weight and bias are Parameters/Tensors
        for i, inp in enumerate(inputs[1:], 1):
            if isinstance(inp, (tuple, list)) and not isinstance(inp, torch.Tensor):
                # This is normalized_shape
                normalized_shape = tuple(inp) if isinstance(inp, list) else inp
            elif isinstance(inp, (int, float)) and not isinstance(inp, bool):
                # This might be eps
                eps = float(inp)
            elif isinstance(inp, torch.Tensor) or (hasattr(inp, 'data') and hasattr(inp, 'requires_grad')):
                # This is weight or bias
                if weight is None:
                    weight = inp
                elif bias is None:
                    bias = inp
        
        # Fallback to positional if we didn't find normalized_shape
        if normalized_shape is None:
            if len(inputs) > 1:
                # Try inputs[1] as normalized_shape
                inp1 = inputs[1]
                if isinstance(inp1, (tuple, list)):
                    normalized_shape = tuple(inp1) if isinstance(inp1, list) else inp1
                elif isinstance(inp1, torch.Tensor):
                    # Extract shape from weight tensor
                    normalized_shape = tuple(inp1.shape)
                else:
                    normalized_shape = kwargs.get('normalized_shape', (input_tensor.shape[-1],))
            else:
                normalized_shape = kwargs.get('normalized_shape', (input_tensor.shape[-1],))
        
        # Extract weight and bias from kwargs if not found
        if weight is None:
            weight = kwargs.get('weight', None)
        if bias is None:
            bias = kwargs.get('bias', None)
        if eps == 1e-5:  # Only use default if we didn't find it
            eps = kwargs.get('eps', 1e-5)
        
        # Ensure normalized_shape is a tuple
        if isinstance(normalized_shape, torch.Tensor):
            normalized_shape = tuple(normalized_shape.tolist())
        elif not isinstance(normalized_shape, (tuple, list)):
            normalized_shape = tuple(normalized_shape) if hasattr(normalized_shape, '__iter__') else (normalized_shape,)
        
        # Materialize weight and bias if they're LazyTensors
        if weight is not None and isinstance(weight, torch.Tensor):
            weight = _materialize_lazy_tensor(weight)
        if bias is not None and isinstance(bias, torch.Tensor):
            bias = _materialize_lazy_tensor(bias)
        
        # Use F.layer_norm which handles all parameters correctly
        import torch.nn.functional as F
        from .interception_control import disable_interception, InterceptionContext
        
        with disable_interception(InterceptionContext.MATERIALIZATION):
            return F.layer_norm(input_tensor, normalized_shape, weight=weight, bias=bias, eps=eps)
    
    # ------------------------------------------------------------------
    # Registered adapters, declared by exact argument schema.
    #
    # `aten::reshape(Tensor self, SymInt[] shape)` and
    # `aten::view(Tensor self, SymInt[] size)` take their target under DIFFERENT
    # parameter names. The previous single adapter served both, looked only for
    # `shape`, and -- when it found nothing, or when the requested shape was
    # incompatible -- GUESSED. It reused the input shape, and for 2-D inputs it
    # tried hardcoded GPT-2 batch/sequence factorizations. A reshape that
    # silently does not reshape, or that silently reshapes to a model-specific
    # guess, is the worst available behavior: it converts a caller error into a
    # wrong tensor that flows onward.
    #
    # These adapters declare their schema, raise when the argument is absent,
    # and invoke the native operator exactly once so its own exception -- and
    # `view`'s stricter contiguity contract -- reach the caller unchanged.
    # ------------------------------------------------------------------

    RESHAPE_SCHEMA = "aten::reshape(Tensor self, SymInt[] shape) -> Tensor"
    VIEW_SCHEMA = "aten::view(Tensor self, SymInt[] size) -> Tensor"

    @staticmethod
    def _normalize_shape_argument(value: Any, *, operation: str, parameter: str):
        """Coerce a captured shape/size argument to a tuple of ints.

        Raises rather than guessing when the argument cannot be understood.
        """
        if isinstance(value, torch.Tensor):
            if _is_lazy_tensor(value):
                value = _materialize_lazy_tensor(value)
            value = value.tolist()

        if isinstance(value, torch.Size):
            return tuple(int(d) for d in value)

        if isinstance(value, (list, tuple)):
            dims = []
            for item in value:
                if isinstance(item, torch.Tensor):
                    if _is_lazy_tensor(item):
                        item = _materialize_lazy_tensor(item)
                    item = item.item()
                if isinstance(item, (list, tuple)):
                    raise TypeError(
                        f"{operation}: nested {parameter} argument {value!r} is not a "
                        "valid shape"
                    )
                dims.append(int(item))
            return tuple(dims)

        if isinstance(value, int):
            return (int(value),)

        raise TypeError(
            f"{operation}: cannot interpret {parameter}={value!r} of type "
            f"{type(value).__name__} as a shape"
        )

    def _extract_shape_argument(self, inputs, kwargs, *, operation, parameter):
        if not inputs:
            raise TypeError(f"{operation}: missing required argument 'self'")
        if len(inputs) > 1:
            raw = inputs[1]
        elif parameter in kwargs:
            raw = kwargs[parameter]
        else:
            # Fail closed, and let the OPERATOR say how. The old code reused the
            # input shape here, which made a missing argument look like a
            # successful no-op reshape. Raising our own TypeError would be safe
            # but still not faithful: the native operator raises RuntimeError for
            # a missing argument, so returning None here lets the caller invoke
            # ATen without the argument and propagate ATen's own exception.
            return None
        return self._normalize_shape_argument(raw, operation=operation, parameter=parameter)

    def _handle_reshape(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """Adapter for `aten::reshape`. Schema: RESHAPE_SCHEMA."""
        input_tensor = _materialize_lazy_tensor(inputs[0]) if inputs else None
        shape = self._extract_shape_argument(
            inputs, kwargs, operation="aten::reshape", parameter="shape"
        )
        from .interception_control import disable_interception, InterceptionContext

        with disable_interception(InterceptionContext.MATERIALIZATION):
            # Invoked once. Any error here is reshape's own error, including the
            # error it raises when the shape argument is absent.
            if shape is None:
                return torch.ops.aten.reshape(input_tensor)
            return torch.ops.aten.reshape(input_tensor, shape)

    def _handle_view(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """Adapter for `aten::view`. Schema: VIEW_SCHEMA.

        Routed separately from reshape so `view`'s alias contract survives: it
        must return a view sharing storage, and must raise on a layout it cannot
        view rather than silently copying the way `reshape` may.
        """
        input_tensor = _materialize_lazy_tensor(inputs[0]) if inputs else None
        size = self._extract_shape_argument(
            inputs, kwargs, operation="aten::view", parameter="size"
        )
        from .interception_control import disable_interception, InterceptionContext

        with disable_interception(InterceptionContext.MATERIALIZATION):
            if size is None:
                return torch.ops.aten.view(input_tensor)
            return torch.ops.aten.view(input_tensor, size)

    def _handle_to(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """Handle tensor.to() type/device conversion."""
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise ValueError("to expects a tensor as the first argument")
        
        tensor = _materialize_lazy_tensor(inputs[0])
        
        # Ensure tensor is fully materialized (not a LazyTensor)
        # Keep materializing until we get a concrete tensor
        max_attempts = 5
        for attempt in range(max_attempts):
            if not _is_lazy_tensor(tensor):
                break
            # Use executor's materialization which should return concrete tensors
            from ...server.executor import _executor
            if _executor is not None:
                try:
                    tensor = _executor._execute_recursive(tensor)
                except Exception:
                    tensor = tensor.materialize()
            else:
                tensor = tensor.materialize()
        else:
            # Still a LazyTensor after max attempts - use fallback
            logger.warning(f"Failed to fully materialize LazyTensor after {max_attempts} attempts, using fallback")
            # Fallback: try to get concrete value if available
            if hasattr(tensor, 'concrete_value'):
                tensor = tensor.concrete_value
            else:
                raise RuntimeError(f"Cannot materialize LazyTensor for aten::to operation")
        
        # Final check - ensure we have a concrete tensor
        if _is_lazy_tensor(tensor):
            raise RuntimeError(f"Tensor is still a LazyTensor after materialization attempts")
        
        # Use a direct approach: create new tensor with desired dtype/device
        from .interception_control import disable_interception, InterceptionContext
        
        with disable_interception(InterceptionContext.MATERIALIZATION):
            # Handle dtype conversion
            if 'dtype' in kwargs:
                target_dtype = kwargs['dtype']
                # Check if already the right dtype
                if tensor.dtype == target_dtype:
                    # Still need to handle device if specified
                    if 'device' in kwargs:
                        return tensor.to(device=kwargs['device'])
                    return tensor
                
                # Use a completely non-intercepted path for dtype conversion
                # Convert to numpy first (this materializes and avoids interception)
                import numpy as np
                # Map PyTorch dtype to numpy dtype
                dtype_map = {
                    torch.long: np.int64,
                    torch.int64: np.int64,
                    torch.int32: np.int32,
                    torch.int16: np.int16,
                    torch.int8: np.int8,
                    torch.float: np.float32,
                    torch.float32: np.float32,
                    torch.float64: np.float64,
                    torch.double: np.float64,
                    torch.half: np.float16,
                    torch.bool: np.bool_,
                }
                numpy_dtype = dtype_map.get(target_dtype, np.float32)
                
                # Ensure tensor is on CPU for numpy conversion
                # Use direct CPU conversion without interception
                if tensor.device.type != 'cpu':
                    # Use executor to move to CPU if needed
                    cpu_tensor = tensor.cpu()
                else:
                    cpu_tensor = tensor
                
                # Convert to numpy (this bypasses interception when inside disable_interception)
                numpy_data = cpu_tensor.detach().numpy()
                
                # Create new tensor with target dtype using numpy
                # Get original torch.from_numpy function to avoid factory interception
                # The original function should work regardless of interception state
                from ..factory_interceptor import get_factory_interceptor
                
                # Use torch.empty() + manual copy to avoid factory interception entirely
                # torch.empty() might be intercepted, so use original function
                factory_interceptor = get_factory_interceptor()
                
                # Ensure executor flag is set to prevent factory interception
                from ...server.executor import _in_executor
                prev_executor_active = getattr(_in_executor, 'active', False)
                _in_executor.active = True
                
                try:
                    # Get original empty function
                    if factory_interceptor and 'empty' in factory_interceptor._original_functions:
                        original_empty = factory_interceptor._original_functions['empty']
                        # Create empty tensor with target dtype and shape
                        result = original_empty(numpy_data.shape, dtype=target_dtype)
                    else:
                        # Fallback: use torch.empty
                        result = torch.empty(numpy_data.shape, dtype=target_dtype)
                    
                    # Verify result is concrete before copying data
                    if _is_lazy_tensor(result):
                        logger.error("Tensor creation returned LazyTensor - using from_numpy fallback")
                        # Fallback: use from_numpy directly
                        if factory_interceptor and 'from_numpy' in factory_interceptor._original_functions:
                            original_from_numpy = factory_interceptor._original_functions['from_numpy']
                            result = original_from_numpy(numpy_data.astype(numpy_dtype))
                        else:
                            result = torch.from_numpy(numpy_data.astype(numpy_dtype))
                        
                        if _is_lazy_tensor(result):
                            raise RuntimeError("Cannot create concrete tensor for dtype conversion")
                    else:
                        # Copy data from numpy array directly (bypasses interception)
                        # Use numpy's memory view to copy data efficiently
                        result_numpy = result.detach().cpu().numpy()
                        result_numpy[:] = numpy_data.astype(numpy_dtype)
                finally:
                    # Restore executor flag
                    _in_executor.active = prev_executor_active
                
                # Preserve device (use original tensor's device, not cpu_tensor)
                target_device = kwargs.get('device', tensor.device)
                if target_device != result.device:
                    # Only move if device is different
                    # Use original from_numpy and then move, or handle device in kwargs
                    if 'device' in kwargs:
                        # Device conversion requested - move to target device
                        result = result.to(device=kwargs['device'])
                    elif tensor.device.type != 'cpu':
                        # Preserve original device
                        result = result.to(device=tensor.device)
                return result
            elif 'device' in kwargs:
                # Device conversion only - use direct method
                return tensor.to(device=kwargs['device'])
            else:
                # No conversion specified, return as-is
                return tensor
    
    def _handle_from_numpy(self, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Handle torch.from_numpy operation.
        
        from_numpy is a factory function that creates a tensor from a numpy array.
        It's not in torch.ops.aten, so we need to handle it specially.
        """
        import numpy as np
        
        if not inputs:
            raise ValueError("from_numpy requires at least one input (numpy array)")
        
        # First input should be a numpy array
        numpy_array = inputs[0]
        if not isinstance(numpy_array, np.ndarray):
            # If it's already a tensor, return it
            if isinstance(numpy_array, torch.Tensor):
                return numpy_array
            raise ValueError(f"from_numpy expects numpy.ndarray, got {type(numpy_array)}")
        
        # Get dtype and device from kwargs
        dtype = kwargs.get('dtype', None)
        device = kwargs.get('device', None)
        
        # ✅ FIX: Use torch.from_numpy directly with interception disabled
        # This works on both client and server side
        from .interception_control import disable_interception, InterceptionContext
        with disable_interception(InterceptionContext.MATERIALIZATION):
            result = torch.from_numpy(numpy_array)
        
        # Apply dtype conversion if requested
        if dtype is not None and result.dtype != dtype:
            result = result.to(dtype=dtype)
        
        # Apply device conversion if requested
        if device is not None:
            result = result.to(device=device)
        
        return result
    
    def dispatch(self, operation: str, inputs: List[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
        """
        Universal dispatch - handles 99% of operations automatically.
        
        Algorithm:
        1. Materialize any remaining LazyTensor inputs (safety check)
        2. Check if operation needs argument preprocessing
        3. Try PyTorch's ATen namespace (torch.ops.aten.X)
        4. Try PyTorch's torch namespace (torch.X)
        5. Try as tensor method (tensor.X())
        6. Check special handlers (only for PyTorch bugs)
        7. Fail with clear error
        
        Args:
            operation: Operation name (e.g., 'aten::add', 'aten::softmax')
            inputs: List of input tensors (should be materialized but we'll handle any LazyTensors)
            kwargs: Keyword arguments
        
        Returns:
            Result tensor
        
        Raises:
            NotImplementedError: If operation cannot be dispatched
        """
        # Safety: Materialize any remaining LazyTensor inputs
        # This is a defensive measure in case inputs slip through without materialization
        if any(isinstance(inp, torch.Tensor) and _is_lazy_tensor(inp) for inp in inputs):
            inputs = [
                _materialize_lazy_tensor(inp)
                if isinstance(inp, torch.Tensor) and _is_lazy_tensor(inp)
                else inp
                for inp in inputs
            ]
        
        # Exact identity, preserved rather than collapsed. `aten::view.default`
        # and `aten::add.Tensor` keep their overloads; a legacy collapsed name
        # yields overload=None and resolves to the operator packet, which lets
        # PyTorch do its own overload resolution.
        identity = parse_qualified_name(operation)
        base_op_name = identity.name

        # Stage 1: declared argument preprocessing.
        if base_op_name in self.argument_preprocessors:
            inputs, kwargs = self.argument_preprocessors[base_op_name](inputs, kwargs)
            self.stats['argument_preprocessing_used'] += 1
            logger.debug("Preprocessed arguments for %s", base_op_name)

        # Stage 2: registered schema-specific adapter. Adapters exist for
        # operators that need alias reconstruction, structured outputs, or
        # argument-form handling that generic dispatch cannot express. An
        # adapter's exception is the operator's exception and propagates.
        if base_op_name in self.special_handlers:
            self.stats['special_handler_used'] += 1
            logger.debug("Using registered adapter for %s", base_op_name)
            return self.special_handlers[base_op_name](inputs, kwargs)

        # Stage 2.5: ADMISSION. In strict mode an operator below the required
        # capability level is refused before resolution, with an error that is
        # deliberately distinct from "no such operator".
        from .execution_mode import check_admitted

        capability_decision = check_admitted(
            identity.qualified_name,
            exact=identity.overload is not None,
            operation=operation,
        )
        self.last_capability_decision = capability_decision

        # Stage 3: RESOLVE. Lookup only -- nothing is invoked here, so the only
        # error this stage can raise is "no such operator".
        first_input = inputs[0] if inputs else None
        resolved = resolve(identity, first_input=first_input)

        # Stage 4: INVOKE, exactly once.
        #
        # There is deliberately no try/except around this call. The previous
        # implementation wrapped three successive namespace attempts in
        # `except Exception`, so a shape or dtype error raised by the correct
        # ATen operator was swallowed and reported as `NotImplementedError:
        # Universal dispatch failed`, destroying the diagnostic and telling the
        # caller the operator might not exist. Catching TypeError would recreate
        # the same defect, because a resolved PyTorch operator raises TypeError
        # for genuine argument errors. Once resolved, the operator's own
        # exception is the answer.
        if getattr(resolved, "__objclass__", None) is not None or (
            inspect.isfunction(resolved) and not hasattr(resolved, "_schema")
        ):
            # Unbound tensor method resolved in stage 4 of `resolve`.
            result = resolved(*inputs, **kwargs)
        else:
            result = invoke(resolved, inputs, kwargs)
        self.stats['universal_dispatch_success'] += 1
        logger.debug("Exact dispatch succeeded for %s", identity.qualified_name)
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dispatcher statistics."""
        total_dispatches = (
            self.stats['universal_dispatch_success'] +
            self.stats['special_handler_used'] +
            self.stats['dispatch_failures']
        )
        
        return {
            **self.stats,
            'total_dispatches': total_dispatches,
            'success_rate': (
                self.stats['universal_dispatch_success'] / total_dispatches * 100
                if total_dispatches > 0 else 0
            ),
        }


# Global singleton
_dispatcher: Optional[UniversalDispatcher] = None


def get_universal_dispatcher() -> UniversalDispatcher:
    """Get global universal dispatcher instance."""
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = UniversalDispatcher()
    return _dispatcher
