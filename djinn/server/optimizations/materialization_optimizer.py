"""Compatibility interfaces for the unsupported legacy stream materializer.

Execution and installation refuse explicitly; ordinary local materialization
uses GraphBuilder/SimpleExecutor directly. This module claims no stream overlap
or fused execution. Its schedule records remain available for inspection.
"""

import torch
import torch.cuda
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class OperationSchedule:
    """Schedule for optimized execution"""
    operation_id: int
    operation_name: str
    input_ids: List[int]
    output_id: int
    kwargs: Dict[str, Any] = None
    can_fuse_with_next: bool = False

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}


class MaterializationOptimizer:
    """Inspect legacy schedules; optimized execution is unsupported."""
    
    def __init__(self, enable_pinned_memory=True, enable_streams=True):
        self.enable_pinned_memory = enable_pinned_memory
        self.enable_streams = enable_streams
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.compute_stream = None
        self.transfer_stream = None

    def build_schedule(self, root_lazy_tensor) -> List[OperationSchedule]:
        """Build a dependency-ordered schedule for inspection only."""
        schedule = []
        visited = set()
        op_counter = [0]  # Counter for operation IDs
        
        def build_schedule_recursive(lt) -> int:
            """Build schedule recursively, return operation ID"""
            lt_id = id(lt)
            
            if lt_id in visited:
                logger.debug(f"Already visited {lt.operation} (id={lt_id}), returning ID")
                return lt_id
            
            visited.add(lt_id)
            logger.debug(f"Building schedule for {lt.operation} (id={lt_id}), inputs={len(lt.inputs)}")
            
            # Schedule inputs first (DFS post-order)
            input_ids = []
            for i, inp in enumerate(lt.inputs):
                from ...frontend.core.lazy_tensor import LazyTensor
                if isinstance(inp, LazyTensor):
                    inp_id = build_schedule_recursive(inp)
                    input_ids.append(inp_id)
                    logger.debug(f"  Input {i}: LazyTensor {inp.operation} -> ID {inp_id}")
                else:
                    # Concrete input - register it
                    inp_id = id(inp)
                    input_ids.append(inp_id)
                    logger.debug(f"  Input {i}: Concrete -> ID {inp_id}")
            
            # Schedule this operation
            op_id = op_counter[0]
            op_counter[0] += 1
            
            logger.debug(f"Scheduling {lt.operation}: op_id={op_id}, input_ids={input_ids}, output_id={lt_id}")
            
            schedule_entry = OperationSchedule(
                operation_id=op_id,
                operation_name=lt.operation,
                input_ids=input_ids,
                output_id=lt_id,
                kwargs=lt.kwargs if hasattr(lt, 'kwargs') else {},
                can_fuse_with_next=self._can_fuse(lt)
            )
            schedule.append(schedule_entry)
            
            return lt_id
        
        build_schedule_recursive(root_lazy_tensor)
        return schedule
    
    def _can_fuse(self, lt) -> bool:
        """Check if operation can be fused with next for efficiency"""
        # Element-wise ops are fusible
        fusible_ops = {
            'aten::relu', 'aten::sigmoid', 'aten::tanh',
            'aten::neg', 'aten::abs', 'aten::exp', 'aten::log'
        }
        return lt.operation in fusible_ops
    
    def execute_optimized(self, root_lazy_tensor, executor) -> torch.Tensor:
        """Refuse the incomplete execution mechanism before doing any work."""
        raise NotImplementedError(
            "The legacy stream materializer is not qualified; use the ordinary "
            "LazyTensor/SimpleExecutor path. No optimized schedule was executed."
        )

    def _execute_sequential(self, *args, **kwargs):
        raise NotImplementedError("Legacy optimized scheduling is not supported")

    def _execute_with_streams(self, *args, **kwargs):
        raise NotImplementedError("Legacy optimized scheduling is not supported")


class PinnedMemoryPool:
    """Reusable pinned memory for efficient CPU↔GPU transfers"""
    
    def __init__(self, pool_size_mb: int = 256):
        self.pool_size_bytes = pool_size_mb * 1024 * 1024
        self.pinned_buffers: Dict[int, torch.Tensor] = {}
        self.available_buffers: List[torch.Tensor] = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def allocate(self, size_bytes: int) -> torch.Tensor:
        """Allocate pinned memory buffer"""
        # Find suitable buffer
        for buf in self.available_buffers:
            if buf.numel() * buf.element_size() >= size_bytes:
                self.available_buffers.remove(buf)
                return buf
        
        # Allocate new
        if torch.cuda.is_available():
            buf = torch.empty(size_bytes, dtype=torch.uint8, device='cpu',
                            pin_memory=True)
        else:
            buf = torch.empty(size_bytes, dtype=torch.uint8)
        
        return buf
    
    def release(self, buffer: torch.Tensor):
        """Release buffer back to pool"""
        if len(self.available_buffers) * buffer.numel() * buffer.element_size() < self.pool_size_bytes:
            self.available_buffers.append(buffer)


class BatchMaterializer:
    """Batch multiple materializations for efficiency"""
    
    def __init__(self, optimizer: MaterializationOptimizer):
        self.optimizer = optimizer
        self.pending_materializations: List[torch.Tensor] = []
    
    def add_pending(self, lazy_tensor):
        """Queue materialization"""
        self.pending_materializations.append(lazy_tensor)
    
    def materialize_batch(self, executor) -> List[torch.Tensor]:
        """Execute all pending materializations efficiently"""
        if not self.pending_materializations:
            return []
        
        results = []
        
        # Execute with minimal synchronization
        for lt in self.pending_materializations:
            result = self.optimizer.execute_optimized(lt, executor)
            results.append(result)
        
        self.pending_materializations.clear()
        return results


def optimize_materialization_for_executor(executor):
    """Refuse the incomplete optimizer without mutating the working executor."""
    raise NotImplementedError("Legacy optimized materialization is not supported")
