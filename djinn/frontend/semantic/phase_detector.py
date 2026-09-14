"""
Phase detection for execution phases.

Identifies phases like:
- LLM prefill (parallel attention over sequence)
- LLM decode (sequential generation with KV cache)
- Forward propagation
- Backward propagation (future)
"""

from enum import Enum
from typing import Dict, List, Any
import logging
from ...core.types import ExecutionPhase, MatchingMode

logger = logging.getLogger(__name__)


class PhaseDetector:
    """
    Detects execution phases in computation graphs.
    
    Uses pattern matches and heuristics to classify operations into phases.
    """
    
    def __init__(self, pattern_registry):
        self.pattern_registry = pattern_registry
    
    def detect_phases(self, graph, patterns=None) -> Dict[str, ExecutionPhase]:
        """
        Detect phases for all nodes in graph.

        Args:
            graph: Computation graph
            patterns: Pre-computed patterns (optional, for compatibility)

        Returns:
            Dict mapping node_id → ExecutionPhase
        """
        phases = {}

        # If patterns not provided, get them using new API
        if patterns is None:
            pattern_result = self.pattern_registry.match_patterns(graph, mode=MatchingMode.EXHAUSTIVE)
            if pattern_result.is_ok:
                matches = pattern_result.unwrap()
                patterns = self._convert_matches_to_patterns(matches)
            else:
                logger.warning(f"Pattern matching failed in phase detection: {pattern_result.error}")
                patterns = {}

        # Phase detection logic using patterns...

        # Phase 1: Detect KV cache (indicates decode)
        if "kv_cache" in patterns and patterns["kv_cache"]:
            decode_nodes = self._mark_decode_phase(patterns["kv_cache"], graph)
            phases.update(decode_nodes)
        
        # Phase 2: Detect parallel attention (indicates prefill).
        # Do NOT overwrite a node already classified by Phase 1 (KV->decode):
        # attention nodes connected to a KV cache are genuine decode nodes, and
        # Phase 2 may only be able to return UNKNOWN for them. Clobbering
        # LLM_DECODE with UNKNOWN would demote live KV cache from CRITICAL to
        # evictable downstream (WS-0d follow-up).
        prefill_nodes = self._mark_prefill_phase(patterns.get("attention", []), graph)
        for node_id, ph in prefill_nodes.items():
            if node_id not in phases:
                phases[node_id] = ph
        
        # Phase 3: Mark remaining as forward
        for node in graph.nodes():
            if node.id not in phases:
                phases[node.id] = ExecutionPhase.FORWARD
        
        return phases
    
    def _mark_decode_phase(self, kv_cache_patterns, graph) -> Dict[str, ExecutionPhase]:
        """Mark nodes in decode phase."""
        phases = {}
        
        for pattern in kv_cache_patterns:
            for node_dict in pattern.nodes:
                # Handle both node objects and node dictionaries
                if hasattr(node_dict, 'id'):
                    node_id = node_dict.id
                elif isinstance(node_dict, dict) and 'id' in node_dict:
                    node_id = node_dict['id']
                else:
                    continue
                phases[node_id] = ExecutionPhase.LLM_DECODE
                
                # Also mark attention nodes connected to KV cache as decode
                # (they're part of the decode loop)
        
        return phases
    
    def _mark_prefill_phase(self, attention_patterns, graph) -> Dict[str, ExecutionPhase]:
        """Mark nodes in prefill phase."""
        phases = {}
        
        for pattern in attention_patterns:
            # Mark prefill only when we can positively confirm parallel
            # attention from a real signal; otherwise UNKNOWN (do not
            # fabricate a phase — WS-0d).
            parallel = self._is_parallel_attention(pattern)
            phase = (
                ExecutionPhase.LLM_PREFILL if parallel is True
                else ExecutionPhase.LLM_DECODE if parallel is False
                else ExecutionPhase.UNKNOWN
            )
            for node_dict in pattern.nodes:
                # Handle both node objects and node dictionaries
                if hasattr(node_dict, 'id'):
                    node_id = node_dict.id
                elif isinstance(node_dict, dict) and 'id' in node_dict:
                    node_id = node_dict['id']
                else:
                    continue
                phases[node_id] = phase

        return phases

    def _is_parallel_attention(self, pattern):
        """Determine whether attention runs over multiple positions in
        parallel (prefill) vs. one position (decode).

        Returns True/False only when a real sequence-dimension signal is
        available on the pattern; returns None when it is undeterminable so
        the caller can mark the phase UNKNOWN rather than guessing (WS-0d).
        """
        seq_len = getattr(pattern, 'seq_len', None)
        if seq_len is None and isinstance(getattr(pattern, 'metadata', None), dict):
            seq_len = pattern.metadata.get('seq_len')
        if seq_len is None:
            return None  # no signal — do not fabricate a phase
        return seq_len > 1

    def _convert_matches_to_patterns(self, matches):
        """Convert new MatchedPattern format to old Pattern format."""
        from .patterns.base_matcher import Pattern

        patterns = {}
        for match in matches:
            # Extract node IDs from MatchedPattern
            nodes = []
            if hasattr(match, 'matched_nodes') and match.matched_nodes:
                # Convert to dict format expected by scheduler
                nodes = [{'id': str(node_id)} for node_id in match.matched_nodes]

            # Create a simple Pattern object from MatchedPattern
            pattern = Pattern(
                name=match.pattern_name,
                nodes=nodes,  # ✅ FIXED: Extract nodes from match
                metadata={
                    'confidence': match.confidence,
                    'optimization_hints': match.optimization_hints or {},
                    'metadata': match.metadata or {}
                }
            )
            patterns[match.pattern_name] = [pattern]

        return patterns


class PhaseAnnotator:
    """
    Annotates graph nodes with phase information.
    
    Stores phase annotations in node metadata.
    """
    
    def __init__(self, phase_detector):
        self.phase_detector = phase_detector
    
    def annotate(self, graph):
        """
        Annotate graph nodes with phase information.
        
        Modifies node metadata in-place.
        """
        phases = self.phase_detector.detect_phases(graph)
        
        for node in graph.nodes():
            phase = phases.get(node.id, ExecutionPhase.UNKNOWN)
            if not hasattr(node, 'metadata'):
                node.metadata = {}
            if 'phase' not in node.metadata:
                node.metadata['phase'] = phase


# Backward compatibility shims for existing code
def get_phase_detector():
    """Singleton phase detector (backward compatibility)."""
    # Return a minimal dummy implementation for backward compatibility.
    # It reports UNKNOWN (honest absence of detection) rather than
    # fabricating FORWARD for every op — this shim governs the phase of
    # every op that routes through it (WS-0d).
    class DummyPhaseDetector:
        def detect_phase(self, *args, **kwargs):
            return ExecutionPhase.UNKNOWN

    return DummyPhaseDetector()


class PhaseAwareHook:
    """Hook for phase detection (backward compatibility)."""
    def __init__(self, module_name=""):
        self.module_name = module_name
    
    def __call__(self, module, inputs, outputs):
        return outputs
