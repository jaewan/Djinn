"""
djinn/core/fingerprint_policy.py

Collision-resistant, tenant-safe model fingerprinting.

This implements Phase 0 of the redesign plan: Fingerprint Policy Specification.
"""

import hashlib
import json
import logging
import threading
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

logger = logging.getLogger(__name__)

# Try to import xxhash for fast hashing, fallback to hashlib if not available
try:
    import xxhash
    XXHASH_AVAILABLE = True
except ImportError:
    XXHASH_AVAILABLE = False
    logger.warning(
        "xxhash not available, falling back to hashlib.sha256 for fingerprinting. "
        "Install xxhash for better performance: pip install xxhash"
    )


@dataclass
class FingerprintConfig:
    """Compatibility options; v3 concrete identities always hash full state.

    Sampling and hub-comparison options remain available to diagnostic helpers;
    neither can authorize a concrete model identity.
    """
    
    # Algorithm selection
    hash_algorithm: str = 'xxhash64'  # Fast non-crypto hash
    
    # Size thresholds (in GB)
    large_model_threshold: float = 10.0
    
    # Sampling for large models
    sample_rate: float = 0.01  # 1% sampling
    sample_seed_base: int = 42  # For reproducibility
    
    # HuggingFace verification
    verify_hf_weights: bool = False  # Check if weights match hub (default: False for performance)
    hf_sample_params: list = None  # Params to check
    
    def __post_init__(self):
        if self.hf_sample_params is None:
            # Default: check first and last layer
            self.hf_sample_params = [
                'lm_head.weight',
                'model.embed_tokens.weight',
                'transformer.wte.weight',  # GPT-style
                'transformer.h.0.mlp.c_fc.weight',
            ]


class FingerprintPolicy:
    """Identity for immutable remote model registration.

    Concrete models use complete persistent state (parameters and buffers),
    architecture/configuration, dtype and shape. Ghost models have no bytes to
    hash: they use checkpoint revision and parameter metadata, which the service
    must bind to its verified immutable load. Weak cache entries are invalidated
    by normal PyTorch tensor version/placement changes.
    """

    VERSION = 'v3'  # Full persistent state, including dtype and buffers.
    
    def __init__(self, config: Optional[FingerprintConfig] = None):
        self.config = config or FingerprintConfig()
        self._hf_model_cache = {}  # Cache for HF model verification
        
        # CRITICAL: Cache fingerprints to avoid recomputing on every call
        # Key: (model_id, tenant_id, version_tag) -> (fingerprint, metadata)
        # Uses weak references to avoid memory leaks
        self._fingerprint_cache: WeakKeyDictionary = WeakKeyDictionary()
        self._cache_lock = threading.RLock()

    def _cache_signature(self, model: nn.Module, arch_hash: str):
        """Cheap mutation/placement fence; never hold an id without its owner.

        Normal PyTorch writes update version counters. Inference tensors without
        a version counter cannot use this cache. Writes through unsafe `.data`
        aliases bypass PyTorch's own versioning and are outside this immutable
        registration contract.
        """
        ghost = getattr(model, '_djinn_ghost_metadata', None)
        if isinstance(ghost, dict) and ghost.get('ghost') is True:
            # Explicit ghosts are metadata-only. Do not even ask for a state
            # dictionary; client boundaries deliberately forbid that operation.
            #
            # The fence covers exactly the ghost inputs compute_fingerprint
            # reads for this branch: arch_hash (passed in) and the pinned
            # revision. Hashing repr() of the whole metadata dict -- which
            # carries the model config twice -- cost ~25 us per forward and
            # could only force recomputation of an identical result, because
            # no other metadata field reaches the fingerprint or its metadata.
            return (arch_hash, 'ghost', repr(ghost.get('revision')), ())
        entries = []
        for name, value in sorted(model.state_dict(keep_vars=True).items()):
            if not torch.is_tensor(value):
                entries.append((name, repr(value)))
                continue
            try:
                version = value._version
            except RuntimeError:
                return None
            entries.append((name, id(value), version, str(value.dtype),
                            tuple(value.shape), tuple(value.stride()),
                            value.storage_offset(), str(value.device),
                            int(value.untyped_storage()._cdata)))
        return (arch_hash, repr(getattr(model, '_djinn_ghost_metadata', None)), tuple(entries))
    
    def compute_fingerprint(
        self,
        model: nn.Module,
        model_id: Optional[str] = None,
        tenant_id: str = 'default',
        version_tag: Optional[str] = None,
    ) -> Tuple[str, dict]:
        """Return (fingerprint, metadata) for the model's current identity.

        Concrete public names and version tags are labels, not permission to
        ignore offered bytes. Unchanged models reuse a weakly-owned cached hash;
        ordinary tensor mutations trigger a new full-state digest. Meta ghosts
        require a checkpoint ID and defer content verification to registration.
        """
        # Cache only while the actual weakly-owned model and its tensor versions
        # still match. Object-id reuse and ordinary PyTorch mutation invalidate it.
        arch_hash = self._compute_architecture_hash(model)
        signature = self._cache_signature(model, arch_hash)
        key = (model_id, tenant_id, version_tag)
        with self._cache_lock:
            cached = self._fingerprint_cache.get(model, {}).get(key)
            if signature is not None and cached is not None and cached[0] == signature:
                return cached[1], cached[2].copy()

        components = [self.VERSION]
        metadata = {"architecture_hash": arch_hash, "tenant_id": tenant_id}
        ghost = getattr(model, "_djinn_ghost_metadata", None)
        is_ghost = isinstance(ghost, dict) and bool(ghost.get("ghost"))
        if not is_ghost:
            is_ghost = any(t.device.type == "meta" for t in model.state_dict().values()
                           if torch.is_tensor(t))
        if is_ghost:
            if not model_id or not self._is_public_hf_id(model_id):
                raise ValueError("ghost fingerprint requires a checkpoint model_id")
            revision = self._get_hf_revision(model_id, model)
            param_sig = self._compute_param_signature(model)
            components.extend(["public_hf", model_id, revision, arch_hash, f"psig:{param_sig}"])
            metadata.update(model_kind="public_hf", is_canonical_hf=True,
                            revision=revision, param_signature=param_sig)
            if revision == "main":
                logger.warning("Ghost %s has unresolved revision; registration must bind an immutable checkpoint", model_id)
        else:
            # A public name or version tag is not proof of the bytes in a
            # concrete model. Hash all persistent state once per stable version.
            weights_hash = self._compute_full_weights_hash(model)
            components.extend(["private", tenant_id, model_id or "custom",
                               version_tag or "", arch_hash, "full:" + weights_hash])
            metadata.update(model_kind="private_versioned" if version_tag else "private_small",
                            is_canonical_hf=False, weights_hash_method="full",
                            state_digest=weights_hash,
                            model_size_gb=sum(t.numel()*t.element_size() for t in model.state_dict().values()
                                              if torch.is_tensor(t)) / (1024**3))
            if version_tag:
                metadata["version"] = version_tag
        fingerprint = hashlib.sha256("|".join(components).encode()).hexdigest()[:16]
        metadata["fingerprint"] = fingerprint
        if signature is not None:
            if signature != self._cache_signature(model, self._compute_architecture_hash(model)):
                raise RuntimeError("model changed during fingerprint computation")
            with self._cache_lock:
                self._fingerprint_cache.setdefault(model, {})[key] = (signature, fingerprint, metadata.copy())
        return fingerprint, metadata

    def _is_public_hf_id(self, model_id: str) -> bool:
        """Check if model_id looks like a public HuggingFace ID."""
        # Simple heuristic: contains "/" or is in known list
        if '/' in model_id:
            return True
        
        # Known public models
        known_public = {
            'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl', 'distilgpt2',
            'bert-base-uncased', 'bert-large-uncased',
            'roberta-base', 'roberta-large',
            't5-small', 't5-base', 't5-large',
        }
        return model_id in known_public
    
    def _verify_canonical_hf(
        self, 
        model: nn.Module, 
        model_id: str
    ) -> bool:
        """
        Verify that model weights match HuggingFace Hub.
        
        This detects fine-tuned models that started from HF base.
        
        Strategy:
        1. Load config from HF Hub
        2. Sample a few representative parameters
        3. Compare with local model
        4. Return True only if weights match
        """
        if not self.config.verify_hf_weights:
            return True  # Trust user
        
        try:
            from transformers import AutoConfig, AutoModel
            
            # Check cache first
            cache_key = f"{model_id}:verify"
            if cache_key in self._hf_model_cache:
                hub_params = self._hf_model_cache[cache_key]
            else:
                # Load from hub (config only, no weights initially)
                config = AutoConfig.from_pretrained(model_id)
                
                # Get sample parameters from hub
                # (This is lightweight: only loads specified params)
                hub_params = self._load_hub_sample_params(model_id, config)
                self._hf_model_cache[cache_key] = hub_params
            
            # Compare with local model
            local_state = model.state_dict()
            
            for param_name in self.config.hf_sample_params:
                if param_name not in local_state:
                    continue  # Skip if not present
                
                if param_name not in hub_params:
                    continue  # Skip if not in hub
                
                local_param = local_state[param_name]
                hub_param = hub_params[param_name]
                
                # Compare shapes first (fast)
                if local_param.shape != hub_param.shape:
                    return False  # Shape mismatch → modified
                
                # Compare values (use relaxed tolerance)
                if not torch.allclose(local_param, hub_param, rtol=1e-4, atol=1e-6):
                    return False  # Weights differ → fine-tuned
            
            return True  # All checks passed
            
        except Exception as e:
            # If verification fails, be conservative
            logger.warning(
                f"HF verification failed for {model_id}: {e}. "
                f"Treating as private model."
            )
            return False
    
    def _load_hub_sample_params(self, model_id: str, config) -> dict:
        """Load only sample parameters from HuggingFace Hub."""
        from transformers import AutoModel
        
        # Load full model (we need this for weight comparison)
        # TODO: Optimize to only download sample params
        hub_model = AutoModel.from_config(config)
        
        # Extract sample params
        hub_state = hub_model.state_dict()
        sample_params = {}
        
        for param_name in self.config.hf_sample_params:
            if param_name in hub_state:
                sample_params[param_name] = hub_state[param_name]
        
        return sample_params
    
    def _compute_param_signature(self, model: nn.Module) -> str:
        """Hash the sorted (name, shape, dtype) of all parameters and buffers.

        Ghost-compatible: shape and dtype are available on meta-device tensors
        even though their storage is not, so this works for the client's ghost
        models. It discriminates architecture variants, differing parameter
        sets, and quantization (dtype), without needing weight values (M4).
        """
        entries = []
        try:
            for name, p in model.named_parameters():
                entries.append(f"{name}|{tuple(p.shape)}|{p.dtype}")
            for name, b in model.named_buffers():
                entries.append(f"{name}|{tuple(b.shape)}|{b.dtype}")
        except Exception:
            pass
        entries.sort()
        return hashlib.sha256('\n'.join(entries).encode('utf-8')).hexdigest()[:16]

    def _get_hf_revision(self, model_id: str,
                         model: Optional[nn.Module] = None) -> str:
        """Resolve the revision this model was actually loaded at.

        The hub lookup is tried LAST, deliberately. It answers a different
        question -- "what is main right now?" -- than the one identity needs,
        which is "which commit produced these weights". It is also a network
        call: offline (or under HF_HUB_OFFLINE) it raised and the revision
        silently became 'main' even when the caller had pinned an explicit
        commit to from_pretrained. A run could therefore be launched against a
        pinned checkpoint and still fingerprint as unpinned -- exactly the case
        that makes a result non-content-authoritative.

        Order:
          1. ghost metadata, which records the revision the client pinned
          2. transformers' own `config._commit_hash`, set when weights are
             resolved from the hub or the local cache (covers the eager path)
          3. the hub lookup
          4. 'main', which is honestly unresolved and still warns
        """
        ghost_meta = getattr(model, "_djinn_ghost_metadata", None) or {}
        pinned = ghost_meta.get("revision")
        if isinstance(pinned, str) and pinned.strip():
            return pinned.strip()

        commit = getattr(getattr(model, "config", None), "_commit_hash", None)
        if isinstance(commit, str) and commit.strip():
            return commit.strip()

        try:
            from huggingface_hub import model_info
            info = model_info(model_id)
            return info.sha or 'main'
        except Exception:
            return 'main'
    
    def _compute_architecture_hash(self, model: nn.Module) -> str:
        """
        Compute hash of model architecture (structure only, no weights).
        
        Includes:
        - Module names and types
        - Module hierarchy
        - Config if available
        """
        if hasattr(model, "_djinn_ghost_arch_hash"):
            return getattr(model, "_djinn_ghost_arch_hash")

        arch_desc = {
            'class': model.__class__.__name__,
            'module': model.__class__.__module__,
            'training': bool(model.training),
            'extra_repr': model.extra_repr(),
        }
        
        # Add config if available
        if hasattr(model, 'config'):
            config = model.config
            if hasattr(config, 'to_dict'):
                try:
                    arch_desc['config'] = config.to_dict()
                except Exception:
                    # Config might not be serializable, skip it
                    pass
        
        # Add module structure
        arch_desc['modules'] = {}
        for name, module in model.named_modules():
            if name:  # Skip root
                arch_desc['modules'][name] = {
                    'type': module.__class__.__name__,
                    'training': bool(module.training),
                    'extra_repr': module.extra_repr(),
                }
                # Add key parameters (shapes only)
                for param_name, param in module.named_parameters(recurse=False):
                    arch_desc['modules'][name][param_name] = list(param.shape)
        
        # Convert to deterministic JSON
        arch_json = json.dumps(arch_desc, sort_keys=True)
        
        # Hash
        return hashlib.sha256(arch_json.encode()).hexdigest()[:16]
    
    def _estimate_model_size_gb(self, model: nn.Module) -> float:
        """Estimate model size in GB."""
        if hasattr(model, "_djinn_ghost_metadata"):
            cfg = getattr(model, "_djinn_ghost_metadata", {}).get("config", {}) or {}
            param_count = (
                cfg.get("num_parameters")
                or cfg.get("n_parameters")
                or cfg.get("n_params")
            )
            if isinstance(param_count, (int, float)) and param_count > 0:
                size_bytes = int(param_count) * 4
                return size_bytes / (1024 ** 3)
            return 0.0
        total_params = sum(p.numel() for p in model.parameters())
        # Assume float32 (4 bytes per param) - conservative estimate
        size_bytes = total_params * 4
        return size_bytes / (1024 ** 3)
    
    def _compute_sampled_weights_hash(
        self, 
        model: nn.Module, 
        tenant_id: str
    ) -> str:
        """
        Compute hash of sampled weights (1% of parameters).
        
        Uses deterministic sampling based on tenant_id for reproducibility.
        """
        import numpy as np
        
        # Deterministic seed from tenant
        seed = self.config.sample_seed_base + hash(tenant_id) % 10000
        rng = np.random.RandomState(seed)
        
        # Collect all parameters
        all_params = list(model.parameters())
        total_params = len(all_params)
        
        if total_params == 0:
            return "empty"
        
        # Sample indices
        num_samples = max(1, int(total_params * self.config.sample_rate))
        sample_indices = rng.choice(total_params, min(num_samples, total_params), replace=False)
        
        # Hash sampled parameters
        if XXHASH_AVAILABLE:
            hasher = xxhash.xxh64()
        else:
            hasher = hashlib.sha256()
        
        for idx in sorted(sample_indices):
            param = all_params[idx]
            # Hash shape first
            shape_str = str(param.shape).encode()
            hasher.update(shape_str)
            # Hash parameter bytes
            param_bytes = param.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
            hasher.update(param_bytes)
        
        if XXHASH_AVAILABLE:
            return hasher.hexdigest()
        else:
            return hasher.hexdigest()[:16]
    
    def _compute_full_weights_hash(self, model: nn.Module) -> str:
        """Hash exact persistent tensor bytes, including buffers and BF16.

        Length framing avoids ambiguity between names/metadata/payload; dtype is
        identity-bearing even when two tensors happen to share their raw bytes.
        """
        hasher = hashlib.sha256()
        def part(data):
            hasher.update(len(data).to_bytes(8, "big"))
            hasher.update(data)
        for name, value in sorted(model.state_dict().items()):
            part(name.encode())
            if not torch.is_tensor(value):
                part(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
                continue
            part(json.dumps([str(value.dtype), list(value.shape)]).encode())
            raw = value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
            part(memoryview(raw))
        return hasher.hexdigest()
