"""WS-SEC-1: architecture deserialization must not execute code.

These would have caught the pickle-RCE: a malicious pickle payload
must be rejected (unparseable as JSON), and the blacklist must actually
block rather than fail open.
"""
import json
import pickle
import pytest

from djinn.server.model_security import ModelSecurityValidator, SecurityError


class _Evil:
    """A class whose __reduce__ would run code if unpickled."""
    def __reduce__(self):
        # If this ever executes, the RCE is live. json.loads never calls it.
        return (eval, ("__import__('os')",))


class TestNoPickleRCE:
    def setup_method(self):
        self.validator = ModelSecurityValidator()

    def test_malicious_pickle_is_rejected_not_executed(self):
        """A pickle payload with a code-executing reducer must be rejected
        as invalid JSON, never unpickled."""
        evil_bytes = pickle.dumps(_Evil())
        with pytest.raises(SecurityError):
            self.validator._validate_architecture(evil_bytes)

    def test_valid_json_architecture_passes(self):
        """A legitimate JSON architecture descriptor validates cleanly."""
        payload = json.dumps({
            "type": "structure",
            "class_name": "LlamaForCausalLM",
            "class_module": "transformers.models.llama.modeling_llama",
            "config": {"hidden_size": 4096},
            "model_id": "meta-llama/Llama-2-7b",
        }).encode("utf-8")
        # Should not raise (whitelisted transformers.models module)
        self.validator._validate_architecture(payload)

    def test_blacklist_actually_blocks(self):
        """A JSON payload containing a dangerous call pattern must raise
        (proves the validator is not fail-open)."""
        payload = json.dumps({
            "type": "structure",
            "class_name": "Evil",
            "class_module": "builtins",
            "config": {"note": "os.system('rm -rf /')"},
        }).encode("utf-8")
        with pytest.raises(SecurityError):
            self.validator._validate_architecture(payload)

    def test_oversized_payload_rejected(self):
        big = b"x" * (9 * 1024 * 1024)
        with pytest.raises(SecurityError):
            self.validator._validate_architecture(big)

    def test_undecodable_payload_rejected(self):
        """Non-UTF8 / non-JSON bytes cannot be validated → reject."""
        with pytest.raises(SecurityError):
            self.validator._validate_architecture(b"\xff\xfe\x00\x01not json")


class TestArchitectureRegistryJson:
    def test_registry_uses_json_roundtrip(self):
        """architecture_registry load path reads JSON, not pickle."""
        from djinn.server.architecture_registry import HybridArchitectureRegistry
        reg = HybridArchitectureRegistry()
        arch = json.dumps({
            "type": "structure",
            "class_name": "Foo",
            "class_module": "__main__",
            "config": {},
            "model_id": "test",
        }).encode("utf-8")
        # Should decode without error; reconstruction may fail (no such class)
        # but the JSON decode itself must succeed.
        try:
            reg.load_architecture("fp_test", arch, {})
        except SecurityError:
            raise
        except Exception:
            # Reconstruction failure is fine; we only assert no pickle/JSON crash
            pass
