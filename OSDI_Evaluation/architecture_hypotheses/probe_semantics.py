"""CPU counterexamples informing a proposed interface; not Djinn qualification."""
import hashlib
import json
from pathlib import Path
import torch


def run():
    eager = torch.tensor([1.0, 2.0])
    try:
        eager.add_(1)
        raise ValueError("later operation fails")
    except ValueError:
        pass
    original = torch.tensor([1.0, 2.0])
    staged = original.clone()
    python_effects = []
    try:
        staged.add_(1)
        python_effects.append("hook ran")
        raise ValueError("discard staged tensor")
    except ValueError:
        del staged
    assert eager.tolist() == [2.0, 3.0]
    assert original.tolist() == [1.0, 2.0] and python_effects == ["hook ran"]

    base = torch.arange(1024, dtype=torch.float32)
    escaped = base[1:2]
    retained_bytes = escaped.untyped_storage().nbytes()
    del base
    assert escaped.item() == 1 and retained_bytes == 4096

    current = torch.tensor([1.0, 2.0])
    old_alias = current[:1]
    replacement = current + 10
    current = replacement  # publication by name is not alias-preserving mutation
    assert old_alias.item() == 1 and current[0].item() == 11
    return dict(
        scope="native CPU semantic counterexamples; no remote/GPU performance claim",
        torch_version=torch.__version__, cuda_initialized=torch.cuda.is_initialized(),
        eager_prefix_mutation_survives_failure=eager.tolist(),
        staged_original_after_failure=original.tolist(),
        python_effect_survives_tensor_rollback=python_effects,
        escaped_logical_bytes=escaped.numel()*escaped.element_size(),
        escaped_retained_backing_bytes=retained_bytes,
        old_alias_after_name_replacement=old_alias.tolist(),
        new_value_after_name_replacement=current.tolist(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
