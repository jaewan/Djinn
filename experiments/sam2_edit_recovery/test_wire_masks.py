import pytest

from run_comparison import Trial


@pytest.mark.parametrize("op", ["edit", "track", "observe"])
def test_replay_requires_wire_bytes(op):
    trial = Trial.__new__(Trial)
    metadata = {"mask_file": "masks/previous", "mask_sha256": "0" * 64, "mask_bytes": 4}
    response = metadata if op == "edit" else {"frames": [metadata, metadata]}
    with pytest.raises(ValueError, match="client-only"):
        trial._receipt(dict(response, status="ok"), op)
