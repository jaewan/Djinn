"""Generate a changed-weight SAM qualification image and independent CUDA references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from prepare_inputs import DEFAULT_ASSETS
from run_comparison import ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL
import oracle
import torch

CHECKPOINT = DEFAULT_ASSETS / "checkpoints/sam2.1_hiera_tiny.pt"


def references(checkpoint, inputs, users):
    from sam2.build_sam import build_sam2_video_predictor

    model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint), device="cuda:0")
    with torch.inference_mode():
        return {user: {label: oracle.summary(value) for label,value in oracle.episode(model, inputs/user, obj, edits).items()}
                for user,obj,edits in users}


def main(out):
    sys.path.insert(0, str(DEFAULT_ASSETS/"sam2"))
    oracle.torch = torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inputs = HERE.parents[4]/"results/qualified_resident/inputs"
    out.mkdir(parents=True)
    new = out/"changed.pt"
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    changed = []
    for name,value in state.items():
        if name.startswith("sam_mask_decoder.output_hypernetworks_mlps.") and name.endswith("layers.2.bias"):
            value.add_(0.25)
            changed.append(name)
    assert len(changed) >= 1
    torch.save({"model":state},new)
    del state
    alice=("alice",2,[ALICE_INITIAL,ALICE_CORRECTION])
    bob=("bob",1,[BOB_INITIAL])
    old = references(CHECKPOINT,inputs,(alice,bob))
    alternate = references(new,inputs,(alice,bob))
    for user in old:
        scored = ("edit_2_preview", "tracked_frame_0", "tracked_frame_1") if user == "alice" else tuple(old[user])
        assert all(old[user][label]["mask_sha256"] != alternate[user][label]["mask_sha256"] for label in scored)
    result = dict(checkpoints=[sha256(p.read_bytes()).hexdigest() for p in (CHECKPOINT,new)],
                  changed_tensors=changed, old=old, new=alternate)
    (out/"oracle.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
