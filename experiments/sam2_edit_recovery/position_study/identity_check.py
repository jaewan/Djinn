"""Verify exact grid content, backing identity and isolation on the two pinned inputs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model_positions import ModelPositions
from reproduce import DEFAULT_ASSETS
sys.path.insert(0,str(DEFAULT_ASSETS/"sam2"))
import torch
from sam2.build_sam import build_sam2_video_predictor


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def storage(value):
    return value.untyped_storage().data_ptr()


@torch.inference_mode()
def verify():
    assert "A40" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
        str(DEFAULT_ASSETS/"checkpoints/sam2.1_hiera_tiny.pt"), device="cuda:0")
    module = predictor.image_encoder.neck.position_encoding
    # This module uses the spatial dimensions, device and batch count of its input.
    def probe(shape,batch=1):
        return torch.empty((batch,1,*shape),device="cuda:0")
    names = {f"{h}x{w}":(h,w) for h,w in module.cache}
    expected = {name:digest(module(probe(shape))) for name,shape in names.items()}
    bank = ModelPositions(module)
    for name,shape in names.items():
        got = module(probe(shape))
        assert got is bank.by_name[name] and got.is_contiguous() and digest(got)==expected[name]
        pair = module(probe(shape,2))
        assert pair.shape[0]==2 and digest(pair[0:1])==digest(pair[1:2])==expected[name]
        assert storage(pair)!=storage(got)
    inputs = HERE.parent/"results/qualified_resident/inputs"
    states = [predictor.init_state(str(inputs/user)) for user in ("alice","bob")]
    cache = [s["cached_features"][0] for s in states]
    grids = [entry[1]["vision_pos_enc"] for entry in cache]
    assert len(grids[0])==len(grids[1])==3
    shared = []
    for left,right in zip(*grids):
        name=bank.names[id(left)]
        assert left is right is bank.by_name[name]
        shared.append(dict(name=name, bytes=left.untyped_storage().nbytes(),sha256=digest(left)))
    private = [{storage(entry[0]),*(storage(x) for x in entry[1]["backbone_fpn"])} for entry in cache]
    model_backings = {storage(x) for x in bank.by_name.values()}
    assert private[0].isdisjoint(private[1]) and model_backings.isdisjoint(private[0]|private[1])
    for k,(state,point) in enumerate(zip(states,([200,300],[176,504]))):
        predictor.add_new_points_or_box(state,0,k+1,points=[point],labels=[1])
        list(predictor.propagate_in_video(state,start_frame_idx=0))
    assert {name:digest(grid) for name,grid in bank.by_name.items()}==expected
    return dict(device=torch.cuda.get_device_name(0),shared=shared,
                shared_bytes=sum(x["bytes"] for x in shared),distinct_private_backings=[len(x) for x in private],
                verified_bytes_after_both_tracks=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    with ExitStack() as locks:
        for name in ("host-performance","gpu0"):
            f=locks.enter_context(open(f"/tmp/djinn-resource-locks/{name}.lock","a"))
            fcntl.flock(f,fcntl.LOCK_EX)
        result=verify()
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
