"""Does the alias-topology loss actually bite the highest-value candidate
workload (word-level LSTM LM)?

nn.LSTM keeps `_flat_weights`, and on CUDA `flatten_parameters()` makes every
weight a VIEW into one contiguous buffer that cuDNN reads directly. If a
continuation restores each parameter as an independent storage, the module's
parameters and the buffer cuDNN reads can diverge.

Read-only probe. No repository files are modified.
"""
import json
import sys

import torch
import torch.nn as nn

OUT = {}


def storage_ptr(t):
    return t.untyped_storage().data_ptr()


def probe_flat_weight_aliasing(device):
    lstm = nn.LSTM(200, 200, num_layers=2, batch_first=False).to(device)
    if device.type == "cuda":
        lstm.flatten_parameters()
    params = dict(lstm.named_parameters())
    ptrs = {name: storage_ptr(p) for name, p in params.items()}
    unique_storages = len(set(ptrs.values()))
    # Do the named parameters alias the _flat_weights the kernel consumes?
    flat = getattr(lstm, "_flat_weights", None)
    flat_ptrs = [storage_ptr(t) for t in flat] if flat is not None else []
    flat_identical_objects = (
        [f is params[n] for f, n in zip(flat, lstm._flat_weights_names)]
        if flat is not None
        else []
    )
    return {
        "device": str(device),
        "n_parameters": len(params),
        "unique_param_storages": unique_storages,
        "all_params_share_one_storage": unique_storages == 1,
        "flat_weights_are_the_same_objects": all(flat_identical_objects),
        "param_shapes": {n: list(p.shape) for n, p in params.items()},
    }


def probe_roundtrip_breaks_kernel_view(device):
    """Simulate a value-only continuation: save each parameter's values, then
    restore them into independently allocated contiguous tensors, exactly as the
    Djinn persistent-state store does (clone().contiguous(), one storage each).
    Then check whether the module still computes what the native module does."""
    torch.manual_seed(0)
    lstm = nn.LSTM(200, 200, num_layers=2).to(device)
    if device.type == "cuda":
        lstm.flatten_parameters()

    x = torch.randn(35, 20, 200, device=device)
    h0 = torch.zeros(2, 20, 200, device=device)
    c0 = torch.zeros(2, 20, 200, device=device)
    with torch.no_grad():
        native_out, (nh, nc) = lstm(x, (h0, c0))

    before_unique = len({storage_ptr(p) for p in lstm.parameters()})

    # ---- value-only restore, Djinn-store style: each state its own storage ----
    with torch.no_grad():
        for name, p in lstm.named_parameters():
            replacement = p.detach().clone().contiguous()  # independent storage
            path = name.split(".")
            obj = lstm
            for part in path[:-1]:
                obj = getattr(obj, part)
            setattr(obj, path[-1], nn.Parameter(replacement, requires_grad=p.requires_grad))

    after_unique = len({storage_ptr(p) for p in lstm.parameters()})

    # Does the module's kernel-facing view still match its parameters?
    flat_matches_params = all(
        f is dict(lstm.named_parameters())[n]
        for f, n in zip(lstm._flat_weights, lstm._flat_weights_names)
    )

    with torch.no_grad():
        restored_out, (rh, rc) = lstm(x, (h0, c0))

    max_abs_diff = (native_out - restored_out).abs().max().item()
    return {
        "device": str(device),
        "unique_param_storages_before_restore": before_unique,
        "unique_param_storages_after_restore": after_unique,
        "flat_weights_still_alias_parameters": flat_matches_params,
        "output_max_abs_diff": max_abs_diff,
        "outputs_bitwise_equal": bool(torch.equal(native_out, restored_out)),
    }


def probe_tied_weights(device):
    """The upstream word_language_model supports --tied, where the decoder
    weight IS the encoder weight (one storage, two names)."""
    ntoken, ninp = 1000, 200
    encoder = nn.Embedding(ntoken, ninp).to(device)
    decoder = nn.Linear(ninp, ntoken).to(device)
    decoder.weight = encoder.weight  # upstream tie_weights
    tied_natively = storage_ptr(encoder.weight) == storage_ptr(decoder.weight)

    # value-only continuation restores two independent storages
    enc_restored = encoder.weight.detach().clone().contiguous()
    dec_restored = decoder.weight.detach().clone().contiguous()
    tied_after = storage_ptr(enc_restored) == storage_ptr(dec_restored)

    # consequence: an optimizer step on one no longer moves the other
    with torch.no_grad():
        enc_restored.add_(1.0)
    divergence = (enc_restored - dec_restored).abs().max().item()
    return {
        "device": str(device),
        "tied_natively_one_storage": tied_natively,
        "tied_after_value_only_restore": tied_after,
        "divergence_after_one_update": divergence,
    }


if __name__ == "__main__":
    OUT["torch_version"] = torch.__version__
    OUT["cuda_available"] = torch.cuda.is_available()
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        OUT["gpu_name"] = torch.cuda.get_device_name(0)
        devices.append(torch.device("cuda:0"))
    for dev in devices:
        tag = dev.type
        for name, fn in [
            ("flat_weight_aliasing", probe_flat_weight_aliasing),
            ("roundtrip_breaks_kernel_view", probe_roundtrip_breaks_kernel_view),
            ("tied_weights", probe_tied_weights),
        ]:
            try:
                OUT[f"{tag}:{name}"] = fn(dev)
            except Exception as exc:
                OUT[f"{tag}:{name}"] = {"error": f"{type(exc).__name__}: {exc}"}
    json.dump(OUT, sys.stdout, indent=2, default=str)
    print()
