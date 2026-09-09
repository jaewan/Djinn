"""End-to-end Ftext demonstration: Text dedup by model_id causes cross-tenant
weight bleed that changes COMPUTED OUTPUT (not just a tensor overwrite).

Complements the census CPU counterexample (state_census/audit/frozen_probes.py::
probe_text_model_id_collision, which shows the second model's weights are
overwritten). This driver adds the downstream consequence on the GPU: tenant B,
who registered a DISTINCT model under the same model_id, runs a forward pass and
gets tenant A's result -- a wired Ftext correctness failure, on the accelerator.

Root cause (verified): TextSegment/ModelCacheV23 key the shared Text image on
model_id, not on the content-authoritative fingerprint, so a second registration
with the same model_id reuses the first image (unified_vmu Text dedup).

Read-only w.r.t. the frozen classifier sources; this only EXERCISES them.
Run: python OSDI_Evaluation/ftext_collision_demo.py --gpu 0
"""
import argparse
import torch


class ProbeModel(torch.nn.Module):
    """Same shape as the census probe, plus a forward that uses the weight."""
    def __init__(self, value: float):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2, 2), value))
        self.register_buffer("running_state", torch.tensor([value]))

    def forward(self, x):
        return x @ self.weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[ftext] device={dev} (cuda_available={torch.cuda.is_available()})", flush=True)

    from djinn.backend.runtime.unified_vmu import TextSegment
    from djinn.server.model_cache_v23 import ModelCacheV23

    class TinyVMU:
        def __init__(self):
            self.device = dev
            self.text_segment = TextSegment(4096, self.device)

        def load_model_to_text(self, model_id, state_dict):
            return self.text_segment.load_model_weights(model_id, state_dict)

    cache = ModelCacheV23(TinyVMU())

    # Two DISTINCT models (different weights), same model_id, distinct fingerprints.
    tenantA = ProbeModel(1.0).to(dev)   # weights all 1.0
    tenantB = ProbeModel(2.0).to(dev)   # weights all 2.0

    x = torch.full((1, 2), 3.0, device=dev)
    intended_B = tenantB(x).detach().clone()          # what tenant B SHOULD compute (uses 2.0)
    intended_A = tenantA(x).detach().clone()          # tenant A's result (uses 1.0)

    print(f"[ftext] tenant A weights=1.0 -> A(x)={intended_A.flatten().tolist()}", flush=True)
    print(f"[ftext] tenant B weights=2.0 -> intended B(x)={intended_B.flatten().tolist()}", flush=True)

    # Register both under the SAME model_id (fine-tuned-variant collision scenario).
    cache.register_model("fingerprint-A", tenantA, model_id="shared-model-id")
    cache.register_model("fingerprint-B", tenantB, model_id="shared-model-id")

    # Now tenant B runs its (post-registration) model.
    actual_B = tenantB(x).detach().clone()
    print(f"[ftext] AFTER register: actual B(x)={actual_B.flatten().tolist()}", flush=True)
    print(f"[ftext] tenant B weight now={tenantB.weight.detach().flatten().tolist()}", flush=True)

    bled_to_A = torch.allclose(actual_B, intended_A)
    wrong = not torch.allclose(actual_B, intended_B)
    print("-" * 70, flush=True)
    if bled_to_A and wrong:
        print("[ftext] RESULT: Ftext CONFIRMED end-to-end -- tenant B computed tenant A's "
              "output (cross-tenant weight bleed via Text dedup by model_id).", flush=True)
    elif wrong:
        print("[ftext] RESULT: tenant B output is WRONG (not its own), but not exactly A's -- "
              "still an Ftext correctness failure; inspect.", flush=True)
    else:
        print("[ftext] RESULT: no bleed observed -- a guard prevented the collision on this "
              "path (report as guarded).", flush=True)


if __name__ == "__main__":
    main()
