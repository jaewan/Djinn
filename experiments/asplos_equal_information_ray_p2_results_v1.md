# Equal-information Ray P2 results v1

Protocol: `asplos_equal_information_ray_p2_protocol_v1.md`. Baseline/harness
commit: `5a4ff28` plus the frozen reducer at `1b738fe`. Artifact:
`artifacts/asplos/equal_information_ray_p2_v1_20260820_1b738fe`.

Verdict: `DJINN_FASTER` against the alias-preserving safe-codec Ray transaction.
The median Ray/Djinn ratio was 1.67 at 512x512 and 1.51 at 1024x1024; all ten
fresh-process repetitions favored Djinn. Both arms were correct, used distinct
GPU worker processes and a CUDA-hidden client, retained state without tensor
payload egress, and received the same explicit writable-handle fact.

This is not the strongest-baseline result. V2 prospectively replaces only Ray's
`torch.save`/`torch.load` staging with a direct unique-storage clone. V1 remains
evidence that safe-codec staging is materially more expensive on this endpoint;
it is not evidence that Ray itself is intrinsically slower.
