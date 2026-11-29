# C3 implemented capable factoring comparison

The capable local NN counterpart now shares a real owner-record store between
its existing residual and head-patching producers. `c3_factored.py` composes the
original adapters without editing their scientific capture, restore, suffix or
score implementations. Producer namespaces prevent collisions in one shared
table. Both producers use the same lookup, reference ownership and close
implementation. Closing one owner preserves another owner's head values;
closing an owner that used both producers releases that owner's namespaces.

This closes the earlier **proposed-only** NN factoring gap. It does not establish
that either implementation required less engineering effort. The NN premise is
a local serialized worker with one fixed GPT-2 model. It may legally use owner
strings and a simple reference table; this history does not require CAS,
export/retry receipts, asynchronous borrowing, model migration or durable state.
The table's storage union is an observation of retained tensor allocations,
not prospective admission, RSS or exact physical residency.

| Exercised responsibility | Djinn | Capable NN composition |
|---|---|---|
| Residual/head scientific sites | Separate adapters in the shared executor | Original separate adapters retained |
| Owner, model and role lookup | Shared continuation records and store | Shared owner table with producer namespaces; model fixed by worker |
| Retained originals | Shared persistent backing with tensor members | Original snapshots referenced by the shared table |
| Working values and placement | Borrow/preflight plus specialized suffix work | Existing clones/restoration plus specialized suffix work |
| Result | Existing result path and requested head scores | Existing residual result and requested head scores |
| Owner close | Shared metadata/backing cleanup | One `OwnerRecords.close` used by both producers |

The new NN control uses the actual isolated NN environment (NNsight0.7,
Torch2.8.0+cu128, Transformers5.15.0) with CUDA hidden. The seed17 small GPT-2,
fixed clean/corrupt inputs, two head interventions and score IDs are specified
in `test_c3_factored.py`. It compares both factored producers directly against
their original adapters; repeated head results also match independent full
replay. It checks common lookup, immutable originals, foreign-owner refusal,
namespace collision, one owner's close while another remains, and post-close
refusal. Two controls pass. The existing Djinn head package passes27 controls
in its separate Python3.11/Transformers4.44.2 environment. These observations
are source-bound CPU functionality, not matched GPU latency or cross-version
bit identity.

`c3_accounting.py` records hashes, definitions and physical nonblank/noncomment
LOC for the exact shared and specialized implementation files. Docstrings count
under this explicit mechanical rule. New wrapper LOC is **additional** code;
the originals are retained, so it is not a measured net reduction. Whole-file
LOC includes capabilities not required by this history and is not a fair proxy
for task effort or maintenance. Effort and comparative engineering savings
remain null. A prospective matched implementation/maintenance task would be
required to quantify those, rather than adding runtime burdens to the capable
comparator and counting the resulting code.

KV remains a specialized ownership path in Djinn and is not exercised by this
two-producer residual/head composition. Physical pressure, repeated producer
families and asynchronous lifetime stress remain separate evidence scopes.
The supported C3 conclusion is shared implementation reuse by both designs,
with Djinn's broader store semantics identified separately. It is not a unique
reuse ability or demonstrated comparative engineering advantage.
