# R2 immutable-residency population protocol v1.1 amendment

Status: **prospectively frozen before any model load or forward**

Date: 2026-08-19

This amendment resolves one ambiguity in v1 section 3. No candidate, Q threshold,
population threshold or verdict rule changes. V1 remains the governing protocol.

## Correction record

V1 says the physical subset is “the largest artifact in each observed domain plus
the smallest control, capped at six,” but does not specify how to apply the cap when
more than five domains exist. Repository file metadata had been queried when this
ambiguity was identified. No model had been downloaded for this study, loaded,
forwarded, assigned an active fraction, or given a Q/P verdict.

The deterministic rule is:

1. derive one domain representative with the greatest estimated fp16 immutable
   bytes in that domain;
2. rank representatives by estimated fp16 immutable bytes descending, breaking
   ties by entry id;
3. select the first five; and
4. add the globally smallest entry as a control, unless already selected, in which
   case add the next-smallest unselected entry.

An unavailable selected entry remains unavailable and is not replaced. Metadata
results already observed may not justify any further protocol change.
