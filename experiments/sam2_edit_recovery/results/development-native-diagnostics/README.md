# Native development diagnostics

These pre-qualification diagnostics are retained as raw provenance, not as
independent acceptance results. The direct smoke scripts were run against the
pinned SAM checkout and input directory shown in each script. The intent smoke
uses a small fake predictor for rapid control-flow checks. They preceded the
final independent qualification, and the direct SAM logs predate the bounded
intent-table addition.

`interrupted-loopback/` preserves a partial extra local run. It was manually
interrupted during the Alice tracking offer to avoid competing for CPU with the
final comparison; the offer did not reach the harness's receipt-writing step.
It is not scored as a worker failure or a completed pass. Existing recorded
offers, masks, and events are left unchanged.
