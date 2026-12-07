import json

from analysis.run_diagnostics import diagnose

GIB = 1 << 30


def test_diagnose_splits_memory_and_counts_failures(tmp_path):
    rows = [{"kind": "run", "system": "djinn", "start": 0.0, "trace_header": {"warmup_s": 10.0},
             "tenants": {"t0": "x", "t1": "x"}, "config": {"text_cap_gb": 15.0}},
            {"kind": "step", "status": "ok", "ready": 5.0, "end": 6.0},          # warm-up: not counted
            {"kind": "step", "status": "ok", "ready": 11.0, "end": 12.0},
            {"kind": "step", "status": "refused", "ready": 12.0, "end": 12.1},
            {"kind": "run_end", "stalls": [], "phase_error_counts": {"COMPUTE:RESOURCE_EXHAUSTED": 3},
             "io_wait_retries": 2, "link": None}]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report = {"pilot": {"allocated": 17 * GIB, "reserved": 18 * GIB, "device_free": 2 * GIB,
                        "persistent_state": {"resident_bytes": GIB // 4, "parked_bytes": GIB // 4,
                                             "resident_states": 2, "parked_states": 2,
                                             "host_capacity_bytes": 8 * GIB},
                        "swap_pool": {"current_swapped_mb": 1024, "swaps_performed": 3,
                                      "restores_performed": 2, "total_swapped_bytes": 3 * GIB}}}
    (tmp_path / "resource-report-final.json").write_text(json.dumps(report))
    d = diagnose(tmp_path)
    assert d["statuses_after_warmup"] == {"ok": 1, "refused": 1}
    assert d["phase_error_counts"] == {"COMPUTE:RESOURCE_EXHAUSTED": 3} and d["io_wait_retries"] == 2
    m = d["gpu_memory"]
    assert m["weights_gib"] == 15.0 and m["tenant_state_gib"] == 2.0 and m["reserved_not_allocated_gib"] == 1.0
    assert m["tenant_state_per_tenant_mib"] == 1024.0
    assert d["persistent_state"]["resident_gib"] == 0.25 and d["kv_host_pool"]["parked_now_gib"] == 1.0


def test_regime_model_arithmetic():
    from analysis.regime_model import predict, wire_seconds
    assert wire_seconds(125_000_000, 1000) == 1.0 and wire_seconds(10, 0) == 0.0
    lo = predict(8, 0, latency_ms=0)
    # Loopback: no byte cost, so inline = forward + restore and djinn adds its protocol overhead.
    assert lo["stateless_inline_s"] == round(0.182 + 0.94e9 / 22.6e9, 3)
    assert lo["djinn_stored_s"] == round(0.182 + 0.94e9 / 22.6e9 + 0.017, 3)
    g = predict(8, 1000, latency_ms=0)
    # 1 GbE: 8 layers x 512 x 4096 x 2 B = 32 MiB up costs ~0.27 s on the inline arm only.
    assert g["stateless_inline_s"] - g["djinn_stored_s"] > 0.2 and g["patch_mib"] == 32.0
