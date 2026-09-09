from scripts.asplos_r2_residency_finalize import FINAL_FILES


def test_final_map_has_eighteen_unique_records():
    assert len(FINAL_FILES) == 18
    assert len(set(FINAL_FILES.values())) == 18


def test_final_map_uses_only_corrected_records_after_harness_failures():
    names = set(FINAL_FILES.values())
    assert "active_time_series.json" not in names
    assert "active_vit_large.json" not in names
    assert "active_whisper_medium.json" not in names
    assert "active_sdxl.json" not in names
    assert "active_detr.json" not in names
    assert "active_sd15.json" not in names
    assert {"active_time_series_v2.json", "active_vit_large_v2.json",
            "active_whisper_medium_v2.json", "active_sdxl_v2.json",
            "active_detr_v2.json", "active_sd15_v2.json"} <= names
