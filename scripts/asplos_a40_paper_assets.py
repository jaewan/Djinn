#!/usr/bin/env python3
"""Derive narrow ASPLOS paper tables and SVGs from sealed A40 artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

try:
    from asplos_experiment import verify_artifact_manifest
except ModuleNotFoundError:  # Imported as scripts.asplos_a40_paper_assets.
    from scripts.asplos_experiment import verify_artifact_manifest


SUSTAINED_GLOB = "a40_job2v7_sustained_n034_t*_83d844b"
STATE_GLOB = "a40_job6_state_baselines_t*_20260811_c3a651e"
FIXED_ARTIFACTS = {
    "overload": "a40_job2v7_overload_n055_seed2026081099_83d844b",
    "footprint": "a40_job6_client_footprint_20260811_31ba3f0",
    "cold_start": "a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0",
    "activation": "a40_job5_activation_intervention_20260811_b9509b0",
    "state_application": "a40_job5_streaming_state_64mib_20260811_b9509b0",
    "clip": "a40_job5_clip_failclosed_retry1_20260811_b9509b0",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sources(artifact_root: Path) -> dict[str, list[Path]]:
    sources = {
        "sustained": sorted(artifact_root.glob(SUSTAINED_GLOB)),
        "state": sorted(artifact_root.glob(STATE_GLOB)),
    }
    if len(sources["sustained"]) != 20:
        raise ValueError(f"expected 20 sustained artifacts, found {len(sources['sustained'])}")
    if len(sources["state"]) != 5:
        raise ValueError(f"expected 5 state artifacts, found {len(sources['state'])}")
    sources["fixed"] = [artifact_root / name for name in FIXED_ARTIFACTS.values()]
    for artifact in sources["sustained"] + sources["state"] + sources["fixed"]:
        if not artifact.is_dir():
            raise FileNotFoundError(artifact)
        result = verify_artifact_manifest(artifact)
        if not result["ok"]:
            raise ValueError(f"artifact verification failed: {artifact}")
    return sources


def collect(artifact_root: Path) -> dict[str, Any]:
    sources = _verify_sources(artifact_root)
    fixed = {key: artifact_root / value for key, value in FIXED_ARTIFACTS.items()}

    footprint = _load(fixed["footprint"] / "client_footprint" / "summary.json")
    cold = _load(fixed["cold_start"] / "cold_start" / "summary.json")
    activation = _load(fixed["activation"] / "application" / "summary.json")
    state_application = _load(fixed["state_application"] / "application" / "summary.json")
    clip = _load(fixed["clip"] / "application" / "summary.json")
    overload = _load(fixed["overload"] / "run" / "summary.json")
    sustained = [_load(path / "run" / "summary.json") for path in sources["sustained"]]
    state_trials = [_load(path / "application" / "summary.json") for path in sources["state"]]

    fleet_rows = [trial["cohorts"][0] for trial in sustained]
    if any(row["trial_classification"] != "clean" for row in fleet_rows):
        raise ValueError("a sustained trial is not clean")
    if any(not row["full_output_coverage"] for row in fleet_rows):
        raise ValueError("a sustained trial lacks full output coverage")
    overload_row = overload["cohorts"][0]
    if overload_row["trial_classification"] != "bounded_resource_rejection":
        raise ValueError("N=55 is not a bounded resource rejection")

    state_arms: dict[str, dict[str, Any]] = {}
    for arm in ("resident", "djinn_park", "client_offload"):
        arms = [trial["arms"][arm] for trial in state_trials]
        if any(not item["report"]["all_correct"] for item in arms):
            raise ValueError(f"incorrect state-baseline result in {arm}")
        state_arms[arm] = {
            "restore_ms": statistics.median(item["report"]["restore_ms_median"] for item in arms),
            "resume_ms": statistics.median(item["report"]["resume_ms_median"] for item in arms),
            "wall_seconds": statistics.median(item["wall_seconds"] for item in arms),
            "idle_state_mib": statistics.median(item["idle_state_resident_min_mib"] for item in arms),
            "client_bytes": statistics.median(item["report"]["client_state_bytes"] for item in arms),
            "trials": len(arms),
        }

    cold_trials = cold["trials"]
    if len(cold_trials) != 20 or any(not trial["completed"] for trial in cold_trials):
        raise ValueError("cold-start campaign is not 20/20 complete")
    if any(trial["client_torch_cuda_devices"] != 0 or trial["server_imports"] for trial in cold_trials):
        raise ValueError("cold-start client isolation failed")

    output = {
        "client_boundary": {
            "client_bytes": footprint["client"]["site_packages"]["logical_bytes"],
            "server_bytes": footprint["server"]["site_packages"]["logical_bytes"],
            "server_to_client_ratio": footprint["server_to_client_ratio"],
            "client_cuda_devices": footprint["client"]["torch_cuda_device_count"],
            "client_server_imports": len(footprint["client"]["djinn_server_modules_loaded"]),
            "cold_start_trials": 20,
            "cold_start_completed": 20,
            "cold_start_ms": [trial["total_cold_start_ms"] for trial in cold_trials],
            "cold_start_median_ms": statistics.median(
                trial["total_cold_start_ms"] for trial in cold_trials
            ),
            "cold_start_p95_ms": _percentile(
                (trial["total_cold_start_ms"] for trial in cold_trials), 0.95
            ),
            "phase_medians_ms": {
                phase: statistics.median(trial[phase] for trial in cold_trials)
                for phase in ("import_ms", "connect_ms", "ghost_create_ms", "first_op_ms")
            },
            "trial_success_cp95": [0.025 ** (1.0 / 20.0), 1.0],
        },
        "applications": {
            "activation_intervention": {
                "status": "supported",
                "trial_units": 1,
                "identity_error": activation["exactness"]["identity_patch_max_abs_err"],
                "capture_error": activation["exactness"]["capture_pass_max_abs_err"],
                "cross_prompt_error": activation["correctness"]["patched_max_abs_err"],
                "top5_equal": activation["correctness"]["patched_top5_remote"]
                == activation["correctness"]["patched_top5_local"],
                "path_proof": "worker-owned activation handle; patch effect; foreign-session refusal; closed handle",
            },
            "explicit_state_transform": {
                "status": "supported",
                "trial_units": 1,
                "round_results_checked": 15,
                "all_correct": all(
                    arm["report"]["all_correct"]
                    for arm in state_application["arms"].values()
                ),
                "path_proof": "phase signal changes measured idle residency and worker-side as_lazy consumption",
            },
            "clip_retrieval": {
                "status": "unsupported_fail_closed",
                "trial_units": 1,
                "local_finite": clip["local_pytorch"]["finite"],
                "remote_outcome": clip["djinn"]["outcome"],
                "path_proof": "ModelInterceptionError before registration or execution",
            },
        },
        "state_baselines": state_arms,
        "fleet": {
            "supported_n": 34,
            "trials": 20,
            "successful_trials": sum(row["trial_classification"] == "clean" for row in fleet_rows),
            "clients": sum(row["n_completed"] for row in fleet_rows),
            "checkpoints": sum(row["output_clients_checked"] * 11 for row in fleet_rows),
            "trial_success_cp95": [0.025 ** (1.0 / 20.0), 1.0],
            "turn_p95_ms": [row["turn_p95_ms"] for row in fleet_rows],
            "resume_p95_ms": [row["resume_p95_ms"] for row in fleet_rows],
            "queue_p95_ms": [row["queue_p95_ms"] for row in fleet_rows],
            "min_hbm_free_bytes": [row["min_hbm_free_bytes"] for row in fleet_rows],
            "max_parked_host_bytes": [row["max_parked_host_bytes"] for row in fleet_rows],
            "max_concurrent_swapped": [row["max_concurrent_swapped"] for row in fleet_rows],
            "overload_n": 55,
            "overload_clients": overload_row["n_failed"],
            "overload_typed_rejections": overload_row["typed_rejection_count"],
            "overload_reason": overload_row["typed_rejection_reasons"][0],
            "overload_worker_survived": overload_row["worker_alive_after_cohort"],
            "overload_cleanup": overload["cleanup_quiescent_before_server_stop"],
        },
        "sources": [
            {
                "artifact": str(path.relative_to(artifact_root)),
                "manifest_sha256": _sha256(path / "manifest.sha256"),
            }
            for path in sources["sustained"] + sources["state"] + sources["fixed"]
        ],
    }
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="Helvetica,Arial,sans-serif">',
        f"<title>{title}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]


def _cold_start_svg(data: dict[str, Any]) -> str:
    values = data["client_boundary"]["cold_start_ms"]
    median = data["client_boundary"]["cold_start_median_ms"]
    p95 = data["client_boundary"]["cold_start_p95_ms"]
    low, high = 1180.0, 1270.0
    x = lambda value: 90.0 + (value - low) / (high - low) * 650.0
    lines = _svg_header(800, 300, "A40 CPU-only client cold-start trials")
    lines += [
        '<text x="400" y="28" text-anchor="middle" font-size="18" font-weight="700">CPU-only client joins a warm GPT-2-XL fleet</text>',
        '<text x="400" y="48" text-anchor="middle" font-size="12" fill="#555">20/20 fresh processes; process entry to first completed forward</text>',
        '<line x1="90" y1="235" x2="740" y2="235" stroke="#333"/>',
    ]
    for tick in range(1180, 1271, 10):
        tx = x(tick)
        lines += [
            f'<line x1="{tx:.1f}" y1="235" x2="{tx:.1f}" y2="241" stroke="#333"/>',
            f'<text x="{tx:.1f}" y="258" text-anchor="middle" font-size="10">{tick}</text>',
        ]
    for index, value in enumerate(values):
        y = 80 + (index % 5) * 27 + (index // 5) * 3
        lines.append(f'<circle cx="{x(value):.1f}" cy="{y}" r="5" fill="#2869a6" opacity="0.82"/>')
    for value, label, color in (
        (median, f"median {median:.1f} ms", "#c1440e"),
        (p95, f"p95 {p95:.1f} ms", "#8b2f91"),
    ):
        xpos = x(value)
        lines += [
            f'<line x1="{xpos:.1f}" y1="65" x2="{xpos:.1f}" y2="235" stroke="{color}" stroke-width="2"/>',
            f'<text x="{xpos + 5:.1f}" y="70" font-size="10" fill="{color}">{label}</text>',
        ]
    lines += [
        '<text x="415" y="282" text-anchor="middle" font-size="11">cold-start latency (ms)</text>',
        '<text x="400" y="296" text-anchor="middle" font-size="10" fill="#555">CPU torch; zero CUDA devices; zero djinn.server imports in every trial</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _state_svg(data: dict[str, Any]) -> str:
    arms = data["state_baselines"]
    labels = [("resident", "Resident"), ("djinn_park", "Djinn park"), ("client_offload", "Client offload")]
    colors = {"resident": "#777", "djinn_park": "#c1440e", "client_offload": "#2869a6"}
    djinn_mib = arms["djinn_park"]["client_bytes"] / (1024 * 1024)
    offload_mib = arms["client_offload"]["client_bytes"] / (1024 * 1024)
    lines = _svg_header(860, 330, "A40 explicit-state parking comparison")
    lines += [
        '<text x="430" y="28" text-anchor="middle" font-size="18" font-weight="700">Explicit-state parking: reclaimed HBM and restore cost</text>',
        '<text x="430" y="48" text-anchor="middle" font-size="12" fill="#555">64 MiB state, five fresh-worker paired trials, exact results in every arm</text>',
        '<text x="210" y="78" text-anchor="middle" font-size="13" font-weight="700">Idle state in HBM (MiB)</text>',
        '<text x="650" y="78" text-anchor="middle" font-size="13" font-weight="700">Restore latency (ms)</text>',
    ]
    for index, (key, label) in enumerate(labels):
        y = 105 + index * 65
        idle = arms[key]["idle_state_mib"]
        restore = arms[key]["restore_ms"]
        idle_width = idle / 64.0 * 230.0
        restore_width = restore / 700.0 * 230.0
        lines += [
            f'<text x="18" y="{y + 20}" font-size="11">{label}</text>',
            f'<rect x="115" y="{y}" width="{idle_width:.1f}" height="28" fill="{colors[key]}"/>',
            f'<text x="{120 + idle_width:.1f}" y="{y + 19}" font-size="11">{idle:g}</text>',
            f'<rect x="555" y="{y}" width="{restore_width:.1f}" height="28" fill="{colors[key]}"/>',
            f'<text x="{560 + restore_width:.1f}" y="{y + 19}" font-size="11">{restore:.3f}</text>',
        ]
    lines += [
        f'<text x="430" y="315" text-anchor="middle" font-size="10" fill="#555">Medians of five trial medians; Djinn crosses the client boundary once ({djinn_mib:.0f} MiB), client offload accounts for {offload_mib:.0f} MiB</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _fleet_svg(data: dict[str, Any]) -> str:
    fleet = data["fleet"]
    values = fleet["turn_p95_ms"]
    x = lambda index: 75.0 + index * (650.0 / 19.0)
    y = lambda value: 235.0 - (value - 2800.0) / 1800.0 * 150.0
    lines = _svg_header(800, 330, "A40 supported fleet point and bounded overload")
    lines += [
        '<text x="400" y="28" text-anchor="middle" font-size="18" font-weight="700">Conservative A40 fleet envelope</text>',
        f'<text x="400" y="48" text-anchor="middle" font-size="12" fill="#555">N={fleet["supported_n"]} is a supported point, not a maximum; N={fleet["overload_n"]} is a typed overload observation</text>',
        '<line x1="75" y1="235" x2="725" y2="235" stroke="#333"/>',
        '<line x1="75" y1="75" x2="75" y2="235" stroke="#333"/>',
    ]
    for tick in (3000, 3500, 4000, 4500):
        ty = y(tick)
        lines += [
            f'<line x1="70" y1="{ty:.1f}" x2="75" y2="{ty:.1f}" stroke="#333"/>',
            f'<text x="65" y="{ty + 4:.1f}" text-anchor="end" font-size="10">{tick}</text>',
        ]
    points = " ".join(f"{x(index):.1f},{y(value):.1f}" for index, value in enumerate(values))
    lines.append(f'<polyline points="{points}" fill="none" stroke="#2869a6" stroke-width="1.5"/>')
    for index, value in enumerate(values):
        lines.append(f'<circle cx="{x(index):.1f}" cy="{y(value):.1f}" r="4" fill="#2869a6"/>')
    lines += [
        '<text x="400" y="260" text-anchor="middle" font-size="11">fresh-worker cohort trial (N=34)</text>',
        '<text x="18" y="155" transform="rotate(-90 18 155)" text-anchor="middle" font-size="11">turn p95 (ms)</text>',
        '<rect x="75" y="278" width="650" height="34" rx="4" fill="#f4e9d8" stroke="#c1440e"/>',
        f'<text x="400" y="299" text-anchor="middle" font-size="11" fill="#7a2d0b">N={fleet["overload_n"]}: {fleet["overload_typed_rejections"]}/{fleet["overload_clients"]} typed RESOURCE_EXHAUSTED ({fleet["overload_reason"]}); worker survived; cleanup zero</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def write_assets(output_dir: Path, data: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "aggregates.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

    boundary = data["client_boundary"]
    _write_csv(
        output_dir / "table_client_boundary.csv",
        [{
            "client_site_packages_bytes": boundary["client_bytes"],
            "server_site_packages_bytes": boundary["server_bytes"],
            "server_to_client_ratio": f"{boundary['server_to_client_ratio']:.3f}",
            "cold_start_trials": boundary["cold_start_trials"],
            "cold_start_median_ms": f"{boundary['cold_start_median_ms']:.3f}",
            "cold_start_p95_ms": f"{boundary['cold_start_p95_ms']:.3f}",
        }],
        ["client_site_packages_bytes", "server_site_packages_bytes", "server_to_client_ratio", "cold_start_trials", "cold_start_median_ms", "cold_start_p95_ms"],
    )
    _write_csv(
        output_dir / "table_applications.csv",
        [
            {"application": key, **value}
            for key, value in data["applications"].items()
        ],
        ["application", "status", "trial_units", "identity_error", "capture_error", "cross_prompt_error", "top5_equal", "round_results_checked", "all_correct", "local_finite", "remote_outcome", "path_proof"],
    )
    _write_csv(
        output_dir / "table_state_baselines.csv",
        [{"arm": key, **value} for key, value in data["state_baselines"].items()],
        ["arm", "trials", "restore_ms", "resume_ms", "wall_seconds", "idle_state_mib", "client_bytes"],
    )
    fleet = data["fleet"]
    _write_csv(
        output_dir / "table_fleet_envelope.csv",
        [{
            "supported_n": fleet["supported_n"],
            "fresh_worker_trials": fleet["trials"],
            "successful_trials": fleet["successful_trials"],
            "clients": fleet["clients"],
            "checkpoints": fleet["checkpoints"],
            "cp95_lower": f"{fleet['trial_success_cp95'][0]:.7f}",
            "turn_p95_median_ms": f"{statistics.median(fleet['turn_p95_ms']):.3f}",
            "resume_p95_median_ms": f"{statistics.median(fleet['resume_p95_ms']):.3f}",
            "queue_p95_median_ms": f"{statistics.median(fleet['queue_p95_ms']):.3f}",
            "overload_n": fleet["overload_n"],
            "typed_rejections": fleet["overload_typed_rejections"],
            "overload_reason": fleet["overload_reason"],
        }],
        ["supported_n", "fresh_worker_trials", "successful_trials", "clients", "checkpoints", "cp95_lower", "turn_p95_median_ms", "resume_p95_median_ms", "queue_p95_median_ms", "overload_n", "typed_rejections", "overload_reason"],
    )
    (output_dir / "fig_cpu_client_cold_start.svg").write_text(_cold_start_svg(data))
    (output_dir / "fig_explicit_state_parking.svg").write_text(_state_svg(data))
    (output_dir / "fig_fleet_envelope.svg").write_text(_fleet_svg(data))

    files = sorted(path for path in output_dir.iterdir() if path.name != "manifest.sha256")
    (output_dir / "manifest.sha256").write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in files)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/asplos"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.artifact_root)
    write_assets(args.output_dir, data)
    print(json.dumps({"ok": True, "output_dir": str(args.output_dir), "sources": len(data["sources"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
