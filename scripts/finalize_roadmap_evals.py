"""Validate and export the completed real Step 3.1/3.3 evaluations."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_attacker import _atomic_write_json

VARIANTS = ("variant_a", "variant_b", "variant_c", "variant_d")
AMPLITUDES = (0.8, 1.2, 1.6, 2.2)
BITRATES = (2000, 1000, 500)
SIGNATURE = "5231a5d6aa3668fc2e4a71e5aa57e7ee49f04df486f7789a0ca1b83dbd31f293"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite(value: object) -> bool:
    try:
        return value is not None and __import__("math").isfinite(float(value))
    except (TypeError, ValueError):
        return False


def finalize() -> dict:
    cache = ROOT / "cache/roadmap"
    modulation = json.loads((cache / "modulation_comparison.json").read_text(encoding="utf-8"))
    multiplicative = json.loads((cache / "multiplicative_results.json").read_text(encoding="utf-8"))
    compression = json.loads((cache / "compression_sweep.json").read_text(encoding="utf-8"))
    ubfc = json.loads((cache / "ubfc_6_gt_result.json").read_text(encoding="utf-8"))

    for payload in (modulation, multiplicative, compression):
        if payload["baseline_signature"] != SIGNATURE:
            raise ValueError("Roadmap evaluation baseline signature differs from Step 4.2")
    if modulation["num_tp_fakes_targeted"] != 36 or multiplicative["num_successful_targets"] != 36:
        raise ValueError("The real modulation cohort is not complete")

    modulation_summary = {}
    for variant in VARIANTS:
        row = modulation["comparison"][variant]
        if row["num_paired"] != 36 or len(row["video_ids"]) != 36:
            raise ValueError(f"{variant}: modulation pairing is incomplete")
        for mode in ("additive", "multiplicative"):
            if len(row["modes"][mode]["clips"]) != 36:
                raise ValueError(f"{variant}/{mode}: clip records are incomplete")
        modulation_summary[variant] = {
            "num_paired": row["num_paired"],
            "additive": {key: row["modes"]["additive"][key] for key in (
                "bypass_rate", "attacked_video_roc_auc", "auc_drop", "mean_psnr_db")},
            "multiplicative": {key: row["modes"]["multiplicative"][key] for key in (
                "bypass_rate", "attacked_video_roc_auc", "auc_drop", "mean_psnr_db")},
            "multiplicative_minus_additive": row["multiplicative_minus_additive"],
        }

    compression_summary = {}
    for variant in VARIANTS:
        payload = compression["variants"].get(variant)
        if payload is None or len(payload["results"]) != len(AMPLITUDES) * len(BITRATES) or payload["skipped"]:
            raise ValueError(f"{variant}: compression grid is incomplete")
        rows = payload["results"]
        if {float(row["amplitude"]) for row in rows} != set(AMPLITUDES):
            raise ValueError(f"{variant}: amplitude grid differs")
        if {int(row["bitrate_kbps"]) for row in rows} != set(BITRATES):
            raise ValueError(f"{variant}: bitrate grid differs")
        if any(row["codec"] != "h264" or row["pixel_format"] != "yuv420p" for row in rows):
            raise ValueError(f"{variant}: codec telemetry differs")
        if any(not finite(row[key]) for row in rows for key in (
            "file_bitrate_kbps", "compression_psnr_db", "mean_prob", "recovered_bpm")):
            raise ValueError(f"{variant}: non-finite compression telemetry")
        by_bitrate = {}
        for bitrate in BITRATES:
            selected = sorted((row for row in rows if int(row["bitrate_kbps"]) == bitrate),
                              key=lambda row: float(row["amplitude"]))
            by_bitrate[str(bitrate)] = {
                "amplitudes": [row["amplitude"] for row in selected],
                "file_bitrate_kbps": [row["file_bitrate_kbps"] for row in selected],
                "compression_psnr_db": [row["compression_psnr_db"] for row in selected],
                "pulse_survives": [row["pulse_survives"] for row in selected],
                "detector_survives": [row["detector_survives"] for row in selected],
            }
        compression_summary[variant] = {
            "video_id": payload["video_id"],
            "num_points": len(rows),
            "num_skipped": len(payload["skipped"]),
            "by_bitrate": by_bitrate,
        }

    output = {
        "baseline_signature": SIGNATURE,
        "evaluation_status": "complete",
        "step_2_1_ubfc": {
            "clip": ubfc["clip"], "windows": ubfc["metrics"]["POS"]["windows"],
            "metrics": ubfc["metrics"], "source": ubfc["video"],
            "ground_truth": ubfc["ground_truth"],
        },
        "step_3_1_modulation": {
            "cohort": "36 original frozen-model true-positive DFD fakes",
            "amplitude": modulation["amplitude"],
            "clean_video_roc_auc": modulation["clean_video_roc_auc"],
            "variants": modulation_summary,
            "source": "cache/roadmap/modulation_comparison.json",
        },
        "step_3_3_compression": {
            "cohort": compression["scope"],
            "amplitudes": list(AMPLITUDES), "bitrates_kbps": list(BITRATES),
            "variants": compression_summary,
            "source": "cache/roadmap/compression_sweep.json",
        },
        "artifact_sha256": {
            path: sha256(ROOT / path) for path in (
                "cache/step42/baseline.json", "cache/step42/attack_results.json",
                "cache/roadmap/modulation_comparison.json",
                "cache/roadmap/multiplicative_results.json",
                "cache/roadmap/compression_sweep.json",
                "scripts/run_missing_roadmap_evals.py", "pulse_attacker.py",
            )
        },
        "validation": {
            "modulation_paired_targets_per_variant": 36,
            "compression_points_per_variant": 12,
            "compression_points_total": 48,
            "compression_skipped_points": 0,
            "json_allow_nan_false": True,
        },
    }
    json.dumps(output, allow_nan=False)
    out_dir = ROOT / "docs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "roadmap_step31_step33.json", output)
    _atomic_write_json(out_dir / "roadmap_ubfc_6_gt.json", output["step_2_1_ubfc"])
    return output


if __name__ == "__main__":
    result = finalize()
    print(json.dumps(result["validation"], indent=2))
