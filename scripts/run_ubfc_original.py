"""Rerun the original UBFC ``6-gt`` recording from the supplied Drive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_attacker import _atomic_write_json
from rppg_core import evaluate_ubfc_clip


def fingerprint(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def main() -> None:
    clip = ROOT / "data/step42/ubfc_rppg/6-gt"
    video = clip / "vid.avi"
    ground_truth = clip / "gtdump.xmp"
    rgb_cache = ROOT / "data/step42/cache/rgb_signals"
    if not video.is_file() or not ground_truth.is_file():
        raise FileNotFoundError("Stage data/step42/ubfc_rppg/6-gt/vid.avi and gtdump.xmp first")
    result = evaluate_ubfc_clip(
        video, ROOT / "models/face_landmarker.task", ground_truth,
        rgb_cache_dir=rgb_cache,
    )
    payload = {
        "evaluation": "UBFC-rPPG original failing recording rerun",
        "clip": "6-gt", "dataset_role": "heart_rate_mae_only",
        "video": fingerprint(video), "ground_truth": fingerprint(ground_truth),
        "portable_rgb_cache_dir": rgb_cache.relative_to(ROOT).as_posix(),
        "metrics": result,
    }
    _atomic_write_json(ROOT / "cache/roadmap/ubfc_6_gt_result.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
