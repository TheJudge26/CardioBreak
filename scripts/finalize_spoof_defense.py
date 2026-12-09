"""Audit a completed Step 4.2 run and export its reviewable report artifacts.

Run after ``make defense``; see docs/STEP_4_2_RUN.md for the real DFD run.
This consumes saved predictions and checks their provenance before copying them.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from pulse_attacker import _atomic_write_json
from spoof_defense import ATTACK_VARIANTS


def finalize(results_path: Path, baseline_path: Path, staging_path: Path, output_dir: Path) -> dict:
    result = json.loads(results_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    staging = json.loads(staging_path.read_text(encoding="utf-8"))
    attack_path = Path(result["attack_results_path"])
    source_attacks = json.loads(attack_path.read_text(encoding="utf-8"))
    if result["baseline_signature"] != baseline["baseline_signature"]:
        raise ValueError("Defense and original detector baselines differ")
    if source_attacks["baseline_signature"] != baseline["baseline_signature"]:
        raise ValueError("Attack and original detector baselines differ")
    if result["pending_variants"] or set(result["attacked"]) != set(ATTACK_VARIANTS):
        raise ValueError("Complete A-D results are required before exporting the report")
    if staging["failures"]:
        raise ValueError("Source staging contains failures")
    for record in staging["records"]:
        source = ROOT / record["path"]
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if source.stat().st_size != record["bytes"] or digest != record["sha256"]:
            raise ValueError(f"Source fingerprint differs: {record['path']}")

    metadata = baseline["video_meta"]
    folds = result["video_to_fold"]
    fold_records = []
    for fold in sorted(set(folds.values())):
        test = {vid for vid, assigned in folds.items() if assigned == fold}
        train = set(folds) - test
        def identities(videos):
            return {metadata[vid][key] for vid in videos for key in ("source_id", "target_id")}
        if identities(test) & identities(train):
            raise ValueError(f"Identity leakage in fold {fold}")
        if any(folds[vid] != baseline["video_to_fold"][vid] for vid in test):
            raise ValueError(f"Original fold membership changed in fold {fold}")
        fold_records.append(dict(
            fold=fold, train_videos=len(train), test_videos=len(test),
            train_identities=sorted(identities(train)), test_identities=sorted(identities(test)),
        ))

    models = ("baseline", "spoof_aware")
    clean = {model: {row["video_id"]: row for row in result["clean"][model]["predictions"]}
             for model in models}
    if set(clean["baseline"]) != set(clean["spoof_aware"]) or set(folds) != set(clean["baseline"]):
        raise ValueError("Clean model cohorts and fold assignments differ")
    video_ids = sorted(clean["baseline"])
    if any(clean["baseline"][vid]["num_windows"] != clean["spoof_aware"][vid]["num_windows"] for vid in video_ids):
        raise ValueError("Clean classifiers use different window counts")
    labels = [metadata[vid]["label"] for vid in video_ids]
    pair_labels = {}
    for vid in video_ids:
        meta = metadata[vid]
        key = (meta.get("corpus", "DFD"), meta["target_id"], meta["scene"])
        pair_labels.setdefault(key, set()).add(meta["label"])
    if any(value != {0, 1} for value in pair_labels.values()):
        raise ValueError("Defense evaluation contains unmatched controls")

    metrics = {"clean": {}}
    for model in models:
        payload = result["clean"][model]
        scores = [clean[model][vid]["mean_prob"] for vid in video_ids]
        if not np.isclose(roc_auc_score(labels, scores), payload["roc_auc"], rtol=0, atol=1e-12):
            raise ValueError(f"Saved clean {model} AUC differs from predictions")
        metrics["clean"][model] = {key: payload[key] for key in ("roc_auc", "accuracy", "false_positive_rate")}
    target_ids = {row["video_id"] for row in baseline["clean_tp_fakes"]}
    evaluated_target_ids = target_ids & set(video_ids)
    for variant in ATTACK_VARIANTS:
        payload = source_attacks["variants"][variant]
        records = payload["clips"]
        if (payload["num_attacked"] != len(target_ids) or payload["num_skipped"]
                or len(records) != len(target_ids) or {row["video_id"] for row in records} != target_ids):
            raise ValueError(f"{variant}: original attack extraction is incomplete")
    for variant, curves in result["attacked"].items():
        attacks = {model: {row["video_id"]: row for row in curves[model]["predictions"]} for model in models}
        if set(attacks["baseline"]) != set(attacks["spoof_aware"]) or set(attacks["baseline"]) - target_ids:
            raise ValueError(f"{variant}: paired original true-positive target cohorts differ")
        if set(attacks["baseline"]) != evaluated_target_ids:
            raise ValueError(f"{variant}: a usable original attack target is missing from the comparison")
        if any(attacks["baseline"][vid]["num_windows"] != attacks["spoof_aware"][vid]["num_windows"]
               for vid in attacks["baseline"]):
            raise ValueError(f"{variant}: classifiers use different window counts")
        metrics[variant] = {}
        for model in models:
            payload = curves[model]
            scores = [attacks[model].get(vid, clean[model][vid])["mean_prob"] for vid in video_ids]
            if not np.isclose(roc_auc_score(labels, scores), payload["roc_auc"], rtol=0, atol=1e-12):
                raise ValueError(f"{variant}/{model}: saved AUC differs from predictions")
            if payload["num_attacked"] != len(attacks[model]):
                raise ValueError(f"{variant}/{model}: saved attack count differs from predictions")
            metrics[variant][model] = {key: payload[key] for key in (
                "roc_auc", "num_attacked", "targeted_fake_acceptance_rate",
            )}

    figure = Path(result["figure"])
    image = cv2.imread(str(figure))
    if image is None or min(image.shape[:2]) < 500:
        raise ValueError("Figure 6 is absent or invalid")
    audit = dict(
        source=staging["source"], source_videos=len(staging["records"]),
        source_bytes=sum(row["bytes"] for row in staging["records"]),
        baseline_signature=baseline["baseline_signature"],
        original_clean_videos=len(baseline["clean_video_predictions"]),
        original_clean_roc_auc=float(roc_auc_score(
            [row["true_label"] for row in baseline["clean_video_predictions"]],
            [row["mean_prob"] for row in baseline["clean_video_predictions"]],
        )),
        original_attack_targets=len(target_ids), num_clean_videos=len(video_ids),
        num_clean_windows=sum(row["num_windows"] for row in clean["baseline"].values()),
        num_matched_pairs=len(pair_labels), num_identity_components=result["num_identity_components"],
        folds=fold_records, clean_labels=dict(Counter(labels)),
        scored_attacks=result["attacked_video_counts"], excluded=result["skipped"],
        attempted_attacks={variant: source_attacks["variants"][variant]["num_attacked"] for variant in ATTACK_VARIANTS},
        attack_mean_psnr_db={variant: source_attacks["variants"][variant]["mean_psnr_db"] for variant in ATTACK_VARIANTS},
        original_attack_config=source_attacks.get("run_config", {}),
        original_attack_metrics={variant: {
            key: source_attacks["variants"][variant][key] for key in (
                "num_attacked", "num_skipped", "bypass_rate", "attacked_video_roc_auc", "auc_drop", "mean_psnr_db",
            )
        } for variant in ATTACK_VARIANTS},
        metrics=metrics, paired_auc_gain_bootstrap=result["paired_auc_gain_bootstrap"],
        source_fingerprints=staging["records"],
        attack_artifacts={variant: [
            dict(
                video_id=row["video_id"], bpm=row["bpm"],
                mean_psnr_db=row["mean_psnr_db"],
                feature_archive_sha256=hashlib.sha256(Path(row["auxiliary_artifacts"]["spoof_features"]).read_bytes()).hexdigest(),
            ) for row in source_attacks["variants"][variant]["clips"]
        ] for variant in ATTACK_VARIANTS},
        portable_model_sha256=hashlib.sha256((ROOT / "models/dfd_detector.json").read_bytes()).hexdigest(),
        implementation_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("rppg_core.py", "deepfake_detector.py", "pulse_attacker.py", "spoof_defense.py", "forensics_benchmark.py")
        },
        environment=dict(
            python=platform.python_version(), platform=platform.platform(),
            packages={name: version(name) for name in (
                "numpy", "scipy", "scikit-learn", "opencv-contrib-python", "mediapipe", "matplotlib", "imageio-ffmpeg",
            )},
        ),
    )
    export = dict(result)
    for key, path in (
        ("figure", output_dir / "figures/fig6_defense_roc.png"),
        ("attack_results_path", Path(result["attack_results_path"])),
    ):
        resolved = path.resolve()
        export[key] = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)
    json.dumps(export, allow_nan=False)
    json.dumps(audit, allow_nan=False)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output_dir / "results/step42_spoof_defense.json", export)
    _atomic_write_json(output_dir / "results/step42_provenance.json", audit)
    shutil.copy2(figure, output_dir / "figures/fig6_defense_roc.png")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "cache/step42/spoof_defense_results.json")
    parser.add_argument("--baseline", type=Path, default=ROOT / "cache/step42/baseline.json")
    parser.add_argument("--staging-report", type=Path, default=ROOT / "cache/step42/staging_report.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    audit = finalize(args.results.resolve(), args.baseline.resolve(), args.staging_report.resolve(), args.output_dir)
    print(json.dumps({key: audit[key] for key in (
        "num_clean_videos", "num_matched_pairs", "num_identity_components", "scored_attacks", "metrics", "excluded",
    )}, indent=2))
