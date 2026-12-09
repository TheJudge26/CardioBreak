"""Run the real DFD evaluations left after Step 4.2.

This script deliberately reuses the frozen Step 4.2 cohort and baseline. It
does not refit against attacked clips. The modulation comparison covers all 36
original true-positive targets. The compression sweep uses one fixed real DFD
target per attack variant because ``evaluate_attack_under_compression`` is a
single-clip amplitude curve API; its output records that scope explicitly.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from pulse_attacker import (
    _atomic_write_json,
    _fit_frozen_detector_folds,
    _score_attacked_video_oof,
    _summarize_attack_results,
    evaluate_attack_under_compression,
    inject_variants_into_video,
)

WORK = ROOT / "cache/roadmap"
DATA = ROOT / "data/step42/dfd_dataset"
MODEL = ROOT / "models/face_landmarker.task"
ROI = ROOT / "data/step42/cache/m2_roi_signals"
VARIANTS = ("variant_a", "variant_b", "variant_c", "variant_d")
AMPLITUDES = (0.8, 1.2, 1.6, 2.2)
BITRATES = (2000, 1000, 500)
SEED = 42


def frozen_bundle() -> dict:
    bundle = _fit_frozen_detector_folds(
        dataset_root=str(DATA), model_path=str(MODEL), cache_dir=str(ROI),
        max_pairs=80, max_seconds=20.0, window_sec=10.0, step_sec=5.0,
        n_splits=5, target_height=720, seed=SEED,
    )
    baseline = json.loads((ROOT / "cache/step42/baseline.json").read_text())
    if bundle["baseline_signature"] != baseline["baseline_signature"]:
        raise RuntimeError("The frozen Step 4.2 baseline signature changed")
    return bundle


def checkpoint_path(video_id: str) -> Path:
    return WORK / "multiplicative_targets" / (hashlib.sha256(video_id.encode()).hexdigest()[:24] + ".json")


def multiplicative_worker(task: tuple[int, dict, dict, object, str]) -> dict:
    cv2.setNumThreads(1)
    number, target, metadata, fold_model, signature = task
    video_id = target["video_id"]
    path = checkpoint_path(video_id)
    config = dict(amplitude=0.8, modulation_mode="multiplicative", attack_seconds=15.0,
                  window_sec=10.0, step_sec=5.0, target_height=720, seed=SEED)
    if path.is_file():
        try:
            saved = json.loads(path.read_text())
            if saved.get("baseline_signature") == signature and saved.get("config") == config:
                return saved["result"]
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass

    start = time.perf_counter()
    clip_bpm = float(72.0 + ((number * 5) % 21) - 10.0)
    with tempfile.TemporaryDirectory(prefix=f"cardiobreak_mod_{number:02d}_",
                                      dir=os.environ.get("LOCALAPPDATA")) as tmp:
        outputs = {variant: str(Path(tmp) / f"{variant}.mkv") for variant in VARIANTS}
        coordinates: list[np.ndarray | None] = []
        injection = inject_variants_into_video(
            metadata["video_path"], outputs, model_path=str(MODEL), bpm=clip_bpm,
            amplitude=0.8, max_seconds=15.0, target_height=720, export_format="ffv1",
            seed=SEED + number * 100, coords_out=coordinates,
            modulation_mode="multiplicative",
            variant_seeds={variant: SEED + number * 100 + VARIANTS.index(variant)
                           for variant in VARIANTS},
        )
        records = {}
        for variant in VARIANTS:
            score = _score_attacked_video_oof(
                outputs[variant], fold_model=fold_model, model_path=str(MODEL),
                cache_dir=str(WORK / "multiplicative_roi_signals"), window_sec=10.0,
                step_sec=5.0, max_seconds=15.0, target_height=720,
                tracked_coords=coordinates,
            )
            records[variant] = dict(
                video_id=video_id, clean_prob=float(target["mean_prob"]),
                attacked_prob=float(score["mean_prob"]),
                prob_drop=float(target["mean_prob"] - score["mean_prob"]),
                bypassed=bool(score["bypassed"]),
                mean_psnr_db=float(injection[variant]["mean_psnr_db"]), bpm=clip_bpm,
                modulation_mode="multiplicative", attacked_video_path=None,
            )
    result = dict(video_id=video_id, records=records,
                  seconds=round(time.perf_counter() - start, 2))
    _atomic_write_json(path, dict(baseline_signature=signature, config=config, result=result))
    return result


def run_multiplicative(bundle: dict) -> dict:
    targets = bundle["clean_tp_fakes"][:36]
    tasks = [
        (number, target, bundle["video_meta"][target["video_id"]],
         bundle["fold_models"][bundle["video_to_fold"][target["video_id"]]],
         bundle["baseline_signature"])
        for number, target in enumerate(targets, 1)
    ]
    completed: dict[str, dict] = {}
    failures = []
    for offset in range(0, len(tasks), 9):
        with ProcessPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(multiplicative_worker, task): task for task in tasks[offset:offset + 9]}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    completed[result["video_id"]] = result
                    print(f"Multiplicative {len(completed)}/36 target={task[0]} seconds={result['seconds']}", flush=True)
                except Exception as exc:
                    failures.append(dict(video_id=task[1]["video_id"], reason=str(exc)))
                    print(f"Multiplicative failure: {failures[-1]}", flush=True)
    if failures or len(completed) != len(targets):
        raise RuntimeError(f"Multiplicative run incomplete: {len(completed)}/36; failures={failures}")

    clean = bundle["clean_video_predictions"]
    clean_auc = float(roc_auc_score([row["true_label"] for row in clean], [row["mean_prob"] for row in clean]))
    records_by_variant = {variant: [] for variant in VARIANTS}
    for result in completed.values():
        for variant in VARIANTS:
            records_by_variant[variant].append(result["records"][variant])
    for records in records_by_variant.values():
        records.sort(key=lambda row: row["video_id"])
    maps = {variant: {row["video_id"]: row["attacked_prob"] for row in records}
            for variant, records in records_by_variant.items()}
    result = _summarize_attack_results(
        VARIANTS, records_by_variant, {variant: [] for variant in VARIANTS}, maps,
        clean, clean_auc, len(targets), amplitude=0.8, require_nonempty=True,
        modulation_mode="multiplicative", baseline_signature=bundle["baseline_signature"],
    )
    result["num_successful_targets"] = len(completed)
    result["failures"] = failures
    return result


def modulation_comparison(bundle: dict, multiplicative: dict) -> dict:
    additive = json.loads((ROOT / "cache/step42/attack_results.json").read_text())
    if additive.get("baseline_signature") != bundle["baseline_signature"]:
        raise RuntimeError("Saved additive results do not match the frozen baseline")
    clean = bundle["clean_video_predictions"]
    clean_auc = float(additive["clean_video_roc_auc"])
    comparisons = {}
    for variant in VARIANTS:
        additive_clips = {row["video_id"]: row for row in additive["variants"][variant]["clips"]}
        multiplicative_clips = {row["video_id"]: row for row in multiplicative["variants"][variant]["clips"]}
        common = sorted(set(additive_clips) & set(multiplicative_clips))
        paired = {}
        for mode, source in (("additive", additive_clips), ("multiplicative", multiplicative_clips)):
            clips = [source[video_id] for video_id in common]
            paired[mode] = _summarize_attack_results(
                (variant,), {variant: clips}, {variant: []},
                {variant: {clip["video_id"]: clip["attacked_prob"] for clip in clips}},
                clean, clean_auc, len(common), amplitude=0.8, require_nonempty=True,
                modulation_mode=mode, baseline_signature=bundle["baseline_signature"],
            )["variants"][variant]
        comparisons[variant] = dict(
            num_paired=len(common), video_ids=common, modes=paired,
            multiplicative_minus_additive={
                key: paired["multiplicative"][key] - paired["additive"][key]
                for key in ("bypass_rate", "auc_drop", "mean_psnr_db")
            },
        )
    return dict(
        evaluation="real_dfd_true_positive_fakes", amplitude=0.8,
        num_tp_fakes_targeted=36, baseline_signature=bundle["baseline_signature"],
        clean_video_roc_auc=clean_auc, comparison=comparisons,
        runs=dict(additive=additive, multiplicative=multiplicative),
    )


def run_compression(bundle: dict) -> dict:
    # The first original-model true-positive target is fixed across variants,
    # making the four curves comparable while avoiding target selection drift.
    target = bundle["clean_tp_fakes"][0]
    metadata = bundle["video_meta"][target["video_id"]]
    fold_model = bundle["fold_models"][bundle["video_to_fold"][target["video_id"]]]
    outputs = {}
    for variant in VARIANTS:
        result_path = WORK / f"compression_{variant}.json"
        if result_path.is_file():
            try:
                saved = json.loads(result_path.read_text(encoding="utf-8"))
                if (
                    saved.get("variant") == variant
                    and saved.get("baseline_signature", bundle["baseline_signature"]) == bundle["baseline_signature"]
                    and len(saved.get("results", [])) == len(AMPLITUDES) * len(BITRATES)
                    and not saved.get("skipped")
                ):
                    outputs[variant] = saved
                    print(f"Compression {variant} resumed from {result_path}", flush=True)
                    continue
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"cardiobreak_compression_{variant}_",
                                          dir=os.environ.get("LOCALAPPDATA")) as tmp:
            attack_inputs = {}
            for amplitude in AMPLITUDES:
                output = Path(tmp) / f"amplitude_{str(amplitude).replace('.', 'p')}.mkv"
                coordinates: list[np.ndarray | None] = []
                injection = inject_variants_into_video(
                    metadata["video_path"], {variant: str(output)}, model_path=str(MODEL),
                    bpm=75.0, amplitude=amplitude, max_seconds=15.0, target_height=720,
                    export_format="ffv1", seed=SEED + 100,
                    coords_out=coordinates, modulation_mode="additive",
                    variant_seeds={variant: SEED + 100 + VARIANTS.index(variant)},
                )
                attack_inputs[amplitude] = dict(
                    path=str(output), video_id=target["video_id"], target_bpm=75.0,
                    mean_psnr_db=injection[variant]["mean_psnr_db"],
                    tracked_coords=coordinates,
                )
            outputs[variant] = evaluate_attack_under_compression(
                attack_inputs, bitrates_kbps=BITRATES, amplitudes=AMPLITUDES,
                model_path=str(MODEL), fold_model=fold_model,
                cache_dir=WORK / f"compression_roi_{variant}",
                results_path=result_path, max_seconds=15.0, window_sec=10.0,
                step_sec=5.0, target_height=720, preset="ultrafast", resume=False,
            )
        outputs[variant]["variant"] = variant
        outputs[variant]["video_id"] = target["video_id"]
        outputs[variant]["baseline_signature"] = bundle["baseline_signature"]
        outputs[variant]["seconds"] = round(time.perf_counter() - start, 2)
        _atomic_write_json(WORK / f"compression_{variant}.json", outputs[variant])
        print(f"Compression {variant} complete in {outputs[variant]['seconds']}s", flush=True)
    result = dict(
        evaluation="real_dfd_single_target_per_variant", video_id=target["video_id"],
        target_mean_prob=target["mean_prob"], target_label=target["true_label"],
        amplitudes=list(AMPLITUDES), bitrates_kbps=list(BITRATES),
        baseline_signature=bundle["baseline_signature"], variants=outputs,
        scope="One fixed original-model true-positive DFD target per variant; not a 36-target aggregate.",
    )
    _atomic_write_json(WORK / "compression_sweep.json", result)
    return result


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    bundle = frozen_bundle()
    multiplicative = run_multiplicative(bundle)
    _atomic_write_json(WORK / "multiplicative_results.json", multiplicative)
    comparison = modulation_comparison(bundle, multiplicative)
    _atomic_write_json(WORK / "modulation_comparison.json", comparison)
    print(json.dumps({
        variant: {
            "paired": row["num_paired"],
            "additive_bypass": row["modes"]["additive"]["bypass_rate"],
            "multiplicative_bypass": row["modes"]["multiplicative"]["bypass_rate"],
            "additive_auc": row["modes"]["additive"]["attacked_video_roc_auc"],
            "multiplicative_auc": row["modes"]["multiplicative"]["attacked_video_roc_auc"],
            "additive_psnr_db": row["modes"]["additive"]["mean_psnr_db"],
            "multiplicative_psnr_db": row["modes"]["multiplicative"]["mean_psnr_db"],
        } for variant, row in comparison["comparison"].items()
    }, indent=2), flush=True)
    compression = run_compression(bundle)
    print(json.dumps({variant: {
        "results": len(payload["results"]), "skipped": len(payload["skipped"]),
        "seconds": payload["seconds"],
    } for variant, payload in compression["variants"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
