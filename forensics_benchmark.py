"""Forensics Stress-Testing, Corneal Specular Study, Bootstrapping & Plotting.

Implements:
- Eye Aspect Ratio (EAR) blink filtering
- Corneal specular highlight segmentation, bilateral IoU, and Normalized Cross-Correlation (NCC)
- ~20-clip matched DFD corneal feasibility experiment (positive/negative finding reporting)
- H.264 compression bitrate sweep (4000 -> 250 kbps) using single-pass cached landmarks
- Window duration sweep (10s vs 30s) quantifying latency, FFT bin resolution, and stability
- 1,000-iteration subject/component bootstrapping for 95% confidence intervals
- Automated publication-ready matplotlib PNG figure exports
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from rppg_core import (
    _index_rppg_rgb_cache,
    calculate_timestamp,
    create_face_landmarker,
    ensure_face_landmarker_model,
    evaluate_hr_methods,
    extract_chrom,
    extract_green,
    extract_pos,
    interpolate_missing_rgb,
    load_ubfc_ground_truth,
    smooth_landmark_coordinates,
)
from deepfake_detector import (
    COHERENCE_FEATURE_NAMES,
    _complete_matched_video_ids,
    _extract_pair_fields,
    _find_connected_components,
    build_matched_dfd_pairs,
    discover_dfd_dataset,
    discover_multicorpus_dataset,
    extract_video_window_features,
    get_multi_roi_cache_path,
    get_multi_roi_video_signals,
    load_multi_roi_cache,
    parse_video_identity_metadata,
    roi_cache_dir_for_clip,
    train_and_evaluate_detector,
)
from pulse_attacker import (
    LEFT_EYE_CONTOUR,
    RIGHT_EYE_CONTOUR,
    _atomic_write_json,
    _extract_rois_from_video_with_coords,
    _fit_frozen_detector_folds,
    _score_attacked_video_oof,
)


# MediaPipe 6-point Eye Aspect Ratio landmarks: [p1, p2, p3, p4, p5, p6]
LEFT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)

# MediaPipe 478 iris center + 4 perimeter landmarks
RIGHT_IRIS_INDICES = (468, 469, 470, 471, 472)
LEFT_IRIS_INDICES = (473, 474, 475, 476, 477)

LANDMARK_CACHE_VERSION = 1


# ============================================================
# SUBJECT / COMPONENT BOOTSTRAPPING (95% CONFIDENCE INTERVALS)
# ============================================================


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    statistic: str = "mean",
    seed: int = 42,
) -> dict:
    """Compute percentile confidence intervals over a 1D array of independent observations."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("values must be a non-empty finite 1D array")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer (got {n_boot})")
    if not np.isfinite(ci) or not (0.0 < ci < 1.0):
        raise ValueError(f"ci must lie strictly in (0, 1) (got {ci})")

    if statistic == "mean":
        stat_fn = np.mean
        axis_kw = {"axis": 1}
    elif statistic == "median":
        stat_fn = np.median
        axis_kw = {"axis": 1}
    else:
        raise ValueError(f"Unsupported statistic: {statistic}")

    point = float(stat_fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = stat_fn(arr[idx], **axis_kw)

    alpha = 0.5 * (1.0 - ci)
    ci_low, ci_high = np.percentile(boots, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "point_estimate": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "std": float(np.std(boots, ddof=1)) if n_boot > 1 else 0.0,
        "n_units": int(len(arr)),
        "n_boot": int(n_boot),
        "ci_level": float(ci),
    }


def bootstrap_subject_metric(
    unit_ids: list | np.ndarray,
    items: list | np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap any multi-item metric by resampling entire subject/component units."""
    if len(unit_ids) != len(items) or len(items) == 0:
        raise ValueError("unit_ids and items must be non-empty and share the same length")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer (got {n_boot})")
    if not np.isfinite(ci) or not (0.0 < ci < 1.0):
        raise ValueError(f"ci must lie strictly in (0, 1) (got {ci})")

    grouped: dict = defaultdict(list)
    for uid, item in zip(unit_ids, items):
        grouped[uid].append(item)

    unique_units = list(grouped.keys())
    all_items = list(items)
    point = float(metric_fn(all_items))
    if not np.isfinite(point):
        raise ValueError("Point estimate must be finite")

    rng = np.random.default_rng(seed)
    boots = []
    max_attempts = n_boot * 4
    attempts = 0
    n_units = len(unique_units)

    while len(boots) < n_boot and attempts < max_attempts:
        attempts += 1
        sampled_uids = rng.integers(0, n_units, size=n_units)
        sample_items = []
        for u_idx in sampled_uids:
            sample_items.extend(grouped[unique_units[int(u_idx)]])
        try:
            val = metric_fn(sample_items)
        except Exception:
            continue
        if val is not None and np.isfinite(val):
            boots.append(float(val))

    if not boots:
        raise RuntimeError("No valid bootstrap replicates succeeded for metric_fn")

    boot_arr = np.asarray(boots, dtype=np.float64)
    alpha = 0.5 * (1.0 - ci)
    ci_low, ci_high = np.percentile(boot_arr, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "point_estimate": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "std": float(np.std(boot_arr, ddof=1)) if len(boot_arr) > 1 else 0.0,
        "n_units": n_units,
        "n_items": len(all_items),
        "n_boot_valid": int(len(boot_arr)),
        "ci_level": float(ci),
    }


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC-AUC returning None if a bootstrap draw lacks both classes."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _binary_classification_stats(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute AUC, accuracy, FPR, and TPR cleanly with degenerate-class guards."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    y_hat = (y_p >= threshold).astype(np.int64)

    neg_mask = y_t == 0
    pos_mask = y_t == 1
    fpr = float(np.mean(y_hat[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    tpr = float(np.mean(y_hat[pos_mask] == 1)) if np.any(pos_mask) else 0.0
    acc = float(accuracy_score(y_t, y_hat))
    auc = _safe_roc_auc(y_t, y_p)
    return {
        "roc_auc": float("nan") if auc is None else auc,
        "accuracy": acc,
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "mean_real_prob": float(np.mean(y_p[neg_mask])) if np.any(neg_mask) else float("nan"),
        "mean_fake_prob": float(np.mean(y_p[pos_mask])) if np.any(pos_mask) else float("nan"),
    }


# ============================================================
# CORNEAL SPECULAR REFLECTION STUDY (SECTION 5.1)
# ============================================================


def compute_eye_aspect_ratio(eye_landmarks: np.ndarray) -> float:
    """Compute 6-point Eye Aspect Ratio EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)."""
    pts = np.asarray(eye_landmarks, dtype=np.float64)
    if pts.shape != (6, 2) or not np.all(np.isfinite(pts)):
        raise ValueError(f"eye_landmarks must have shape (6, 2) and finite values (got {pts.shape})")

    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= 1e-9:
        return 0.0
    vert_a = float(np.linalg.norm(pts[1] - pts[5]))
    vert_b = float(np.linalg.norm(pts[2] - pts[4]))
    return float((vert_a + vert_b) / (2.0 * horiz))


def extract_eye_crop(
    rgb_frame: np.ndarray,
    coords: np.ndarray,
    contour_indices: tuple[int, ...],
    iris_indices: tuple[int, ...] | None = None,
    crop_size: tuple[int, int] = (48, 48),
    pad_ratio: float = 0.25,
) -> tuple[np.ndarray | None, float]:
    """Crop a tight cornea/iris patch and measure native iris pixel diameter."""
    if rgb_frame.ndim not in (2, 3):
        raise ValueError("rgb_frame must be 2D or 3D image array")
    h, w = rgb_frame.shape[:2]
    contour_px = np.column_stack([
        coords[list(contour_indices), 0] * w,
        coords[list(contour_indices), 1] * h,
    ])
    eye_w = float(np.max(contour_px[:, 0]) - np.min(contour_px[:, 0]))
    eye_h = float(np.max(contour_px[:, 1]) - np.min(contour_px[:, 1]))
    if eye_w < 6.0 or eye_h < 2.0:
        return None, 0.0

    has_iris = iris_indices is not None and max(iris_indices) < len(coords)
    if has_iris:
        iris_px = np.column_stack([
            coords[list(iris_indices), 0] * w,
            coords[list(iris_indices), 1] * h,
        ])
        iris_width_px = float(np.max(iris_px[1:, 0]) - np.min(iris_px[1:, 0]))
        cx, cy = float(iris_px[0, 0]), float(iris_px[0, 1])
        half_side = max(0.75 * iris_width_px, 0.25 * eye_w, 3.0)
        x1 = int(max(0, math.floor(cx - half_side)))
        x2 = int(min(w, math.ceil(cx + half_side)))
        y1 = int(max(0, math.floor(cy - half_side)))
        y2 = int(min(h, math.ceil(cy + half_side)))
    else:
        iris_width_px = 0.45 * eye_w
        pad_x = eye_w * pad_ratio
        pad_y = eye_h * pad_ratio
        x1 = int(max(0, math.floor(np.min(contour_px[:, 0]) - pad_x)))
        x2 = int(min(w, math.ceil(np.max(contour_px[:, 0]) + pad_x)))
        y1 = int(max(0, math.floor(np.min(contour_px[:, 1]) - pad_y)))
        y2 = int(min(h, math.ceil(np.max(contour_px[:, 1]) + pad_y)))

    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, iris_width_px

    patch = rgb_frame[y1:y2, x1:x2]
    resized = cv2.resize(patch, crop_size, interpolation=cv2.INTER_CUBIC)
    return resized, iris_width_px


def _to_gray_f64(crop: np.ndarray) -> np.ndarray:
    """Convert 2D or 3-channel RGB image crop to 2D float64 luminance."""
    arr = np.asarray(crop, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"Expected 2D or RGB crop (got shape {arr.shape})")


def _segment_specular_mask(gray: np.ndarray, threshold_percentile: float) -> np.ndarray:
    """Segment bright corneal highlights while guarding uniform/low-contrast crops."""
    if float(np.ptp(gray)) <= 1e-6:
        return np.zeros(gray.shape, dtype=bool)
    thresh = max(
        float(np.percentile(gray, threshold_percentile)),
        float(np.mean(gray) + 1.0 * np.std(gray)),
    )
    return (gray >= thresh) & (gray > float(np.min(gray)) + 1e-6)


def compute_corneal_iou_ncc(
    crop_left: np.ndarray,
    crop_right: np.ndarray,
    threshold_percentile: float = 92.0,
) -> dict:
    """Horizontally mirror right eye crop, segment specular highlights, compute IoU and NCC."""
    if not (0.0 < threshold_percentile < 100.0):
        raise ValueError(f"threshold_percentile must lie in (0, 100) (got {threshold_percentile})")

    left_g = _to_gray_f64(crop_left)
    right_g = _to_gray_f64(crop_right)
    if left_g.size == 0 or right_g.size == 0:
        raise ValueError("Eye crops cannot be empty")

    if right_g.shape != left_g.shape:
        right_g = cv2.resize(
            right_g,
            (left_g.shape[1], left_g.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    right_mirrored = np.ascontiguousarray(right_g[:, ::-1])

    mask_left = _segment_specular_mask(left_g, threshold_percentile)
    mask_right = _segment_specular_mask(right_mirrored, threshold_percentile)

    inter = int(np.logical_and(mask_left, mask_right).sum())
    union = int(np.logical_or(mask_left, mask_right).sum())
    iou = float(inter / union) if union > 0 else 0.0

    l_zm = left_g - float(np.mean(left_g))
    r_zm = right_mirrored - float(np.mean(right_mirrored))
    denom = float(np.linalg.norm(l_zm) * np.linalg.norm(r_zm))
    ncc = float(np.sum(l_zm * r_zm) / denom) if denom > 1e-9 else 0.0

    return {
        "iou": iou,
        "ncc": ncc,
        "left_area": int(mask_left.sum()),
        "right_area": int(mask_right.sum()),
    }


def _extract_clip_corneal_metrics(
    video_path: str | Path,
    model_path: str | Path,
    max_frames: int = 60,
    ear_threshold: float = 0.20,
    threshold_percentile: float = 92.0,
    target_height: int | None = None,
) -> dict | None:
    """Measure open-eye corneal specular IoU, NCC, and iris resolution across sampled frames."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    landmarker = None
    total_frames = 0
    detected_frames = 0
    ious, nccs, iris_widths = [], [], []
    last_ts = -1
    prev_coords = None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 24.0
        landmarker = create_face_landmarker(
            str(model_path), auto_download=True, min_detection_confidence=0.35
        )

        while total_frames < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if target_height is not None and bgr.shape[0] > target_height:
                scale = target_height / float(bgr.shape[0])
                new_w = max(2, (int(round(bgr.shape[1] * scale)) // 2) * 2)
                bgr = cv2.resize(bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)

            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ts = max(calculate_timestamp(total_frames, fps), last_ts + 1)
            last_ts = ts
            total_frames += 1

            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            if not res.face_landmarks:
                prev_coords = None
                continue
            detected_frames += 1

            h, w, _ = rgb.shape
            raw_pts = np.asarray([(pt.x, pt.y) for pt in res.face_landmarks[0]], dtype=np.float64)
            ear_l = compute_eye_aspect_ratio(
                np.column_stack([raw_pts[list(LEFT_EYE_EAR_INDICES), 0] * w, raw_pts[list(LEFT_EYE_EAR_INDICES), 1] * h])
            )
            ear_r = compute_eye_aspect_ratio(
                np.column_stack([raw_pts[list(RIGHT_EYE_EAR_INDICES), 0] * w, raw_pts[list(RIGHT_EYE_EAR_INDICES), 1] * h])
            )
            if min(ear_l, ear_r) < ear_threshold:
                continue

            coords = smooth_landmark_coordinates(res.face_landmarks[0], prev_coords, smoothing_factor=0.7)
            prev_coords = coords

            crop_l, iris_l = extract_eye_crop(rgb, coords, LEFT_EYE_CONTOUR, LEFT_IRIS_INDICES)
            crop_r, iris_r = extract_eye_crop(rgb, coords, RIGHT_EYE_CONTOUR, RIGHT_IRIS_INDICES)
            if crop_l is None or crop_r is None:
                continue

            match = compute_corneal_iou_ncc(
                crop_l, crop_r, threshold_percentile=threshold_percentile
            )
            ious.append(match["iou"])
            nccs.append(match["ncc"])
            iris_widths.append(0.5 * (iris_l + iris_r))
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()

    if not ious:
        return None

    return {
        "frames_sampled": total_frames,
        "frames_detected": detected_frames,
        "open_eye_frames": len(ious),
        "open_eye_fraction": float(len(ious) / max(1, detected_frames)),
        "median_iou": float(np.median(ious)),
        "median_ncc": float(np.median(nccs)),
        "mean_iou": float(np.mean(ious)),
        "mean_ncc": float(np.mean(nccs)),
        "median_iris_width_px": float(np.median(iris_widths)),
    }


def run_corneal_study(
    dataset_root: str = "data/faceforensics_c23",
    model_path: str = "models/face_landmarker.task",
    results_path: str | None = "cache/corneal_results.json",
    max_pairs: int = 10,
    max_frames_per_clip: int = 60,
    ear_threshold: float = 0.20,
    threshold_percentile: float = 92.0,
    target_height: int | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    ffpp_dataset_root: str | Path | None = None,
) -> dict:
    """Run strictly time-boxed ~20-clip corneal specular feasibility experiment on compressed video."""
    print("Running corneal specular reflection study...")
    clips = (
        discover_multicorpus_dataset(dataset_root, ffpp_dataset_root)
        if ffpp_dataset_root
        else discover_dfd_dataset(dataset_root)
    )
    selected_videos, _ = build_matched_dfd_pairs(
        clips, max_pairs=max_pairs, n_splits=5, seed=seed
    )

    clip_records = []
    skipped = []
    for idx, clip in enumerate(selected_videos, start=1):
        try:
            stats = _extract_clip_corneal_metrics(
                clip["video_path"],
                model_path=model_path,
                max_frames=max_frames_per_clip,
                ear_threshold=ear_threshold,
                threshold_percentile=threshold_percentile,
                target_height=target_height,
            )
            if stats is None:
                skipped.append({"video_id": clip["video_id"], "reason": "no valid open-eye frames"})
                continue
            clip_records.append({
                "video_id": clip["video_id"],
                "label": int(clip["label"]),
                "source_id": clip["source_id"],
                "target_id": clip["target_id"],
                **stats,
            })
            if idx % 5 == 0 or idx == len(selected_videos):
                print(
                    f"  Corneal [{idx}/{len(selected_videos)}] iris={stats['median_iris_width_px']:.1f}px | "
                    f"IoU={stats['median_iou']:.3f} | NCC={stats['median_ncc']:.3f}",
                    flush=True,
                )
        except Exception as exc:
            skipped.append({"video_id": clip["video_id"], "reason": str(exc)})

    real_recs = [r for r in clip_records if r["label"] == 0]
    fake_recs = [r for r in clip_records if r["label"] == 1]
    if not real_recs or not fake_recs:
        raise RuntimeError("Corneal study requires both real and fake usable clips.")

    # Hypothesized real > fake corneal symmetry => score_fake = -metric
    y_true = np.asarray([r["label"] for r in clip_records], dtype=np.int64)
    iou_scores_fake = np.asarray([-r["median_iou"] for r in clip_records], dtype=np.float64)
    ncc_scores_fake = np.asarray([-r["median_ncc"] for r in clip_records], dtype=np.float64)
    iou_auc = float(roc_auc_score(y_true, iou_scores_fake))
    ncc_auc = float(roc_auc_score(y_true, ncc_scores_fake))

    real_iou_vals = np.asarray([r["median_iou"] for r in real_recs], dtype=np.float64)
    fake_iou_vals = np.asarray([r["median_iou"] for r in fake_recs], dtype=np.float64)
    real_ncc_vals = np.asarray([r["median_ncc"] for r in real_recs], dtype=np.float64)
    fake_ncc_vals = np.asarray([r["median_ncc"] for r in fake_recs], dtype=np.float64)

    # Evaluate false-positive rate if thresholding at real median - 1 std (typical anomaly detector)
    real_median_ncc = float(np.median(real_ncc_vals))
    real_fpr_at_median = float(np.mean(real_ncc_vals < real_median_ncc))

    best_auc = max(iou_auc, ncc_auc)
    is_negative = best_auc < 0.65
    median_iris_px = float(np.median([r["median_iris_width_px"] for r in clip_records]))
    finding = (
        f"NEGATIVE FEASIBILITY RESULT: At compressed DFD resolution "
        f"(median iris={median_iris_px:.1f}px), bilateral corneal IoU AUC={iou_auc:.4f} "
        f"and NCC AUC={ncc_auc:.4f} (< 0.65 gate); compression smears 2-5px highlights "
        f"and real clips fail symmetry under asymmetric illumination/yaw."
        if is_negative
        else f"POSITIVE FEASIBILITY RESULT: Corneal IoU AUC={iou_auc:.4f}, NCC AUC={ncc_auc:.4f}."
    )

    summary = {
        "num_selected": len(selected_videos),
        "num_evaluated": len(clip_records),
        "num_skipped": len(skipped),
        "median_iris_width_px": median_iris_px,
        "mean_open_eye_fraction": float(np.mean([r["open_eye_fraction"] for r in clip_records])),
        "real_iou_ci": bootstrap_ci(real_iou_vals, n_boot=n_boot, seed=seed),
        "fake_iou_ci": bootstrap_ci(fake_iou_vals, n_boot=n_boot, seed=seed),
        "real_ncc_ci": bootstrap_ci(real_ncc_vals, n_boot=n_boot, seed=seed),
        "fake_ncc_ci": bootstrap_ci(fake_ncc_vals, n_boot=n_boot, seed=seed),
        "iou_roc_auc": iou_auc,
        "ncc_roc_auc": ncc_auc,
        "real_fpr_below_real_median_ncc": real_fpr_at_median,
        "negative_result": bool(is_negative),
        "finding_summary": finding,
        "clips": clip_records,
        "skipped": skipped,
    }
    print(f"  {finding}")

    if results_path is not None:
        _atomic_write_json(Path(results_path), summary)
    return summary


# ============================================================
# H.264 BITRATE SWEEP & WINDOW DURATION SWEEP (SECTION 5.2)
# ============================================================


def reencode_h264_bitrate(
    input_path: str | Path,
    output_path: str | Path,
    bitrate_kbps: int,
    max_seconds: float | None = None,
    target_height: int | None = 720,
    preset: str = "veryfast",
    *,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Re-encode with libx264 yuv420p; optionally cancel a background UI encode."""
    if bitrate_kbps <= 0:
        raise ValueError(f"bitrate_kbps must be positive (got {bitrate_kbps})")
    in_p = Path(input_path)
    out_p = Path(output_path)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("H.264 encoding cancelled")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_p))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open input video: {in_p}")
    try:
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    vf = (
        f"scale=-2:{target_height}"
        if target_height is not None and raw_h > target_height
        else "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    )
    vf += ":out_range=tv"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-nostdin", "-y", "-i", str(in_p)]
    if max_seconds is not None and max_seconds > 0:
        cmd.extend(["-t", f"{float(max_seconds):.3f}"])
    cmd.extend([
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", preset,
        "-b:v", f"{int(bitrate_kbps)}k",
        "-maxrate", f"{int(bitrate_kbps)}k",
        "-bufsize", f"{int(bitrate_kbps * 2)}k",
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-an",
        str(out_p),
    ])
    stderr = ""
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.kill()
                    proc.communicate()
                    raise InterruptedError("H.264 encoding cancelled")
                try:
                    _, stderr = proc.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
            returncode = proc.returncode
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("H.264 encoding cancelled")
    except BaseException:
        out_p.unlink(missing_ok=True)
        raise
    if returncode != 0 or not out_p.is_file():
        out_p.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg H.264 re-encode ({bitrate_kbps} kbps) failed: {stderr[-300:]}"
        )

    return {
        "output_path": str(out_p),
        "bitrate_kbps": int(bitrate_kbps),
        "size_bytes": int(out_p.stat().st_size),
    }


def track_video_landmarks(
    video_path: str | Path,
    model_path: str | Path,
    cache_dir: str | Path = "cache/landmarks",
    max_seconds: float | None = 20.0,
    target_height: int | None = 720,
) -> tuple[list[np.ndarray | None], float]:
    """Run single-pass MediaPipe landmark tracking and atomically cache smoothed coords."""
    v_path = Path(video_path)
    m_path = ensure_face_landmarker_model(model_path, auto_download=True)
    v_size = v_path.stat().st_size
    m_size = m_path.stat().st_size
    key = (
        f"{v_path.name}|{v_size}|{m_size}|"
        f"{target_height}|sec={max_seconds}|v{LANDMARK_CACHE_VERSION}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    cache_path = Path(cache_dir) / f"{v_path.stem}_{digest}.npz"

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if (
                    int(cached["cache_version"].item()) == LANDMARK_CACHE_VERSION
                    and int(cached["video_size"].item()) == v_size
                ):
                    c_arr = cached["coords"]
                    v_arr = cached["valid"]
                    fps = float(cached["fps"].item())
                    coords_list = [
                        c_arr[i].astype(np.float64) if bool(v_arr[i]) else None
                        for i in range(len(v_arr))
                    ]
                    return coords_list, fps
        except Exception:
            pass

    import mediapipe as mp

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {v_path}")

    landmarker = None
    tracked: list[np.ndarray | None] = []
    frame_index = 0
    last_ts = -1
    prev_coords = None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS for {v_path}: {fps}")
        max_frames = (
            max(1, int(round(max_seconds * fps)))
            if max_seconds is not None and max_seconds > 0
            else None
        )
        landmarker = create_face_landmarker(
            str(m_path), auto_download=True, min_detection_confidence=0.35
        )
        while max_frames is None or frame_index < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if target_height is not None and bgr.shape[0] > target_height:
                scale = target_height / float(bgr.shape[0])
                new_w = max(2, (int(round(bgr.shape[1] * scale)) // 2) * 2)
                bgr = cv2.resize(bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)

            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ts = max(calculate_timestamp(frame_index, fps), last_ts + 1)
            last_ts = ts
            frame_index += 1

            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            if res.face_landmarks:
                smoothed = smooth_landmark_coordinates(
                    res.face_landmarks[0], prev_coords, smoothing_factor=0.7
                )
                prev_coords = smoothed
                tracked.append(smoothed.copy())
            else:
                prev_coords = None
                tracked.append(None)
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()

    if not tracked:
        raise RuntimeError(f"No frames tracked for video: {v_path}")

    n_pts = next((c.shape[0] for c in tracked if c is not None), 478)
    c_arr = np.zeros((len(tracked), n_pts, 2), dtype=np.float32)
    v_arr = np.zeros(len(tracked), dtype=bool)
    for idx, item in enumerate(tracked):
        if item is not None:
            c_arr[idx] = item.astype(np.float32)
            v_arr[idx] = True

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.tmp.npz")
    try:
        np.savez(
            tmp_path,
            cache_version=LANDMARK_CACHE_VERSION,
            video_size=v_size,
            coords=c_arr,
            valid=v_arr,
            fps=fps,
        )
        tmp_path.replace(cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return tracked, fps


def run_bitrate_sweep(
    video_paths: list[str | dict],
    bitrates_kbps: list[int] | tuple[int, ...] = (4000, 2000, 1000, 500, 250),
    model_path: str = "models/face_landmarker.task",
    fold_models: list | None = None,
    video_to_fold: dict[str, int] | None = None,
    landmark_cache_dir: str = "cache/landmarks",
    roi_cache_dir: str | None = None,
    results_path: str | None = "cache/bitrate_results.json",
    max_seconds: float | None = 20.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    target_height: int | None = 720,
    preset: str = "ultrafast",
    n_splits: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    resume: bool = True,
) -> dict:
    """Re-encode matched videos across H.264 bitrates and quantify detector ROC-AUC & FPR shift."""
    if not video_paths:
        raise ValueError("video_paths cannot be empty")
    if not bitrates_kbps:
        raise ValueError("bitrates_kbps cannot be empty")

    normalized_clips = []
    for item in video_paths:
        if isinstance(item, dict):
            normalized_clips.append(item)
        else:
            parsed = parse_video_identity_metadata(Path(item))
            if parsed is None:
                raise ValueError(f"Could not infer label/identity metadata for {item}")
            normalized_clips.append(parsed)

    use_frozen_oof = fold_models is not None and video_to_fold is not None
    kbps_list = [int(k) for k in bitrates_kbps]
    res_file = Path(results_path) if results_path else None
    per_clip_scores: dict[int, dict[str, dict]] = {k: {} for k in kbps_list}
    skipped = []

    if resume and res_file is not None and res_file.is_file():
        try:
            saved = json.loads(res_file.read_text(encoding="utf-8"))
            for k in kbps_list:
                for rec in saved.get("per_bitrate_clips", {}).get(str(k), []):
                    per_clip_scores[k][rec["video_id"]] = rec
            resumed_n = min((len(per_clip_scores[k]) for k in kbps_list), default=0)
            if resumed_n > 0:
                print(
                    f"  Resumed {resumed_n}/{len(normalized_clips)} bitrate-sweep clips from {res_file}",
                    flush=True,
                )
        except Exception:
            pass

    parsed_all = [_extract_pair_fields(c, i) for i, c in enumerate(normalized_clips)]
    _, comp_ids = _find_connected_components(parsed_all)
    comp_by_vid = {normalized_clips[i]["video_id"]: int(comp_ids[i]) for i in range(len(normalized_clips))}

    with tempfile.TemporaryDirectory(prefix="cardiobreak_bitrate_") as tmp_root:
        tmp_dir = Path(tmp_root)
        active_roi_cache = str(tmp_dir / "roi_cache") if roi_cache_dir is None else roi_cache_dir
        # Keep in-memory feature matrices when running standalone CV without pre-fitted fold_models.
        cv_buffers: dict[int, tuple[list, list, list, list]] = {
            k: ([], [], [], []) for k in kbps_list
        }

        for idx, clip in enumerate(normalized_clips, start=1):
            vid = clip["video_id"]
            if use_frozen_oof and vid not in video_to_fold:
                continue
            pending_kbps = [k for k in kbps_list if vid not in per_clip_scores[k]]
            if use_frozen_oof and not pending_kbps:
                continue

            src_path = Path(clip["video_path"])
            clip_tmp_dir = tmp_dir / f"clip_{idx}"
            clip_tmp_dir.mkdir(parents=True, exist_ok=True)
            local_src = clip_tmp_dir / src_path.name
            vid_hash = hashlib.sha256(vid.encode("utf-8")).hexdigest()[:12]
            tracked_coords = None

            try:
                # Stage clean video on fast scratch disk preserving filename for stable landmark caching.
                shutil.copyfile(src_path, local_src)
                tracked_coords, _ = track_video_landmarks(
                    local_src,
                    model_path=model_path,
                    cache_dir=landmark_cache_dir,
                    max_seconds=max_seconds,
                    target_height=target_height,
                )

                for kbps in kbps_list:
                    if use_frozen_oof and vid in per_clip_scores[kbps]:
                        continue
                    enc_path = clip_tmp_dir / f"{vid_hash}_{kbps}k.mp4"
                    try:
                        reencode_h264_bitrate(
                            local_src,
                            enc_path,
                            bitrate_kbps=kbps,
                            max_seconds=max_seconds,
                            target_height=target_height,
                            preset=preset,
                        )
                        if use_frozen_oof:
                            fold_model = fold_models[video_to_fold[vid]]
                            score_info = _score_attacked_video_oof(
                                str(enc_path),
                                fold_model=fold_model,
                                model_path=model_path,
                                cache_dir=active_roi_cache,
                                window_sec=window_sec,
                                step_sec=step_sec,
                                max_seconds=max_seconds,
                                target_height=target_height,
                                tracked_coords=tracked_coords,
                            )
                            per_clip_scores[kbps][vid] = {
                                "video_id": vid,
                                "label": int(clip["label"]),
                                "component_id": comp_by_vid[vid],
                                "mean_prob": score_info["mean_prob"],
                                "pred_label": score_info["pred_label"],
                                "num_windows": score_info["num_windows"],
                            }
                        else:
                            rois = _extract_rois_from_video_with_coords(
                                enc_path,
                                model_path=model_path,
                                cache_dir=active_roi_cache,
                                tracked_coords=tracked_coords,
                                max_seconds=max_seconds,
                                target_height=target_height,
                            )
                            x_c, x_p = extract_video_window_features(
                                rois, window_sec=window_sec, step_sec=step_sec
                            )
                            if len(x_c) == 0:
                                continue
                            x_full = np.hstack([x_c, x_p])
                            x_buf, y_buf, p_buf, v_buf = cv_buffers[kbps]
                            x_buf.append(x_full)
                            y_buf.append(np.full(len(x_full), int(clip["label"]), dtype=np.int64))
                            pair_meta = {
                                "source_id": clip["source_id"],
                                "target_id": clip["target_id"],
                                "label": int(clip["label"]),
                            }
                            p_buf.extend([pair_meta] * len(x_full))
                            v_buf.extend([vid] * len(x_full))
                    finally:
                        if enc_path.exists():
                            enc_path.unlink()
            except Exception as exc:
                skipped.append({"video_id": vid, "reason": str(exc)})
                continue
            finally:
                if local_src.exists():
                    local_src.unlink()

            print(f"  Bitrate sweep [{idx}/{len(normalized_clips)}] processed {vid}", flush=True)
            if use_frozen_oof and res_file is not None:
                _atomic_write_json(
                    res_file,
                    {
                        "per_bitrate_clips": {
                            str(k): list(per_clip_scores[k].values()) for k in kbps_list
                        },
                        "skipped": skipped,
                    },
                )

        if not use_frozen_oof:
            for kbps in kbps_list:
                x_buf, y_buf, p_buf, v_buf = cv_buffers[kbps]
                if not x_buf:
                    continue
                res_cv = train_and_evaluate_detector(
                    np.vstack(x_buf),
                    np.concatenate(y_buf),
                    p_buf,
                    video_ids=v_buf,
                    n_splits=n_splits,
                    seed=seed,
                    model_type="logreg",
                )
                for vp in res_cv["video_predictions"]:
                    vid_id = vp["video_id"]
                    per_clip_scores[kbps][vid_id] = {
                        "video_id": vid_id,
                        "label": int(vp["true_label"]),
                        "component_id": comp_by_vid[vid_id],
                        "mean_prob": float(vp["mean_prob"]),
                        "pred_label": int(vp["pred_label"]),
                        "num_windows": int(vp["num_windows"]),
                    }

    bitrate_metrics = {}
    for kbps in kbps_list:
        recs = list(per_clip_scores[kbps].values())
        if not recs:
            continue
        y_t = np.asarray([r["label"] for r in recs], dtype=np.int64)
        y_p = np.asarray([r["mean_prob"] for r in recs], dtype=np.float64)
        stats = _binary_classification_stats(y_t, y_p, threshold=0.5)
        auc_ci = None
        if np.isfinite(stats["roc_auc"]):
            try:
                auc_ci = bootstrap_subject_metric(
                    [r["component_id"] for r in recs],
                    recs,
                    lambda items: _safe_roc_auc(
                        np.asarray([it["label"] for it in items], dtype=np.int64),
                        np.asarray([it["mean_prob"] for it in items], dtype=np.float64),
                    ),
                    n_boot=n_boot,
                    seed=seed,
                )
            except RuntimeError:
                auc_ci = None

        bitrate_metrics[str(kbps)] = {
            "bitrate_kbps": int(kbps),
            "num_videos": len(recs),
            **stats,
            "roc_auc_ci": auc_ci,
        }
        print(
            f"  H.264 {kbps:4d} kbps | n={len(recs)} | ROC-AUC={stats['roc_auc']:.4f} | "
            f"FPR={stats['false_positive_rate']:.3f} | TPR={stats['true_positive_rate']:.3f}"
        )

    out = {
        "evaluation_mode": "frozen_oof" if use_frozen_oof else "cv_refit",
        "bitrates": bitrate_metrics,
        "per_bitrate_clips": {str(k): list(per_clip_scores[k].values()) for k in kbps_list},
        "skipped": skipped,
    }
    if res_file is not None:
        _atomic_write_json(res_file, out)
    return out


def run_window_duration_sweep(
    dataset_root: str = "data/faceforensics_c23",
    model_path: str = "models/face_landmarker.task",
    cache_dir: str = "cache/roi_signals_35s",
    results_path: str | None = "cache/window_results.json",
    window_durations: tuple[float, ...] = (10.0, 30.0),
    max_pairs: int | None = 40,
    max_seconds: float | None = 35.0,
    n_splits: int = 5,
    target_height: int | None = 720,
    n_boot: int = 1000,
    seed: int = 42,
    ffpp_dataset_root: str | Path | None = None,
) -> dict:
    """Compare 10s vs 30s analysis windows for latency, FFT resolution, stability, and ROC-AUC."""
    print("Running window duration sweep (10s vs 30s)...")
    clips = (
        discover_multicorpus_dataset(dataset_root, ffpp_dataset_root)
        if ffpp_dataset_root
        else discover_dfd_dataset(dataset_root)
    )
    selected_videos, _ = build_matched_dfd_pairs(
        clips, max_pairs=max_pairs, n_splits=n_splits, seed=seed
    )

    roi_by_vid = {}
    meta_by_vid = {}
    for idx, clip in enumerate(selected_videos, start=1):
        try:
            rois = get_multi_roi_video_signals(
                clip["video_path"],
                model_path=model_path,
                cache_dir=roi_cache_dir_for_clip(cache_dir, clip),
                max_seconds=max_seconds,
                target_height=target_height,
            )
            roi_by_vid[clip["video_id"]] = rois
            meta_by_vid[clip["video_id"]] = clip
            if idx % 5 == 0 or idx == len(selected_videos):
                tag = "cache" if rois.get("from_cache") else "extracted"
                print(f"  Window sweep [{idx}/{len(selected_videos)}] ({tag}) {clip['video_id']}", flush=True)
        except Exception:
            continue

    window_metrics = {}
    for win_sec in window_durations:
        step_sec = 5.0 if win_sec <= 15.0 else 10.0
        X_list, y_list, pair_list, vid_list = [], [], [], []
        within_video_coh_stds = []
        features_by_video = {}

        for vid, rois in roi_by_vid.items():
            clip = meta_by_vid[vid]
            x_c, x_p = extract_video_window_features(
                rois, window_sec=float(win_sec), step_sec=float(step_sec)
            )
            if len(x_c) == 0:
                continue
            features_by_video[vid] = np.hstack([x_c, x_p])

        usable_ids = (
            _complete_matched_video_ids(selected_videos, features_by_video)
            if ffpp_dataset_root else set(features_by_video)
        )
        for vid, x_full in features_by_video.items():
            if vid not in usable_ids:
                continue
            clip = meta_by_vid[vid]
            X_list.append(x_full)
            y_list.append(np.full(len(x_full), int(clip["label"]), dtype=np.int64))
            pair_meta = {
                "source_id": clip["source_id"],
                "target_id": clip["target_id"],
                "label": int(clip["label"]),
            }
            pair_list.extend([pair_meta] * len(x_full))
            vid_list.extend([vid] * len(x_full))
            if len(x_full) >= 2:
                # Mean within-video std over the 18 Welch coherence features
                within_video_coh_stds.append(
                    float(np.mean(np.std(x_full[:, : len(COHERENCE_FEATURE_NAMES)], axis=0)))
                )

        if not X_list:
            continue

        X_all = np.vstack(X_list)
        y_all = np.concatenate(y_list)
        parsed = [_extract_pair_fields(p, i) for i, p in enumerate(pair_list)]
        comps, _ = _find_connected_components(parsed)
        eff_splits = min(n_splits, len(comps))
        if eff_splits < 2:
            continue

        cv_res = train_and_evaluate_detector(
            X_all,
            y_all,
            pair_list,
            video_ids=vid_list,
            n_splits=eff_splits,
            seed=seed,
            model_type="logreg",
        )
        vpreds = cv_res["video_predictions"]
        v_pairs = [_extract_pair_fields(meta_by_vid[vp["video_id"]], i) for i, vp in enumerate(vpreds)]
        _, v_comp_ids = _find_connected_components(v_pairs)

        auc_ci = None
        try:
            auc_ci = bootstrap_subject_metric(
                v_comp_ids.tolist(),
                vpreds,
                lambda items: _safe_roc_auc(
                    np.asarray([it["true_label"] for it in items], dtype=np.int64),
                    np.asarray([it["mean_prob"] for it in items], dtype=np.float64),
                ),
                n_boot=n_boot,
                seed=seed,
            )
        except RuntimeError:
            auc_ci = None

        fft_res_bpm = 60.0 / float(win_sec)
        window_metrics[f"{float(win_sec):.0f}s"] = {
            "window_sec": float(win_sec),
            "step_sec": float(step_sec),
            "latency_sec": float(win_sec),
            "fft_bin_resolution_bpm": fft_res_bpm,
            "num_usable_videos": len(vpreds),
            "num_windows": int(len(X_all)),
            "video_roc_auc": cv_res["video_roc_auc"],
            "video_roc_auc_ci": auc_ci,
            "video_accuracy": cv_res["video_accuracy"],
            "mean_within_video_coh_std": (
                float(np.mean(within_video_coh_stds)) if within_video_coh_stds else None
            ),
        }
        print(
            f"  Window={win_sec:.0f}s (FFT bin={fft_res_bpm:.1f} BPM) | clips={len(vpreds)} | "
            f"ROC-AUC={cv_res['video_roc_auc']:.4f} | Acc={cv_res['video_accuracy']:.4f}"
        )

    out = {"windows": window_metrics}
    if results_path is not None:
        _atomic_write_json(Path(results_path), out)
    return out


# ============================================================
# UBFC-rPPG DATASET BOOTSTRAPPING & WINDOW EVALUATION
# ============================================================


def load_ubfc_dataset2_ground_truth(gt_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load UBFC-rPPG Dataset 2 3-row ground_truth.txt -> (timestamps_sec, hr_bpm)."""
    arr = np.loadtxt(str(gt_path), ndmin=2)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        raise ValueError(
            f"UBFC Dataset 2 ground truth must have 3 rows x N>=2 columns (got {arr.shape})"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("UBFC Dataset 2 ground truth contains NaN or infinite values")

    hr_bpm = arr[1].astype(np.float64)
    ts_sec = arr[2].astype(np.float64)
    ts_sec = ts_sec - ts_sec[0]
    if np.any(np.diff(ts_sec) <= 0) or np.any(hr_bpm <= 0):
        raise ValueError("Invalid timestamps or heart rate values in UBFC Dataset 2 ground truth")
    return ts_sec, hr_bpm


def _extract_ubfc_rois_safe(
    vid_path: Path,
    model_path: str,
    cache_dir: str,
    isolate_subprocess: bool,
) -> dict:
    """Load UBFC multi-ROI cache or extract safely in an isolated child process."""
    vid_size = vid_path.stat().st_size
    resolved_model = ensure_face_landmarker_model(model_path, auto_download=True)
    cache_path = get_multi_roi_cache_path(
        vid_path,
        resolved_model,
        cache_dir=cache_dir,
        target_height=None,
        max_seconds=None,
    )
    cached = load_multi_roi_cache(cache_path, vid_size)
    if cached is not None:
        return cached

    if not isolate_subprocess:
        return get_multi_roi_video_signals(
            str(vid_path),
            model_path=model_path,
            cache_dir=cache_dir,
            max_seconds=None,
            target_height=None,
        )

    payload = json.dumps({
        "video_path": str(vid_path),
        "model_path": str(model_path),
        "cache_dir": str(cache_dir),
    })
    worker = (
        "import json, sys; from deepfake_detector import get_multi_roi_video_signals; "
        "cfg = json.loads(sys.argv[1]); "
        "get_multi_roi_video_signals(cfg['video_path'], cfg['model_path'], "
        "cache_dir=cfg['cache_dir'], max_seconds=None, target_height=None)"
    )
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", worker, payload],
        cwd=str(Path(__file__).resolve().parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-240:]
        raise RuntimeError(
            f"Isolated UBFC extractor exited with code {proc.returncode}: {err_tail}"
        )

    extracted = load_multi_roi_cache(cache_path, vid_size)
    if extracted is None:
        raise RuntimeError(f"Isolated UBFC extractor did not write cache {cache_path}")
    return extracted


def evaluate_ubfc_dataset(
    ubfc_root: str | Path,
    model_path: str = "models/face_landmarker.task",
    cache_dir: str = "cache/ubfc_signals",
    rgb_cache_dir: str | Path | None = None,
    results_path: str | None = "cache/ubfc_results.json",
    window_durations: tuple[float, ...] = (10.0, 15.0, 30.0),
    step_sec: float = 5.0,
    isolate_subprocess: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Evaluate Green/CHROM/POS on UBFC DATASET_1 or DATASET_2 with 1,000-iter subject CIs."""
    root = Path(ubfc_root)
    if not root.is_dir():
        raise FileNotFoundError(f"UBFC dataset directory not found: {root}")

    recordings = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        vid_file = sub / "vid.avi"
        if not vid_file.is_file():
            continue
        if (sub / "gtdump.xmp").is_file():
            recordings.append((sub.name, vid_file, sub / "gtdump.xmp", "d1"))
        elif (sub / "gtdump.txt").is_file():
            recordings.append((sub.name, vid_file, sub / "gtdump.txt", "d1"))
        elif (sub / "ground_truth.txt").is_file():
            recordings.append((sub.name, vid_file, sub / "ground_truth.txt", "d2"))

    if not recordings:
        raise RuntimeError(f"No valid UBFC subject folders found under {root}")

    rppg_index = _index_rppg_rgb_cache(rgb_cache_dir)
    print(
        f"Running UBFC evaluation across {len(recordings)} subjects in {root} "
        f"(indexed {len(rppg_index)} cached RGB traces)...",
        flush=True,
    )
    by_window = {float(w): {} for w in window_durations}
    skipped = []

    for idx, (sub_id, vid_path, gt_path, fmt) in enumerate(recordings, start=1):
        try:
            if fmt == "d1":
                gt_ts, ref_hr, _ = load_ubfc_ground_truth(str(gt_path))
            else:
                gt_ts, ref_hr = load_ubfc_dataset2_ground_truth(gt_path)

            vid_size = vid_path.stat().st_size
            cached_npz = rppg_index.get(vid_size)
            if cached_npz is not None:
                with np.load(cached_npz, allow_pickle=False) as rgb_cached:
                    combined_rgb = rgb_cached["smoothed_rgb_signals"].copy()
                    fps = float(rgb_cached["fps"].item())
                src_tag = "rgb_cache"
            else:
                rois = _extract_ubfc_rois_safe(
                    vid_path,
                    model_path=model_path,
                    cache_dir=cache_dir,
                    isolate_subprocess=isolate_subprocess,
                )
                fps = float(rois["fps"])
                # Use weighted facial skin mean across forehead and cheeks for clean UBFC traces.
                stacked = np.stack([rois["forehead"], rois["left_cheek"], rois["right_cheek"]], axis=0)
                valid = np.all(np.isfinite(stacked), axis=2)
                combined_rgb = np.full((rois["num_frames"], 3), np.nan, dtype=np.float64)
                any_valid = np.any(valid, axis=0)
                for t_i in np.flatnonzero(any_valid):
                    combined_rgb[t_i] = np.mean(stacked[valid[:, t_i], t_i], axis=0)
                src_tag = "roi_cache" if rois.get("from_cache") else "extracted"

            processed = interpolate_missing_rgb(combined_rgb, max_gap=5)
            video_ts = np.arange(len(processed), dtype=np.float64) / fps
            overlap_dur = float(min(video_ts[-1], gt_ts[-1]))
            pulses = {
                "Green": extract_green(processed, fs=fps),
                "CHROM": extract_chrom(processed, fs=fps),
                "POS": extract_pos(processed, fs=fps),
            }

            for win_sec in window_durations:
                if overlap_dur - 4.0 < win_sec:
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    m = evaluate_hr_methods(
                        dict(pulses),
                        video_ts,
                        gt_ts,
                        ref_hr,
                        overlap_dur,
                        window_sec=float(win_sec),
                        step_sec=step_sec,
                    )
                by_window[float(win_sec)][sub_id] = m

            print(f"  UBFC [{idx}/{len(recordings)}] ({src_tag}) evaluated {sub_id}", flush=True)
        except Exception as exc:
            skipped.append({"subject_id": sub_id, "reason": str(exc)})
            print(f"  UBFC [{idx}/{len(recordings)}] skipped {sub_id}: {exc}", flush=True)

    summary_windows = {}
    for win_sec in window_durations:
        sub_map = by_window[float(win_sec)]
        if not sub_map:
            continue
        method_stats = {}
        for alg in ("Green", "CHROM", "POS"):
            maes = np.asarray(
                [sub_map[s][alg]["mae"] for s in sub_map if np.isfinite(sub_map[s][alg]["mae"])],
                dtype=np.float64,
            )
            if maes.size == 0:
                continue
            method_stats[alg] = bootstrap_ci(maes, n_boot=n_boot, seed=seed)
        summary_windows[f"{float(win_sec):.0f}s"] = {
            "window_sec": float(win_sec),
            "fft_bin_resolution_bpm": 60.0 / float(win_sec),
            "num_subjects": len(sub_map),
            "methods": method_stats,
            "per_subject": {
                s: {alg: float(sub_map[s][alg]["mae"]) for alg in ("Green", "CHROM", "POS")}
                for s in sorted(sub_map)
            },
        }

    out = {"dataset_root": str(root), "windows": summary_windows, "skipped": skipped}
    if results_path is not None:
        _atomic_write_json(Path(results_path), out)
    return out


# ============================================================
# SAVED DETECTOR & ATTACK BOOTSTRAPPING & PUBLICATION PLOTS
# ============================================================


def compute_saved_milestone_bootstraps(
    detector_bundle: dict,
    attack_results_path: str | Path = "cache/attack_results.json",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute paired connected-component 1,000-iter 95% CIs for detector & attack outputs."""
    clean_vpreds = detector_bundle["clean_video_predictions"]
    video_meta = detector_bundle["video_meta"]
    parsed_pairs = [_extract_pair_fields(video_meta[v["video_id"]], i) for i, v in enumerate(clean_vpreds)]
    _, comp_ids = _find_connected_components(parsed_pairs)
    component_count = int(len(np.unique(comp_ids)))
    corpus_counts = defaultdict(int)
    for video in clean_vpreds:
        meta = video_meta[video["video_id"]]
        corpus_counts[str(meta.get("corpus", "DFD"))] += 1

    clean_items = [
        {
            "video_id": vp["video_id"],
            "true_label": int(vp["true_label"]),
            "mean_prob": float(vp["mean_prob"]),
            "pred_label": int(vp["pred_label"]),
            "component_id": int(comp_ids[i]),
        }
        for i, vp in enumerate(clean_vpreds)
    ]

    detector_auc_ci = bootstrap_subject_metric(
        comp_ids.tolist(),
        clean_items,
        lambda items: _safe_roc_auc(
            np.asarray([it["true_label"] for it in items], dtype=np.int64),
            np.asarray([it["mean_prob"] for it in items], dtype=np.float64),
        ),
        n_boot=n_boot,
        seed=seed,
    )
    detector_acc_ci = bootstrap_subject_metric(
        comp_ids.tolist(),
        clean_items,
        lambda items: float(np.mean([it["pred_label"] == it["true_label"] for it in items])),
        n_boot=n_boot,
        seed=seed,
    )

    attack_boot = {}
    attack_file = Path(attack_results_path)
    if attack_file.is_file():
        saved_attack = json.loads(attack_file.read_text(encoding="utf-8"))
        expected_signature = detector_bundle.get("baseline_signature")
        saved_signature = saved_attack.get("baseline_signature")
        combined_corpora = len(corpus_counts) > 1
        if saved_attack.get("variants") and (
            (expected_signature is not None and saved_signature is not None and saved_signature != expected_signature)
            or (combined_corpora and (expected_signature is None or saved_signature != expected_signature))
        ):
            raise ValueError(
                "Saved attacks belong to a different detector baseline. Rerun the attacks "
                "with this corpus selection and frozen folds before computing paired CIs."
            )
        clean_by_vid = {item["video_id"]: item for item in clean_items}
        for v_name, v_data in saved_attack.get("variants", {}).items():
            clips_list = v_data.get("clips", [])
            if not clips_list:
                continue
            for attack in clips_list:
                clean = clean_by_vid.get(attack["video_id"])
                if clean is None or clean["true_label"] != 1 or clean["pred_label"] != 1:
                    raise ValueError(f"Saved attack is not a clean true-positive in this baseline: {attack['video_id']}")
                if not np.isclose(float(attack.get("clean_prob", np.nan)), clean["mean_prob"], rtol=0, atol=1e-8):
                    raise ValueError(f"Saved attack clean probability differs from this baseline: {attack['video_id']}")
            atk_by_vid = {c["video_id"]: c for c in clips_list}
            if len(atk_by_vid) != len(clips_list):
                raise ValueError(f"Duplicate attacked video IDs in {v_name}")
            joint_items = []
            for item in clean_items:
                vid_id = item["video_id"]
                atk = atk_by_vid.get(vid_id)
                joint_items.append({
                    **item,
                    "attacked_score": (
                        float(atk["attacked_prob"]) if atk is not None else item["mean_prob"]
                    ),
                    "is_attacked_tp": atk is not None,
                    "bypassed": bool(atk["bypassed"]) if atk is not None else False,
                })

            atk_auc_ci = bootstrap_subject_metric(
                comp_ids.tolist(),
                joint_items,
                lambda items: _safe_roc_auc(
                    np.asarray([it["true_label"] for it in items], dtype=np.int64),
                    np.asarray([it["attacked_score"] for it in items], dtype=np.float64),
                ),
                n_boot=n_boot,
                seed=seed,
            )

            def _paired_auc_drop(items):
                y_t = np.asarray([it["true_label"] for it in items], dtype=np.int64)
                c_auc = _safe_roc_auc(y_t, np.asarray([it["mean_prob"] for it in items], dtype=np.float64))
                a_auc = _safe_roc_auc(y_t, np.asarray([it["attacked_score"] for it in items], dtype=np.float64))
                return None if (c_auc is None or a_auc is None) else float(c_auc - a_auc)

            drop_ci = bootstrap_subject_metric(
                comp_ids.tolist(), joint_items, _paired_auc_drop, n_boot=n_boot, seed=seed
            )

            tp_items = [it for it in joint_items if it["is_attacked_tp"]]
            bypass_ci = bootstrap_subject_metric(
                [it["component_id"] for it in tp_items],
                tp_items,
                lambda items: float(np.mean([it["bypassed"] for it in items])),
                n_boot=n_boot,
                seed=seed,
            )
            attack_boot[v_name] = {
                "num_attacked": len(tp_items),
                "num_attacked_components": len({it["component_id"] for it in tp_items}),
                "attacked_roc_auc_ci": atk_auc_ci,
                "auc_drop_ci": drop_ci,
                "bypass_rate_ci": bypass_ci,
                "mean_psnr_db": float(v_data.get("mean_psnr_db", float("nan"))),
            }

    return {
        "m2": {
            "num_videos": len(clean_vpreds),
            "num_identity_components": component_count,
            "videos_by_corpus": dict(sorted(corpus_counts.items())),
            "video_roc_auc_ci": detector_auc_ci,
            "video_accuracy_ci": detector_acc_ci,
        },
        "m3": attack_boot,
    }


def generate_benchmark_plots(
    summary: dict,
    figures_dir: str | Path = "figures",
    detector_results: dict | None = None,
) -> dict[str, str]:
    """Export publication-quality matplotlib figures summarizing all evaluation stages."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, str] = {}

    # 1. rPPG UBFC MAE with 95% Bootstrapped CI (when evaluated)
    ubfc_windows = summary.get("ubfc", {}).get("windows", {})
    if ubfc_windows:
        preferred_key = "15s" if "15s" in ubfc_windows else next(iter(ubfc_windows))
        methods = ubfc_windows[preferred_key].get("methods", {})
        algs = [a for a in ("Green", "CHROM", "POS") if a in methods]
        if algs:
            pts = [methods[a]["point_estimate"] for a in algs]
            err_lo = [methods[a]["point_estimate"] - methods[a]["ci_low"] for a in algs]
            err_hi = [methods[a]["ci_high"] - methods[a]["point_estimate"] for a in algs]
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            colors = ["#4C9F70", "#2B6CB0", "#D97706"]
            ax.bar(algs, pts, yerr=[err_lo, err_hi], capsize=6, color=colors[: len(algs)], alpha=0.9)
            ax.axhline(5.0, color="#DC2626", linestyle="--", linewidth=1.3, label="MAE Gate (5.0 BPM)")
            ax.set_ylabel("MAE (BPM)")
            ax.set_title(f"UBFC-rPPG Heart-Rate Error ({preferred_key}, 95% Subject CI)")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            out_p = fig_dir / "fig1_m1_hr_ci.png"
            fig.savefig(out_p, dpi=200)
            plt.close(fig)
            saved_paths["m1_hr_ci"] = str(out_p)

    # 2. Detector Feature Progression Bar Chart (when detector_results dict provided)
    if detector_results and detector_results.get("models"):
        stage_order = [
            ("coherence_logreg", "Coherence"),
            ("coherence_sync_logreg", "Coherence+PLV"),
            ("coherence_plus_pivot_logreg", "Coherence+PLV+Pivot"),
        ]
        avail = [(k, lbl) for k, lbl in stage_order if k in detector_results["models"]]
        if avail:
            aucs = [detector_results["models"][k]["video_roc_auc"] for k, _ in avail]
            lbls = [lbl for _, lbl in avail]
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            bars = ax.bar(lbls, aucs, color=["#94A3B8", "#60A5FA", "#1D4ED8"])
            ax.axhline(0.65, color="#DC2626", linestyle="--", linewidth=1.3, label="Go/No-Go Gate (0.65)")
            ax.set_ylim(0.45, max(0.80, max(aucs) + 0.08))
            for bar, val in zip(bars, aucs):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.4f}", ha="center", fontsize=9)
            ax.set_ylabel("5-Fold Identity-Disjoint Video ROC-AUC")
            ax.set_title("M2 Matched Detector Ablation Progression")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            out_p = fig_dir / "fig2_m2_ablation.png"
            fig.savefig(out_p, dpi=200)
            plt.close(fig)
            saved_paths["m2_ablation"] = str(out_p)

    # 3. M3 Adversarial AUC Collapse & Bypass Rate with 95% Bootstrapped CIs
    boot = summary.get("bootstraps", {})
    m3_boot = boot.get("m3", {})
    if m3_boot and boot.get("m2", {}).get("video_roc_auc_ci"):
        clean_ci = boot["m2"]["video_roc_auc_ci"]
        names = ["Clean M2"]
        aucs = [clean_ci["point_estimate"]]
        err_l = [clean_ci["point_estimate"] - clean_ci["ci_low"]]
        err_h = [clean_ci["ci_high"] - clean_ci["point_estimate"]]
        for v_key, label in (
            ("variant_a", "Var A (Sine)"),
            ("variant_b", "Var B (HRV)"),
            ("variant_c", "Var C (Jitter)"),
            ("variant_d", "Var D (Arterial harmonic)"),
        ):
            if v_key in m3_boot:
                c = m3_boot[v_key]["attacked_roc_auc_ci"]
                names.append(label)
                aucs.append(c["point_estimate"])
                err_l.append(c["point_estimate"] - c["ci_low"])
                err_h.append(c["ci_high"] - c["point_estimate"])

        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        palette = ["#1D4ED8", "#F59E0B", "#EA580C", "#DC2626", "#7C3AED"]
        ax.bar(names, aucs, yerr=[err_l, err_h], capsize=5, color=palette[: len(names)], alpha=0.9)
        ax.axhline(0.65, color="#DC2626", linestyle="--", linewidth=1.2, label="M2 Gate (0.65)")
        ax.axhline(0.50, color="#64748B", linestyle=":", linewidth=1.2, label="Chance (0.50)")
        ax.set_ylim(0.40, max(0.85, max(aucs) + 0.12))
        ax.set_ylabel("Video ROC-AUC (95% Component Bootstrap CI)")
        ax.set_title("M3 Sub-LSB Lossless Pulse Attack: Detector ROC-AUC Collapse")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out_p = fig_dir / "fig3_m3_attack_collapse.png"
        fig.savefig(out_p, dpi=200)
        plt.close(fig)
        saved_paths["m3_attack_collapse"] = str(out_p)

    # 4. M4 H.264 Bitrate Sweep (ROC-AUC & FPR vs Bitrate)
    br_map = summary.get("bitrate_sweep", {}).get("bitrates", {})
    if br_map:
        ordered = sorted(br_map.values(), key=lambda d: d["bitrate_kbps"], reverse=True)
        kbps_vals = [str(d["bitrate_kbps"]) for d in ordered]
        aucs = [d["roc_auc"] for d in ordered]
        fprs = [d["false_positive_rate"] for d in ordered]

        fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
        ax1.plot(kbps_vals, aucs, marker="o", linewidth=2.0, color="#1D4ED8", label="Video ROC-AUC")
        ax1.set_xlabel("H.264 Target Bitrate (kbps)")
        ax1.set_ylabel("Video ROC-AUC", color="#1D4ED8")
        ax1.set_ylim(0.35, 0.90)
        ax1.axhline(0.65, color="#1D4ED8", linestyle="--", alpha=0.5, linewidth=1.0)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(kbps_vals, fprs, marker="s", linestyle="--", linewidth=1.8, color="#DC2626", label="Real Clip FPR")
        ax2.set_ylabel("False-Positive Rate (Real -> Fake)", color="#DC2626")
        ax2.set_ylim(0.0, 1.0)
        ax1.set_title("M4 H.264 Compression Stress Test: ROC-AUC & FPR vs. Bitrate")
        fig.tight_layout()
        out_p = fig_dir / "fig4_m4_bitrate_sweep.png"
        fig.savefig(out_p, dpi=200)
        plt.close(fig)
        saved_paths["m4_bitrate_sweep"] = str(out_p)

    # 5. M4 Window Duration & Corneal Feasibility 2-Panel Plot
    win_map = summary.get("window_sweep", {}).get("windows", {})
    corneal = summary.get("corneal_study", {})
    if win_map or corneal:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
        if win_map:
            w_items = sorted(win_map.values(), key=lambda d: d["window_sec"])
            w_lbls = [f"{int(d['window_sec'])}s\n(dF={d['fft_bin_resolution_bpm']:.1f} BPM)" for d in w_items]
            w_aucs = [d["video_roc_auc"] for d in w_items]
            axes[0].bar(w_lbls, w_aucs, color=["#3B82F6", "#0EA5E9"][: len(w_lbls)])
            axes[0].axhline(0.65, color="#DC2626", linestyle="--", linewidth=1.1)
            axes[0].set_ylim(0.45, max(0.85, max(w_aucs) + 0.1))
            axes[0].set_title("Window Duration Sweep (10s vs 30s)")
            axes[0].set_ylabel("Video ROC-AUC")
            axes[0].grid(axis="y", alpha=0.3)
        else:
            axes[0].set_visible(False)

        if corneal and "real_iou_ci" in corneal:
            metrics_lbl = ["Real IoU", "Fake IoU", "Real NCC", "Fake NCC"]
            c_pts = [
                corneal["real_iou_ci"]["point_estimate"],
                corneal["fake_iou_ci"]["point_estimate"],
                corneal["real_ncc_ci"]["point_estimate"],
                corneal["fake_ncc_ci"]["point_estimate"],
            ]
            c_colors = ["#10B981", "#EF4444", "#059669", "#B91C1C"]
            axes[1].bar(metrics_lbl, c_pts, color=c_colors)
            axes[1].set_title(
                f"Corneal Study (IoU AUC={corneal['iou_roc_auc']:.2f}, NCC AUC={corneal['ncc_roc_auc']:.2f})"
            )
            axes[1].set_ylabel("Bilateral Similarity Score")
            axes[1].grid(axis="y", alpha=0.3)
        else:
            axes[1].set_visible(False)

        fig.tight_layout()
        out_p = fig_dir / "fig5_m4_window_corneal.png"
        fig.savefig(out_p, dpi=200)
        plt.close(fig)
        saved_paths["m4_window_corneal"] = str(out_p)

    # 6. Spoof-aware counter-defense ROC (same-cohort 51 vs. 61 feature refits).
    defense = summary.get("spoof_defense", {})
    clean_curves = defense.get("clean", {})
    attack_curves = defense.get("attacked", {})
    if "baseline" in clean_curves and "spoof_aware" in clean_curves:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
        for model_key, label, color, style in (
            ("baseline", "51 features (refit)", "#2563EB", "--"),
            ("spoof_aware", "61 features (spoof-aware)", "#DC2626", "-"),
        ):
            roc = clean_curves[model_key]
            axes[0].plot(roc["fpr"], roc["tpr"], linestyle=style, color=color,
                         linewidth=2.0, label=f"{label} (AUC={roc['roc_auc']:.3f})")
        axes[0].plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=1.0)
        axes[0].set_title(f"Clean clips (n={defense.get('num_clean_videos', 0)})")
        axes[0].set_xlabel("False-positive rate")
        axes[0].set_ylabel("True-positive rate")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].grid(alpha=0.25)

        palette = {
            "variant_a": "#2563EB", "variant_b": "#EA580C",
            "variant_c": "#16A34A", "variant_d": "#7C3AED",
        }
        names = {
            "variant_a": "Variant A", "variant_b": "Variant B",
            "variant_c": "Variant C", "variant_d": "Variant D",
        }
        for variant in ("variant_a", "variant_b", "variant_c", "variant_d"):
            curves = attack_curves.get(variant, {})
            for model_key, suffix, style, alpha in (
                ("baseline", "51f", "--", 0.65),
                ("spoof_aware", "def", "-", 1.0),
            ):
                roc = curves.get(model_key)
                if not roc or not roc.get("num_attacked", 0):
                    continue
                axes[1].plot(
                    roc["fpr"], roc["tpr"], linestyle=style,
                    color=palette[variant], alpha=alpha, linewidth=1.8,
                    label=f"{names[variant]} {suffix} (AUC={roc['roc_auc']:.3f}, n={roc['num_attacked']})",
                )
        axes[1].plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=1.0)
        axes[1].set_title("A–D scenarios (dashed = baseline, solid = augmented)")
        axes[1].set_xlabel("False-positive rate")
        axes[1].set_ylabel("True-positive rate")
        roc_handles, roc_labels = axes[1].get_legend_handles_labels()
        if roc_handles:
            axes[1].legend(frameon=False, fontsize=7)
        else:
            axes[1].text(
                0.5, 0.5, "No retained A–D attack scores",
                transform=axes[1].transAxes, ha="center", va="center",
            )
        axes[1].grid(alpha=0.25)
        fig.suptitle("Spoof-Aware Counter-Defense: Identity-Disjoint ROC")
        fig.text(
            0.5, 0.01,
            "Each attack scenario retains clean scores for all videos outside its attacked subset.",
            ha="center", fontsize=8,
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        out_p = fig_dir / "fig6_defense_roc.png"
        fig.savefig(out_p, dpi=200)
        plt.close(fig)
        saved_paths["spoof_defense_roc"] = str(out_p)

    return saved_paths


def _load_cached_stage_json(
    path: Path,
    label: str,
    fallback_path: Path | None = None,
) -> dict | None:
    """Load an already-completed benchmark sub-stage JSON file when resuming."""
    for candidate in (path, fallback_path):
        if candidate is None or not candidate.is_file():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            print(f"Resumed {label} results from {candidate}")
            return data
        except Exception:
            continue
    return None


def run_forensics_benchmark(
    dataset_root: str = "data/faceforensics_c23",
    ubfc_root: str | None = None,
    model_path: str = "models/face_landmarker.task",
    ubfc_rgb_cache_dir: str | None = "cache/rgb_signals",
    roi_cache_dir: str = "cache/roi_signals",
    detector_results_path: str = "cache/detector_results.json",
    attack_results_path: str = "cache/attack_results.json",
    benchmark_cache_dir: str = "cache/benchmark",
    results_path: str = "cache/benchmark_results.json",
    figures_dir: str = "figures",
    detector_max_pairs: int | None = 80,
    corneal_max_pairs: int = 10,
    bitrate_max_clips: int | None = None,
    window_max_pairs: int | None = 40,
    bitrates_kbps: tuple[int, ...] = (4000, 2000, 1000, 500, 250),
    run_corneal: bool = True,
    run_bitrate: bool = True,
    run_window: bool = True,
    run_ubfc: bool = True,
    resume: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
    ffpp_dataset_root: str | Path | None = None,
    min_identity_components: int | None = None,
) -> dict:
    """Execute benchmark stages on DFD, optionally combined with FF++ c23.

    Combined runs require 20 usable components by default. Their intermediate
    results live below a corpus/baseline-specific directory to avoid resuming
    metrics fitted with the former DFD-only folds.
    """
    print("Running forensics benchmark suite...")
    minimum = min_identity_components if min_identity_components is not None else (20 if ffpp_dataset_root else 2)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise ValueError("min_identity_components must be an integer >= 2")

    detector_bundle = _fit_frozen_detector_folds(
        dataset_root=dataset_root,
        model_path=model_path,
        cache_dir=roi_cache_dir,
        max_pairs=detector_max_pairs,
        max_seconds=20.0,
        window_sec=10.0,
        step_sec=5.0,
        n_splits=5,
        target_height=720,
        seed=seed,
        ffpp_dataset_root=str(ffpp_dataset_root) if ffpp_dataset_root is not None else None,
    )

    usable_meta = [detector_bundle["video_meta"][video["video_id"]] for video in detector_bundle["clean_video_predictions"]]
    components, _ = _find_connected_components([_extract_pair_fields(meta, i) for i, meta in enumerate(usable_meta)])
    if len(components) < minimum:
        raise RuntimeError(
            f"Only {len(components)} usable identity components remain; this run requires {minimum}. "
            "Supply more independent matched clips or explicitly lower min_identity_components for a diagnostic run."
        )
    bench_root = Path(benchmark_cache_dir)
    if ffpp_dataset_root:
        bench_root /= Path("dfd_ffpp") / detector_bundle["baseline_signature"][:16]
    bench_root.mkdir(parents=True, exist_ok=True)

    bootstraps = compute_saved_milestone_bootstraps(
        detector_bundle=detector_bundle,
        attack_results_path=attack_results_path,
        n_boot=n_boot,
        seed=seed,
    )

    corneal_path = bench_root / "corneal_results.json"
    corneal_summary = {}
    if run_corneal:
        cached_corneal = (
            _load_cached_stage_json(
                corneal_path,
                "Corneal Study",
                fallback_path=bench_root / "m4_corneal_results.json",
            )
            if resume
            else None
        )
        corneal_summary = (
            cached_corneal
            if cached_corneal is not None
            else run_corneal_study(
                dataset_root=dataset_root,
                model_path=model_path,
                results_path=str(corneal_path),
                max_pairs=corneal_max_pairs,
                n_boot=n_boot,
                seed=seed,
                ffpp_dataset_root=ffpp_dataset_root,
            )
        )

    bitrate_summary = {}
    if run_bitrate:
        sweep_clips = [detector_bundle["video_meta"][v["video_id"]] for v in detector_bundle["clean_video_predictions"]]
        if bitrate_max_clips is not None:
            sweep_clips = sweep_clips[:bitrate_max_clips]
        bitrate_path = bench_root / "bitrate_results.json"
        if resume and not bitrate_path.is_file() and (bench_root / "m4_bitrate_results.json").is_file():
            bitrate_path = bench_root / "m4_bitrate_results.json"
        print(f"Running H.264 bitrate sweep on {len(sweep_clips)} matched clips...")
        bitrate_summary = run_bitrate_sweep(
            sweep_clips,
            bitrates_kbps=bitrates_kbps,
            model_path=model_path,
            fold_models=detector_bundle["fold_models"],
            video_to_fold=detector_bundle["video_to_fold"],
            landmark_cache_dir=str(bench_root / "landmarks"),
            roi_cache_dir=None,
            results_path=str(bitrate_path),
            max_seconds=20.0,
            window_sec=10.0,
            step_sec=5.0,
            target_height=720,
            preset="ultrafast",
            n_boot=n_boot,
            seed=seed,
            resume=resume,
        )

    window_path = bench_root / "window_results.json"
    window_summary = {}
    if run_window:
        cached_window = (
            _load_cached_stage_json(
                window_path,
                "Window Duration Sweep",
                fallback_path=bench_root / "m4_window_results.json",
            )
            if resume
            else None
        )
        window_summary = (
            cached_window
            if cached_window is not None
            else run_window_duration_sweep(
                dataset_root=dataset_root,
                model_path=model_path,
                cache_dir=str(bench_root / "roi_signals_35s"),
                results_path=str(window_path),
                window_durations=(10.0, 30.0),
                max_pairs=window_max_pairs,
                max_seconds=35.0,
                n_boot=n_boot,
                seed=seed,
                ffpp_dataset_root=ffpp_dataset_root,
            )
        )

    ubfc_path = bench_root / "ubfc_results.json"
    ubfc_summary = {}
    if run_ubfc and ubfc_root is not None:
        cached_ubfc = (
            _load_cached_stage_json(
                ubfc_path,
                "UBFC",
                fallback_path=bench_root / "m4_ubfc_results.json",
            )
            if resume
            else None
        )
        ubfc_summary = (
            cached_ubfc
            if cached_ubfc is not None
            else evaluate_ubfc_dataset(
                ubfc_root=ubfc_root,
                model_path=model_path,
                cache_dir=str(bench_root / "ubfc_signals"),
                rgb_cache_dir=ubfc_rgb_cache_dir,
                results_path=str(ubfc_path),
                window_durations=(10.0, 15.0, 30.0),
                n_boot=n_boot,
                seed=seed,
            )
        )

    detector_saved = None
    detector_file = Path(detector_results_path)
    if detector_file.is_file() and not ffpp_dataset_root:
        detector_saved = json.loads(detector_file.read_text(encoding="utf-8"))

    summary = {
        "detector_baseline": {
            key: detector_bundle[key] for key in (
                "baseline_signature", "clean_video_predictions", "video_meta",
                "video_to_fold", "subset_stats", "skipped_videos",
            ) if key in detector_bundle
        },
        "bootstraps": bootstraps,
        "corneal_study": corneal_summary,
        "bitrate_sweep": bitrate_summary,
        "window_sweep": window_summary,
        "ubfc": ubfc_summary,
    }
    figures = generate_benchmark_plots(
        summary, figures_dir=figures_dir, detector_results=detector_saved
    )
    summary["figures"] = figures

    _atomic_write_json(Path(results_path), summary)
    print(f"Saved forensics benchmark results to {results_path}")
    return summary


if __name__ == "__main__":
    run_forensics_benchmark()
