"""Spoof-aware RGB features and evaluation, isolated from the published M2 model.

The perimeter control trace and its cache are deliberately separate from the
versioned M2 ROI cache. The original 51-feature model and cache schemas remain
unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy import signal
from sklearn.metrics import roc_auc_score, roc_curve

from deepfake_detector import (
    CARDIAC_BAND_HZ,
    DETECTOR_FEATURE_NAMES,
    ROI_NAMES,
    _aggregate_video_predictions,
    _build_classifier_pipeline,
    _build_window_starts,
    _clean_roi_window_rgb,
    _compute_single_window_feature_rows,
    _complete_matched_video_ids,
    _find_connected_components,
    get_multi_roi_video_signals,
    roi_cache_dir_for_clip,
    split_by_connected_identities,
)
from rppg_core import (
    calculate_timestamp,
    create_face_landmarker,
    ensure_face_landmarker_model,
    face_oval_indices,
    get_landmark_points,
    smooth_landmark_coordinates,
)


SPOOF_DEFENSE_CACHE_VERSION = 1
SPOOF_FEATURE_ARTIFACT_VERSION = 1
ATTACK_VARIANTS = ("variant_a", "variant_b", "variant_c", "variant_d")
SPOOF_DEFENSE_FEATURE_NAMES = (
    "skin_perimeter_log_cardiac_power_ratio",
    "skin_perimeter_cardiac_coherence",
    "hb_residual_forehead",
    "hb_residual_left_cheek",
    "hb_residual_right_cheek",
    "hb_residual_mean",
    "harmonic_log_ratio_forehead",
    "harmonic_log_ratio_left_cheek",
    "harmonic_log_ratio_right_cheek",
    "harmonic_log_ratio_mean",
)


def _control_cache_path(
    video_path: str | Path,
    model_path: str | Path,
    cache_dir: str | Path,
    max_seconds: float | None,
    target_height: int | None,
) -> Path:
    video = Path(video_path)
    model = Path(model_path)
    stat = video.stat()
    model_stat = model.stat()
    key = (
        f"{video.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{model.resolve()}|{model_stat.st_size}|{model_stat.st_mtime_ns}|"
        f"{max_seconds}|{target_height}|v{SPOOF_DEFENSE_CACHE_VERSION}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    return Path(cache_dir) / f"{video.stem}_{digest}.npz"


def create_perimeter_control_mask(coords: np.ndarray, width: int, height: int) -> np.ndarray:
    """Select hair/background beside the upper face, excluding the oval and neck.

    This is a geometric control region, not a semantic skin segmentation mask.
    Pose, ears or another person can still contaminate it; require valid pixels
    and evaluate its usefulness on held-out clips.
    """
    points = get_landmark_points(coords, face_oval_indices, width, height)
    oval = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(oval, [points.astype(np.int32)], 255)
    band = max(3, int(round(0.08 * max(1.0, float(np.ptp(points[:, 0]))))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    mask = (cv2.dilate(oval, kernel) > 0) & (oval == 0)
    neck_cutoff = int(np.clip(np.min(points[:, 1]) + 0.6 * np.ptp(points[:, 1]), 0, height))
    mask[neck_cutoff:, :] = False
    return mask


def extract_perimeter_rgb_signals(
    video_path: str | Path,
    model_path: str | Path,
    *,
    max_seconds: float | None = 20.0,
    target_height: int | None = 720,
) -> dict:
    """Extract an adjacent non-skin face-perimeter RGB control trace per frame."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video for perimeter trace: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid video FPS for perimeter trace: {fps}")

    max_frames = (
        max(1, int(round(max_seconds * fps)))
        if max_seconds is not None and max_seconds > 0
        else None
    )
    landmarker = None
    perimeter = []
    previous_coords = None
    last_timestamp = -1
    frame_index = 0
    nan_rgb = np.full(3, np.nan, dtype=np.float64)
    try:
        landmarker = create_face_landmarker(
            model_path, auto_download=True, min_detection_confidence=0.35
        )
        while max_frames is None or frame_index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index > 0 and frame_index % 500 == 0:
                try:
                    landmarker.close()
                finally:
                    landmarker = None
                landmarker = create_face_landmarker(
                    model_path, auto_download=True, min_detection_confidence=0.35
                )
            if target_height is not None and frame.shape[0] > target_height:
                scale = target_height / float(frame.shape[0])
                width = max(1, int(round(frame.shape[1] * scale)))
                frame = cv2.resize(frame, (width, target_height), interpolation=cv2.INTER_AREA)

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp = max(calculate_timestamp(frame_index, fps), last_timestamp + 1)
            last_timestamp = timestamp
            frame_index += 1
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
            )
            if not result.face_landmarks:
                previous_coords = None
                perimeter.append(nan_rgb.copy())
                continue

            landmarks = result.face_landmarks[0]
            coords = smooth_landmark_coordinates(landmarks, previous_coords, smoothing_factor=0.7)
            previous_coords = coords
            height, width = rgb.shape[:2]
            control_pixels = rgb[create_perimeter_control_mask(coords, width, height)]
            perimeter.append(
                np.mean(control_pixels, axis=0).astype(np.float64)
                if len(control_pixels) >= 24 else nan_rgb.copy()
            )
    finally:
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cap.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames processed for perimeter trace: {video_path}")
    return {
        "perimeter": np.asarray(perimeter, dtype=np.float64),
        "fps": fps,
        "num_frames": frame_index,
    }


def get_video_perimeter_rgb_signals(
    video_path: str | Path,
    model_path: str | Path,
    *,
    cache_dir: str | Path = "cache/spoof_defense/perimeter",
    max_seconds: float | None = 20.0,
    target_height: int | None = 720,
) -> dict:
    """Load or create an independently versioned perimeter-control cache."""
    video = Path(video_path)
    model = ensure_face_landmarker_model(model_path, auto_download=True)
    cache_path = _control_cache_path(video, model, cache_dir, max_seconds, target_height)
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            perimeter = np.asarray(cache["perimeter"], dtype=np.float64)
            fps = float(cache["fps"].item())
            count = int(cache["num_frames"].item())
            if (
                int(cache["cache_version"].item()) == SPOOF_DEFENSE_CACHE_VERSION
                and int(cache["video_size"].item()) == video.stat().st_size
                and perimeter.shape == (count, 3) and count > 0
                and np.isfinite(fps) and fps > 0 and not np.any(np.isinf(perimeter))
            ):
                return {
                    "perimeter": perimeter.copy(),
                    "fps": fps,
                    "num_frames": count,
                    "from_cache": True,
                }
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass

    extracted = extract_perimeter_rgb_signals(
        video, model, max_seconds=max_seconds, target_height=target_height
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.stem + ".tmp.npz")
    try:
        np.savez(
            temporary,
            cache_version=SPOOF_DEFENSE_CACHE_VERSION,
            video_size=video.stat().st_size,
            perimeter=extracted["perimeter"],
            fps=extracted["fps"],
            num_frames=extracted["num_frames"],
        )
        temporary.replace(cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    extracted["from_cache"] = False
    return extracted


def _hb_vector_residual(rgb: np.ndarray) -> float:
    centered = signal.detrend(rgb, axis=0, type="linear")
    vector = np.asarray((0.3, 1.0, 0.3), dtype=np.float64)
    projection = (centered @ vector / float(vector @ vector))[:, None] * vector[None, :]
    total_power = float(np.sum(centered * centered))
    if total_power <= 1e-12:
        return 1.0
    residual = centered - projection
    return float(np.clip(np.sum(residual * residual) / total_power, 0.0, 1.0))


def _filtered_rgb_variation(rgb: np.ndarray, fps: float, high_hz: float) -> np.ndarray:
    """Retain absolute RGB channel directions through a common linear filter."""
    sos = signal.butter(4, (CARDIAC_BAND_HZ[0], high_hz), fs=fps, btype="bandpass", output="sos")
    centered = signal.detrend(rgb, axis=0, type="linear")
    return signal.sosfiltfilt(sos, centered, axis=0)


def _cardiac_power(pulse: np.ndarray, fps: float) -> tuple[float, np.ndarray, np.ndarray]:
    freqs, psd = signal.welch(pulse, fs=fps, nperseg=min(len(pulse), max(32, int(4 * fps))))
    mask = (freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1])
    power = float(np.sum(psd[mask]) * (freqs[1] - freqs[0]))
    return power, freqs, psd


def _harmonic_log_ratio(pulse: np.ndarray, fps: float) -> float:
    _, freqs, psd = _cardiac_power(pulse, fps)
    cardiac = np.flatnonzero((freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1]))
    if len(cardiac) == 0:
        return 0.0
    if float(np.sum(psd[cardiac])) <= 1e-20:
        return 0.0
    fundamental_idx = int(cardiac[np.argmax(psd[cardiac])])
    fundamental_hz = float(freqs[fundamental_idx])
    harmonic_hz = 2.0 * fundamental_hz
    if harmonic_hz >= 0.45 * fps:
        return 0.0
    harmonic_idx = int(np.argmin(np.abs(freqs - harmonic_hz)))
    return float(np.log10((float(psd[harmonic_idx]) + 1e-12) / (float(psd[fundamental_idx]) + 1e-12)))


def _spoof_features_for_window(cleaned: dict[str, np.ndarray], fps: float) -> np.ndarray:
    # Fractional green variation preserves relative energy. CHROM normalization
    # would discard the amplitude contrast between skin and background.
    # Keep the broadband pulse to retain 2*f0 when f0 exceeds 1.5 Hz.
    broadband = {
        name: _filtered_rgb_variation(cleaned[name], fps, min(6.5, 0.45 * fps))
        for name in (*ROI_NAMES, "perimeter")
    }
    pulses = {
        name: broadband[name][:, 1] / float(np.mean(cleaned[name][:, 1]))
        for name in broadband
    }
    skin_pulse = np.mean([pulses[name] for name in ROI_NAMES], axis=0)
    skin_power = float(np.mean([_cardiac_power(pulses[name], fps)[0] for name in ROI_NAMES]))
    control_power, _, _ = _cardiac_power(pulses["perimeter"], fps)
    log_power_ratio = float(np.log10((skin_power + 1e-12) / (control_power + 1e-12)))
    skin_control_coherence = 0.0
    if np.std(skin_pulse) > 1e-12 and np.std(pulses["perimeter"]) > 1e-12:
        freqs, coherence = signal.coherence(
            skin_pulse, pulses["perimeter"], fs=fps,
            nperseg=min(len(skin_pulse) // 2, max(32, int(4 * fps))),
        )
        cardiac_mask = (freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1])
        skin_control_coherence = float(np.mean(coherence[cardiac_mask]))
    hb_residuals = [
        _hb_vector_residual(_filtered_rgb_variation(cleaned[name], fps, CARDIAC_BAND_HZ[1]))
        for name in ROI_NAMES
    ]
    harmonic_ratios = [_harmonic_log_ratio(pulses[name], fps) for name in ROI_NAMES]
    values = (
        [log_power_ratio, skin_control_coherence]
        + hb_residuals + [float(np.mean(hb_residuals))]
        + harmonic_ratios + [float(np.mean(harmonic_ratios))]
    )
    return np.asarray(values, dtype=np.float64)


def extract_spoof_aware_video_features(
    roi_signals: dict,
    perimeter_rgb: np.ndarray,
    *,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    min_valid_fraction: float = 0.65,
    perimeter_fps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned M2-51 and auxiliary spoof-defense feature windows."""
    fps = float(roi_signals["fps"])
    if not np.isfinite(fps) or fps <= 7.0:
        raise ValueError(f"Unsupported sampling rate for spoof-defense features: {fps}")
    if not np.isfinite(window_sec) or window_sec <= 0 or not np.isfinite(step_sec) or step_sec <= 0:
        raise ValueError("window_sec and step_sec must be positive and finite")
    if not np.isfinite(min_valid_fraction) or not 0.0 < min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must lie in (0, 1]")
    if perimeter_fps is not None and (
        not np.isfinite(perimeter_fps)
        or not np.isclose(float(perimeter_fps), fps, rtol=0.0, atol=1e-6)
    ):
        raise ValueError("Perimeter and skin traces must use the same frame rate")
    control = np.asarray(perimeter_rgb, dtype=np.float64)
    if control.ndim != 2 or control.shape[1] != 3:
        raise ValueError("perimeter_rgb must have shape (frames, 3)")
    lengths = {len(roi_signals[name]) for name in ROI_NAMES} | {len(control)}
    if len(lengths) != 1:
        raise ValueError("Perimeter and skin traces must align frame-for-frame")
    count = len(control)
    min_clip_frames = max(64, int(round(4.0 * fps)))
    if count < min_clip_frames:
        return np.empty((0, len(DETECTOR_FEATURE_NAMES))), np.empty((0, len(SPOOF_DEFENSE_FEATURE_NAMES)))
    win_samples = max(int(round(window_sec * fps)), int(round(6.0 * fps)))
    step_samples = max(1, int(round(step_sec * fps)))
    def scan(starts, win_len):
        base_rows, defense_rows = [], []
        for start in starts:
            end = start + win_len
            cleaned = {}
            for name in (*ROI_NAMES, "perimeter"):
                raw = control[start:end] if name == "perimeter" else roi_signals[name][start:end]
                item = _clean_roi_window_rgb(raw, min_valid_fraction=min_valid_fraction)
                if item is None:
                    cleaned = {}
                    break
                cleaned[name] = item
            if not cleaned:
                continue
            base = _compute_single_window_feature_rows(
                {name: cleaned[name] for name in ROI_NAMES}, fps
            )
            if base is None:
                continue
            extra = _spoof_features_for_window(cleaned, fps)
            if np.all(np.isfinite(extra)):
                base_rows.append(np.concatenate(base))
                defense_rows.append(extra)
        return base_rows, defense_rows

    base_rows, defense_rows = scan(*_build_window_starts(count, win_samples, step_samples))
    if not base_rows:
        fallback_len = min(count, max(min_clip_frames, int(round(6.0 * fps))))
        base_rows, defense_rows = scan(*_build_window_starts(count, fallback_len, int(round(fps))))

    if not base_rows:
        return np.empty((0, len(DETECTOR_FEATURE_NAMES))), np.empty((0, len(SPOOF_DEFENSE_FEATURE_NAMES)))
    return np.vstack(base_rows), np.vstack(defense_rows)


def _file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _feature_artifact_provenance(
    video_id: str, variant: str, baseline_signature: str, model_path: str | Path,
    max_seconds: float | None, window_sec: float, step_sec: float, target_height: int | None,
) -> dict:
    return {
        "artifact_version": SPOOF_FEATURE_ARTIFACT_VERSION,
        "video_id": video_id, "variant": variant,
        "baseline_signature": baseline_signature,
        "model_sha256": _file_sha256(model_path),
        "max_seconds": max_seconds, "window_sec": window_sec,
        "step_sec": step_sec, "target_height": target_height,
        "baseline_feature_names": list(DETECTOR_FEATURE_NAMES),
        "spoof_feature_names": list(SPOOF_DEFENSE_FEATURE_NAMES),
    }


def save_attack_spoof_features(
    video_id: str,
    variant: str,
    video_path: str | Path,
    *,
    baseline_signature: str,
    model_path: str | Path = "models/face_landmarker.task",
    output_dir: str | Path = "cache/spoof_defense/attack_features",
    roi_cache_dir: str | Path = "cache/spoof_defense/attack_rois",
    perimeter_cache_dir: str | Path = "cache/spoof_defense/attack_perimeter",
    max_seconds: float | None = 20.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    target_height: int | None = 720,
) -> dict[str, str]:
    """Save aligned 51+10 feature windows before an attack video is purged.

    Used by ``run_pulse_attack(defense_features_dir=...)``. This separate artifact
    binds the features to the original clean folds, extraction config, model,
    attack identity and FFV1 content without changing any Drive cache schema.
    """
    if variant not in ATTACK_VARIANTS or not baseline_signature:
        raise ValueError("A known variant and frozen baseline signature are required")
    video = Path(video_path)
    model = ensure_face_landmarker_model(model_path, auto_download=True)
    rois = get_multi_roi_video_signals(
        video, model, cache_dir=Path(roi_cache_dir) / variant,
        max_seconds=max_seconds, target_height=target_height,
    )
    control = get_video_perimeter_rgb_signals(
        video, model, cache_dir=Path(perimeter_cache_dir) / variant,
        max_seconds=max_seconds, target_height=target_height,
    )
    base, extra = extract_spoof_aware_video_features(
        rois, control["perimeter"], window_sec=window_sec,
        step_sec=step_sec, perimeter_fps=control["fps"],
    )
    if len(base) == 0:
        raise RuntimeError("no valid aligned skin/perimeter windows")
    provenance = _feature_artifact_provenance(
        video_id, variant, baseline_signature, model,
        max_seconds, window_sec, step_sec, target_height,
    )
    provenance.update(source_sha256=_file_sha256(video), source_bytes=video.stat().st_size)
    encoded = json.dumps(provenance, sort_keys=True)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]
    destination = Path(output_dir) / variant / f"{video.stem}_{digest}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.npz")
    try:
        np.savez_compressed(temporary, provenance=encoded, baseline=base, spoof=extra)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"spoof_features": str(destination.resolve())}


def _load_attack_spoof_features(
    path: str | Path, expected: dict, video_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as artifact:
        provenance = json.loads(str(artifact["provenance"].item()))
        if any(provenance.get(key) != value for key, value in expected.items()):
            raise ValueError("Spoof feature artifact provenance differs from this evaluation")
        if not provenance.get("source_sha256") or provenance.get("source_bytes", 0) <= 0:
            raise ValueError("Spoof feature artifact has no source fingerprint")
        if video_path and Path(video_path).is_file() and (
            Path(video_path).stat().st_size != provenance["source_bytes"]
            or _file_sha256(video_path) != provenance["source_sha256"]
        ):
            raise ValueError("Retained attack content differs from the feature artifact")
        base, extra = artifact["baseline"].copy(), artifact["spoof"].copy()
    if (
        base.ndim != 2 or base.shape[1] != len(DETECTOR_FEATURE_NAMES)
        or extra.shape != (len(base), len(SPOOF_DEFENSE_FEATURE_NAMES))
        or len(base) == 0 or not np.all(np.isfinite(base)) or not np.all(np.isfinite(extra))
    ):
        raise ValueError("Invalid aligned spoof feature artifact arrays")
    return base, extra


def _roc_record(labels: np.ndarray, scores: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "fpr": fpr.astype(float).tolist(),
        "tpr": tpr.astype(float).tolist(),
        "thresholds": [float(value) if np.isfinite(value) else None for value in thresholds],
        "num_videos": int(len(labels)),
    }


def compute_spoof_defense_bootstraps(
    result: dict,
    video_meta: dict[str, dict],
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap paired 61-minus-51 AUC gains over whole identity components.

    Each draw uses the same videos for both models. Attack scenarios replace
    only the supplied fake scores and retain the other clean OOF predictions.
    Models remain fixed; these intervals describe uncertainty in this evaluated
    cohort, not the variability of refitting models on new training samples.
    """
    from forensics_benchmark import bootstrap_subject_metric

    model_names = ("baseline", "spoof_aware")
    clean = {}
    for model in model_names:
        rows = result["clean"][model]["predictions"]
        clean[model] = {row["video_id"]: row for row in rows}
        if len(clean[model]) != len(rows):
            raise ValueError("Clean predictions contain duplicate video IDs")
    video_ids = sorted(clean["baseline"])
    if not video_ids or set(video_ids) != set(clean["spoof_aware"]):
        raise ValueError("Both models must use the same non-empty clean cohort")
    if set(video_ids) - set(video_meta):
        raise ValueError("video_meta must include every evaluated clean video")
    labels = np.asarray([video_meta[vid]["label"] for vid in video_ids])
    if set(labels) != {0, 1}:
        raise ValueError("The clean cohort must contain both binary classes")
    for model in model_names:
        if any(clean[model][vid]["true_label"] != video_meta[vid]["label"] for vid in video_ids):
            raise ValueError("Clean prediction labels differ from video_meta")

    components, component_ids = _find_connected_components([
        (str(video_meta[vid]["source_id"]), str(video_meta[vid]["target_id"]), int(label))
        for vid, label in zip(video_ids, labels)
    ])
    scenarios = {"clean": clean}
    for variant, curves in result.get("attacked", {}).items():
        overrides = {}
        for model in model_names:
            rows = curves[model]["predictions"]
            overrides[model] = {row["video_id"]: row for row in rows}
            if len(overrides[model]) != len(rows):
                raise ValueError(f"{variant}: duplicate attacked video IDs")
        targets = set(overrides["baseline"])
        if targets != set(overrides["spoof_aware"]):
            raise ValueError(f"{variant}: models must use the same attacked cohort")
        if any(vid not in clean["baseline"] or video_meta[vid]["label"] != 1 for vid in targets):
            raise ValueError(f"{variant}: attacks must replace clean-cohort fakes")
        scenarios[variant] = {model: clean[model] | overrides[model] for model in model_names}

    intervals = {}
    for name, predictions in scenarios.items():
        paired = np.asarray([
            [label, predictions["baseline"][vid]["mean_prob"], predictions["spoof_aware"][vid]["mean_prob"]]
            for vid, label in zip(video_ids, labels)
        ], dtype=np.float64)
        if not np.all(np.isfinite(paired)) or np.any((paired[:, 1:] < 0) | (paired[:, 1:] > 1)):
            raise ValueError(f"{name}: model probabilities must be finite and in [0, 1]")

        def paired_auc_gain(items):
            sample = np.asarray(items, dtype=np.float64)
            if len(np.unique(sample[:, 0])) < 2:
                return None
            return float(
                roc_auc_score(sample[:, 0], sample[:, 2])
                - roc_auc_score(sample[:, 0], sample[:, 1])
            )

        intervals[name] = bootstrap_subject_metric(
            component_ids, paired, paired_auc_gain, n_boot=n_boot, ci=ci, seed=seed
        )
    return {
        "sampling_unit": "connected_identity_component",
        "num_components": len(components),
        "n_boot": n_boot, "seed": seed, "confidence": ci,
        "training_refitted_per_draw": False,
        "scenarios": intervals,
    }


def evaluate_spoof_aware_models(
    clean_features_by_video: dict[str, tuple[np.ndarray, np.ndarray]],
    video_meta: dict[str, dict],
    attacked_features_by_variant: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
    *,
    n_splits: int = 5,
    seed: int = 42,
    fold_by_video: dict[str, int] | None = None,
) -> dict:
    """Compare identity-disjoint M2-51 and M2+spoof features on clean/A-D inputs.

    Attack scores replace clean OOF scores only for supplied attacked true-positive
    fakes. Each feature set uses exactly the same training videos and fold
    assignments, and each attack is scored by a model that held its component out.
    """
    if not clean_features_by_video:
        raise ValueError("clean_features_by_video cannot be empty")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")
    attacked = attacked_features_by_variant or {}
    video_ids = sorted(clean_features_by_video)
    if set(video_ids) != set(video_meta):
        raise ValueError("video_meta must contain exactly the clean feature video IDs")
    for variant, features in attacked.items():
        if variant not in ATTACK_VARIANTS:
            raise ValueError(f"Unknown attack variant: {variant}")
        for vid in features:
            if vid not in video_meta or video_meta[vid]["label"] != 1:
                raise ValueError(f"Attacked input must be a clean-cohort fake: {vid}")

    rows_base, rows_spoof, labels, pair_rows, row_video_ids = [], [], [], [], []
    labels_by_video = {}
    for vid in video_ids:
        base, extra = (np.asarray(v, dtype=np.float64) for v in clean_features_by_video[vid])
        meta = video_meta[vid]
        label = int(meta["label"])
        if label not in (0, 1):
            raise ValueError(f"{vid}: label must be binary")
        if base.ndim != 2 or base.shape[1] != len(DETECTOR_FEATURE_NAMES):
            raise ValueError(f"{vid}: baseline features must have {len(DETECTOR_FEATURE_NAMES)} columns")
        if extra.shape != (len(base), len(SPOOF_DEFENSE_FEATURE_NAMES)):
            raise ValueError(f"{vid}: spoof features must align with baseline windows")
        if len(base) == 0 or not np.all(np.isfinite(base)) or not np.all(np.isfinite(extra)):
            raise ValueError(f"{vid}: feature windows must be non-empty and finite")
        labels_by_video[vid] = label
        rows_base.append(base)
        rows_spoof.append(np.hstack((base, extra)))
        labels.extend([label] * len(base))
        row_video_ids.extend([vid] * len(base))
        pair_rows.extend([{
            "source_id": str(meta["source_id"]),
            "target_id": str(meta["target_id"]),
            "label": label,
        }] * len(base))
    X_base, X_spoof = np.vstack(rows_base), np.vstack(rows_spoof)
    y = np.asarray(labels, dtype=np.int64)
    if fold_by_video is None:
        folds = split_by_connected_identities(pair_rows, n_splits=n_splits, seed=seed)
        resolved_video_folds = {}
        for fold_idx, (_, test_idx) in enumerate(folds):
            for idx in test_idx:
                vid = row_video_ids[idx]
                previous = resolved_video_folds.setdefault(vid, fold_idx)
                if previous != fold_idx:
                    raise ValueError(f"Video windows assigned to multiple folds: {vid}")
    else:
        if set(video_ids) - set(fold_by_video):
            raise ValueError("fold_by_video must include every clean feature video")
        if any(
            isinstance(fold_by_video[vid], (bool, np.bool_))
            or not isinstance(fold_by_video[vid], (int, np.integer))
            for vid in video_ids
        ):
            raise ValueError("fold_by_video values must be integer fold indices")
        resolved_video_folds = {vid: int(fold_by_video[vid]) for vid in video_ids}
        if any(fold < 0 or fold >= n_splits for fold in resolved_video_folds.values()):
            raise ValueError("fold_by_video contains an out-of-range fold index")
        _, component_ids = _find_connected_components([
            (str(video_meta[vid]["source_id"]), str(video_meta[vid]["target_id"]), int(video_meta[vid]["label"]))
            for vid in video_ids
        ])
        component_to_fold = {}
        for idx, component_id in enumerate(component_ids):
            fold = resolved_video_folds[video_ids[idx]]
            previous = component_to_fold.setdefault(int(component_id), fold)
            if previous != fold:
                raise ValueError("fold_by_video leaks a connected identity component across folds")
        folds = []
        row_folds = np.asarray([resolved_video_folds[vid] for vid in row_video_ids])
        for fold_idx in range(n_splits):
            test_idx = np.flatnonzero(row_folds == fold_idx)
            train_idx = np.flatnonzero(row_folds != fold_idx)
            if len(train_idx) == 0:
                raise ValueError(f"fold_by_video leaves no training rows for fold {fold_idx}")
            folds.append((train_idx, test_idx))
    base_clean_prob = np.full(len(y), np.nan)
    spoof_clean_prob = np.full(len(y), np.nan)
    attack_prob = {
        variant: {"baseline": {}, "spoof_aware": {}}
        for variant in attacked
    }

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if len(np.unique(y[train_idx])) < 2:
            raise ValueError(f"Spoof-aware training fold {fold_idx} contains only one class")
        base_model = _build_classifier_pipeline(
            "logreg", seed=seed + fold_idx, y_train=y[train_idx]
        ).fit(X_base[train_idx], y[train_idx])
        spoof_model = _build_classifier_pipeline("logreg", seed=seed + fold_idx, y_train=y[train_idx])
        spoof_model.fit(X_spoof[train_idx], y[train_idx])
        if len(test_idx):
            base_clean_prob[test_idx] = base_model.predict_proba(X_base[test_idx])[:, 1]
            spoof_clean_prob[test_idx] = spoof_model.predict_proba(X_spoof[test_idx])[:, 1]
        test_vids = {
            vid for vid, assigned_fold in resolved_video_folds.items()
            if assigned_fold == fold_idx
        }

        for variant, feature_map in attacked.items():
            for vid in sorted(test_vids & set(feature_map)):
                if vid not in labels_by_video or labels_by_video[vid] != 1:
                    raise ValueError(f"Attacked input must be a clean-cohort fake: {vid}")
                atk_base, atk_extra = (np.asarray(v, dtype=np.float64) for v in feature_map[vid])
                if atk_base.ndim != 2 or atk_base.shape[1] != len(DETECTOR_FEATURE_NAMES):
                    raise ValueError(f"{variant}/{vid}: invalid baseline feature matrix")
                if atk_extra.shape != (len(atk_base), len(SPOOF_DEFENSE_FEATURE_NAMES)):
                    raise ValueError(f"{variant}/{vid}: spoof features must align with baseline windows")
                if len(atk_base) == 0 or not np.all(np.isfinite(atk_base)) or not np.all(np.isfinite(atk_extra)):
                    raise ValueError(f"{variant}/{vid}: attacked features must be finite and non-empty")
                for model_name, model, inputs in (
                    ("baseline", base_model, atk_base),
                    ("spoof_aware", spoof_model, np.hstack((atk_base, atk_extra))),
                ):
                    probs = model.predict_proba(inputs)[:, 1]
                    attack_prob[variant][model_name][vid] = _aggregate_video_predictions(
                        [vid] * len(probs), np.ones(len(probs), dtype=np.int64),
                        probs, (probs >= 0.5).astype(np.int64),
                    )[0]

    if np.any(~np.isfinite(base_clean_prob)) or np.any(~np.isfinite(spoof_clean_prob)):
        raise RuntimeError("Identity-disjoint clean predictions did not cover every window")
    clean_predictions = {
        "baseline": _aggregate_video_predictions(
            row_video_ids, y, base_clean_prob, (base_clean_prob >= 0.5).astype(np.int64)
        ),
        "spoof_aware": _aggregate_video_predictions(
            row_video_ids, y, spoof_clean_prob, (spoof_clean_prob >= 0.5).astype(np.int64)
        ),
    }
    truth = np.asarray([labels_by_video[v] for v in video_ids], dtype=np.int64)
    clean_maps = {model: {row["video_id"]: row for row in rows} for model, rows in clean_predictions.items()}
    clean_scores = {
        model: np.asarray([clean_maps[model][vid]["mean_prob"] for vid in video_ids])
        for model in ("baseline", "spoof_aware")
    }
    clean_curves = {model: _roc_record(truth, scores) for model, scores in clean_scores.items()}
    for model, record in clean_curves.items():
        preds = np.asarray([clean_maps[model][vid]["pred_label"] for vid in video_ids])
        record["accuracy"] = float(np.mean(preds == truth))
        record["false_positive_rate"] = float(np.mean(preds[truth == 0] == 1))
        record["predictions"] = clean_predictions[model]
    attack_curves = {}
    video_index = {vid: idx for idx, vid in enumerate(video_ids)}
    for variant, models in attack_prob.items():
        if not models["baseline"]:
            continue
        attack_curves[variant] = {}
        for model_name, predictions in models.items():
            scenario_scores = clean_scores[model_name].copy()
            attacked_indices = []
            for vid, prediction in predictions.items():
                scenario_scores[video_index[vid]] = prediction["mean_prob"]
                attacked_indices.append(video_index[vid])
            record = _roc_record(truth, scenario_scores)
            record["num_attacked"] = len(attacked_indices)
            record["auc_drop"] = float(clean_curves[model_name]["roc_auc"] - record["roc_auc"])
            record["targeted_fake_acceptance_rate"] = float(np.mean([
                prediction["pred_label"] == 0 for prediction in predictions.values()
            ]))
            record["predictions"] = list(predictions.values())
            attack_curves[variant][model_name] = record

    component_list, _ = _find_connected_components([
        (str(meta["source_id"]), str(meta["target_id"]), int(meta["label"]))
        for meta in video_meta.values()
    ])
    return {
        "feature_names": list(DETECTOR_FEATURE_NAMES + SPOOF_DEFENSE_FEATURE_NAMES),
        "num_clean_videos": len(video_ids),
        "num_identity_components": len(component_list),
        "evaluation_mode": "frozen_identity_disjoint_oof",
        "training_data": "clean_only",
        "video_to_fold": resolved_video_folds,
        "pending_variants": [variant for variant in ATTACK_VARIANTS if variant not in attack_curves],
        "clean": clean_curves,
        "attacked": attack_curves,
    }


def run_spoof_aware_benchmark(
    dataset_root: str | Path,
    *,
    model_path: str | Path = "models/face_landmarker.task",
    roi_cache_dir: str | Path = "cache/roi_signals",
    perimeter_cache_dir: str | Path = "cache/spoof_defense/perimeter",
    attack_roi_cache_dir: str | Path = "cache/spoof_defense/attack_rois",
    attack_perimeter_cache_dir: str | Path = "cache/spoof_defense/attack_perimeter",
    attack_results_path: str | Path = "cache/attack_results.json",
    results_path: str | Path = "cache/spoof_defense_results.json",
    figures_dir: str | Path = "figures",
    max_pairs: int | None = 80,
    max_seconds: float | None = 20.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    target_height: int | None = 720,
    n_splits: int = 5,
    seed: int = 42,
    ffpp_dataset_root: str | Path | None = None,
    n_boot: int = 1000,
    ci: float = 0.95,
) -> dict:
    """Run clean and saved A-D attacked comparisons using held-out identity folds.

    Retain attack videos or persist aligned features with
    ``save_attack_spoof_features`` before video cleanup. Missing artifacts are
    recorded as skips and never replaced with synthetic metrics.
    """
    from pulse_attacker import _atomic_write_json, _fit_frozen_detector_folds
    from forensics_benchmark import generate_benchmark_plots

    bundle = _fit_frozen_detector_folds(
        dataset_root=str(dataset_root), model_path=str(model_path),
        cache_dir=str(roi_cache_dir), max_pairs=max_pairs, max_seconds=max_seconds,
        window_sec=window_sec, step_sec=step_sec, n_splits=n_splits,
        target_height=target_height, seed=seed,
        ffpp_dataset_root=str(ffpp_dataset_root) if ffpp_dataset_root is not None else None,
    )
    clean_predictions = {row["video_id"]: row for row in bundle["clean_video_predictions"]}
    attack_file = Path(attack_results_path)
    attack_payload = {}
    if attack_file.is_file():
        attack_payload = json.loads(attack_file.read_text(encoding="utf-8"))
        if attack_payload.get("baseline_signature") != bundle["baseline_signature"]:
            raise ValueError("Saved attack artifacts do not match this clean identity-disjoint baseline")
        for variant, payload in attack_payload.get("variants", {}).items():
            if variant not in ATTACK_VARIANTS:
                raise ValueError(f"Unknown saved attack variant: {variant}")
            seen = set()
            for item in payload.get("clips", []):
                vid = item["video_id"]
                prediction = clean_predictions.get(vid)
                if vid in seen:
                    raise ValueError(f"Duplicate attacked video ID in {variant}: {vid}")
                seen.add(vid)
                if prediction is None or not prediction.get("is_true_positive_fake"):
                    raise ValueError(f"Saved attack is not a clean true-positive fake: {vid}")
                if not np.isclose(float(item.get("clean_prob", np.nan)), prediction["mean_prob"], rtol=0.0, atol=1e-8):
                    raise ValueError(f"Saved attack clean probability differs from baseline: {vid}")
    clean_ids = {row["video_id"] for row in bundle["clean_video_predictions"]}
    metadata = {vid: meta for vid, meta in bundle["video_meta"].items() if vid in clean_ids}
    clean_features: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    skipped = []
    for vid, clip in metadata.items():
        try:
            rois = get_multi_roi_video_signals(
                clip["video_path"], model_path,
                cache_dir=roi_cache_dir_for_clip(roi_cache_dir, clip),
                max_seconds=max_seconds, target_height=target_height,
            )
            perimeter = get_video_perimeter_rgb_signals(
                clip["video_path"], model_path, cache_dir=perimeter_cache_dir,
                max_seconds=max_seconds, target_height=target_height,
            )
            features = extract_spoof_aware_video_features(
                rois, perimeter["perimeter"], window_sec=window_sec,
                step_sec=step_sec, perimeter_fps=perimeter["fps"],
            )
            if len(features[0]) == 0:
                raise RuntimeError("no valid aligned skin/perimeter windows")
            clean_features[vid] = features
        except Exception as exc:
            skipped.append({"video_id": vid, "kind": "clean", "reason": str(exc)})

    selected = [clip for clip in metadata.values()]
    complete_ids = _complete_matched_video_ids(selected, clean_features)
    for vid in sorted(set(clean_features) - complete_ids):
        skipped.append({"video_id": vid, "kind": "clean", "reason": "matched partner has no valid skin/perimeter windows"})
    clean_features = {vid: value for vid, value in clean_features.items() if vid in complete_ids}
    metadata = {vid: value for vid, value in metadata.items() if vid in complete_ids}
    components, _ = _find_connected_components([
        (str(meta["source_id"]), str(meta["target_id"]), int(meta["label"]))
        for meta in metadata.values()
    ])
    if len(components) < 2:
        raise RuntimeError("Spoof-aware evaluation requires at least two usable identity components")
    effective_splits = len(bundle["fold_models"])
    represented_folds = {bundle["video_to_fold"][vid] for vid in metadata}
    if len(represented_folds) < 2:
        raise RuntimeError("Perimeter feature extraction left fewer than two baseline folds represented")
    if represented_folds != set(range(effective_splits)):
        raise RuntimeError("Perimeter feature extraction left an entire baseline fold without usable videos")

    attacked_features: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    feature_artifact_counts = {}
    for variant, result in attack_payload.get("variants", {}).items():
        variant_features = {}
        for item in result.get("clips", []):
            vid = str(item.get("video_id", ""))
            attacked_path = item.get("attacked_video_path")
            feature_path = item.get("auxiliary_artifacts", {}).get("spoof_features")
            if vid not in metadata:
                skipped.append({"video_id": vid, "variant": variant, "kind": "attack", "reason": "clean video or matched partner has no usable perimeter windows"})
                continue
            if feature_path:
                try:
                    expected = _feature_artifact_provenance(
                        vid, variant, bundle["baseline_signature"], model_path,
                        max_seconds, window_sec, step_sec, target_height,
                    )
                    variant_features[vid] = _load_attack_spoof_features(
                        feature_path, expected, attacked_path
                    )
                    feature_artifact_counts[variant] = feature_artifact_counts.get(variant, 0) + 1
                except Exception as exc:
                    skipped.append({"video_id": vid, "variant": variant, "kind": "attack", "reason": str(exc)})
                continue
            if not attacked_path or not Path(attacked_path).is_file():
                skipped.append({"video_id": vid, "variant": variant, "kind": "attack", "reason": "retained attacked video not found; rerun make attack with KEEP_SAMPLE_VIDEOS"})
                continue
            try:
                rois = get_multi_roi_video_signals(
                    attacked_path, model_path,
                    cache_dir=Path(attack_roi_cache_dir) / variant,
                    max_seconds=max_seconds, target_height=target_height,
                )
                perimeter = get_video_perimeter_rgb_signals(
                    attacked_path, model_path,
                    cache_dir=Path(attack_perimeter_cache_dir) / variant,
                    max_seconds=max_seconds, target_height=target_height,
                )
                features = extract_spoof_aware_video_features(
                    rois, perimeter["perimeter"], window_sec=window_sec,
                    step_sec=step_sec, perimeter_fps=perimeter["fps"],
                )
                if len(features[0]) == 0:
                    raise RuntimeError("no valid aligned skin/perimeter windows")
                variant_features[vid] = features
            except Exception as exc:
                skipped.append({"video_id": vid, "variant": variant, "kind": "attack", "reason": str(exc)})
        if variant_features:
            attacked_features[variant] = variant_features

    for variant in ATTACK_VARIANTS:
        payload = attack_payload.get("variants", {}).get(variant)
        if payload is None:
            skipped.append({"video_id": None, "variant": variant, "kind": "attack", "reason": "no saved attacks for this variant"})
        else:
            skipped.extend({**item, "variant": variant, "kind": "attack"} for item in payload.get("skipped", []))

    result = evaluate_spoof_aware_models(
        clean_features, metadata, attacked_features,
        n_splits=effective_splits, seed=seed,
        fold_by_video=bundle["video_to_fold"],
    )
    result["baseline_signature"] = bundle["baseline_signature"]
    result["baseline_comparison"] = "51 and 61 features refitted on identical usable windows; original attack fold membership retained"
    result["attack_modulation_mode"] = attack_payload.get("modulation_mode")
    result["attack_amplitude"] = attack_payload.get("amplitude")
    result["feature_artifact_counts"] = feature_artifact_counts
    result["config"] = {
        "max_pairs": max_pairs, "max_seconds": max_seconds,
        "window_sec": window_sec, "step_sec": step_sec,
        "target_height": target_height, "seed": seed,
        "n_splits": effective_splits,
        "n_boot": n_boot, "ci": ci,
    }
    result["attacked_video_counts"] = {
        variant: len(values) for variant, values in attacked_features.items()
    }
    result["skipped"] = skipped
    result["attack_results_path"] = str(attack_file)
    result["paired_auc_gain_bootstrap"] = compute_spoof_defense_bootstraps(
        result, metadata, n_boot=n_boot, ci=ci, seed=seed,
    )
    figures = generate_benchmark_plots(
        {"spoof_defense": result}, figures_dir=figures_dir
    )
    result["figure"] = figures.get("spoof_defense_roc")
    _atomic_write_json(Path(results_path), result)
    return result
