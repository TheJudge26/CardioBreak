"""Adversarial rPPG Pulse Injection Attacker.

Implements:
- 8-bit TPDF dithering to preserve sub-LSB physiological signals
- Escalating synthetic pulse generators:
  * Variant A: Rigid Sine (constant BPM)
  * Variant B: HRV-Modulated drift (continuous phase integration)
  * Variant C: Per-patch phase and amplitude jitter across facial skin ROIs
  * Variant D: HRV-modulated arterial waveform with a dicrotic harmonic notch
- Feathered facial skin alpha matte compositing (excluding eyes, eyebrows, mouth)
- Additive or intensity-scaled multiplicative pulse modulation
- Lossless FFV1 (rgb24) or PNG sequence export without H.264/yuv420p confounds
- Out-of-fold deepfake detector attack bypass evaluation and AUC collapse reporting
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Literal

import cv2
import imageio_ffmpeg
import numpy as np
from sklearn.metrics import roc_auc_score

from rppg_core import (
    _extract_roi_rgb_means,
    calculate_lower_cheek_boundary,
    calculate_timestamp,
    create_face_landmarker,
    create_forehead_roi_mask,
    create_left_cheek_roi_mask,
    create_right_cheek_roi_mask,
    estimate_bpm_fft,
    extract_chrom,
    eye_indices,
    face_oval_indices,
    interpolate_missing_rgb,
    forehead_boundaries,
    get_landmark_points,
    mouth_indices,
    smooth_landmark_coordinates,
)
from deepfake_detector import (
    _aggregate_video_predictions,
    _build_classifier_pipeline,
    _complete_matched_video_ids,
    build_matched_dfd_pairs,
    discover_dfd_dataset,
    discover_multicorpus_dataset,
    extract_video_window_features,
    get_multi_roi_cache_path,
    get_multi_roi_video_signals,
    load_multi_roi_cache,
    roi_cache_dir_for_clip,
    save_multi_roi_cache,
    split_by_connected_identities,
)


# Standard MediaPipe 468/478 contour loops for non-skin facial exclusions.
LEFT_EYE_CONTOUR = (
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
)
RIGHT_EYE_CONTOUR = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)
LEFT_EYEBROW_CONTOUR = (336, 296, 334, 293, 300, 276, 283, 282, 295, 285)
RIGHT_EYEBROW_CONTOUR = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
OUTER_LIPS_CONTOUR = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
)

DEFAULT_HEMOGLOBIN_WEIGHTS = (0.3, 1.0, 0.3)  # RGB optical absorption weighting
SKIN_ROI_PATCHES = ("forehead", "left_cheek", "right_cheek", "skin_rest")
ModulationMode = Literal["additive", "multiplicative"]


def validate_modulation_mode(mode: str) -> None:
    if mode not in ("additive", "multiplicative"):
        raise ValueError(f"Unsupported modulation_mode: {mode} (expected additive or multiplicative)")


def scale_pulse_delta(
    delta: np.ndarray,
    pixels: np.ndarray,
    modulation_mode: ModulationMode = "additive",
) -> np.ndarray:
    """Scale pulse deltas by per-channel intensity for approximately constant delta-I/I.

    Inputs must use the same channel order. The intensity gain is clamped to
    [0.4, 1.8] around the 8-bit reference 128; additive deltas pass through.
    Apply before dithering/clipping, using the unmodified source pixels.
    """
    validate_modulation_mode(modulation_mode)
    if modulation_mode == "additive":
        return delta
    return delta * np.clip(np.asarray(pixels, dtype=np.float64) / 128.0, 0.4, 1.8)


# ============================================================
# TPDF DITHERING & SYNTHETIC PULSE GENERATORS (VARIANTS A/B/C/D)
# ============================================================


def _validate_pulse_params(duration_sec: float, fs: float, bpm: float, amplitude: float):
    """Validate pulse waveform generation parameters."""
    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive and finite (got {duration_sec})")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be positive and finite (got {fs})")
    if not np.isfinite(bpm) or not (42.0 <= bpm <= 180.0):
        raise ValueError(f"bpm must lie in [42, 180] BPM (got {bpm})")
    if not np.isfinite(amplitude) or amplitude < 0:
        raise ValueError(f"amplitude must be non-negative and finite (got {amplitude})")


def apply_tpdf_dithering(
    frame_float: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Apply 8-bit Triangular PDF dithering d = u1 - u2 before rounding and clipping."""
    arr = np.asarray(frame_float, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("frame_float must be non-empty and finite")

    gen = np.random.default_rng() if rng is None else rng
    u1 = gen.uniform(-0.5, 0.5, size=arr.shape)
    u2 = gen.uniform(-0.5, 0.5, size=arr.shape)
    dithered = np.rint(arr + (u1 - u2))
    return np.clip(dithered, 0, 255).astype(np.uint8)


def generate_variant_a(
    duration_sec: float,
    fs: float = 30.0,
    bpm: float = 75.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Variant A: Rigid sinusoidal pulse at constant heart rate f0 = bpm / 60."""
    _validate_pulse_params(duration_sec, fs, bpm, amplitude)
    n_samples = max(1, int(round(duration_sec * fs)))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    f0 = float(bpm) / 60.0
    return amplitude * np.sin(2.0 * np.pi * f0 * t + float(phase))


def _hrv_instantaneous_phase(
    duration_sec: float,
    fs: float,
    bpm: float,
    phase: float = 0.0,
    hrv_std_hz: float = 0.06,
    seed: int = 42,
) -> np.ndarray:
    """Compute continuous instantaneous phase with slow physiological HRV frequency drift."""
    n_samples = max(1, int(round(duration_sec * fs)))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    rng = np.random.default_rng(seed)

    p1 = rng.uniform(0.0, 2.0 * np.pi)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    raw_drift = 0.65 * np.sin(2.0 * np.pi * 0.10 * t + p1) + 0.35 * np.sin(
        2.0 * np.pi * 0.24 * t + p2
    )
    drift_std = float(np.std(raw_drift))
    delta_f = (hrv_std_hz / drift_std) * raw_drift if drift_std > 1e-12 else 0.0

    f0 = float(bpm) / 60.0
    inst_freq = np.clip(f0 + delta_f, 0.75, 2.8)
    dt = 1.0 / float(fs)
    cum_phase = np.zeros(n_samples, dtype=np.float64)
    if n_samples > 1:
        cum_phase[1:] = 2.0 * np.pi * np.cumsum(0.5 * (inst_freq[:-1] + inst_freq[1:]) * dt)
    return float(phase) + cum_phase


def generate_variant_b(
    duration_sec: float,
    fs: float = 30.0,
    bpm: float = 75.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
    hrv_std_hz: float = 0.06,
    seed: int = 42,
) -> np.ndarray:
    """Variant B: HRV-modulated pulse with natural time-varying instantaneous frequency."""
    _validate_pulse_params(duration_sec, fs, bpm, amplitude)
    inst_phase = _hrv_instantaneous_phase(
        duration_sec, fs, bpm, phase=phase, hrv_std_hz=hrv_std_hz, seed=seed
    )
    return amplitude * np.sin(inst_phase)


# Variant D deliberately keeps these parameters explicit: they are part of the
# attack definition and make the waveform reproducible for offline and live
# presenters.  The triangle-inequality carrier bound of 1 + 0.25 bounds
# sin(phi) + 0.25*sin(2*phi - 0.6); multiplying by 1.12 also bounds the
# respiratory envelope used by the causal live injector.
VARIANT_D_HARMONIC_RATIO = 0.25
VARIANT_D_HARMONIC_PHASE = -0.6
VARIANT_D_RESPIRATORY_HZ = 0.25
VARIANT_D_RESPIRATORY_DEPTH = 0.12
VARIANT_D_CARRIER_BOUND = 1.0 + VARIANT_D_HARMONIC_RATIO


def variant_d_sample(
    phase: np.ndarray | float,
    timestamp_sec: np.ndarray | float,
    amplitude: float = 1.0,
    respiratory_phase: float = 0.0,
) -> np.ndarray:
    """Evaluate one or more causal Variant D samples from an HRV phase.

    This helper is shared by the offline generator and ``LivePulseInjector``.
    Live injection cannot see the future samples needed for an exact
    whole-window normalization, so it uses the conservative parameter bound;
    the offline generator normalizes its complete requested window exactly.
    """
    carrier = np.sin(phase) + VARIANT_D_HARMONIC_RATIO * np.sin(
        2.0 * np.asarray(phase, dtype=np.float64) + VARIANT_D_HARMONIC_PHASE
    )
    respiratory = 1.0 + VARIANT_D_RESPIRATORY_DEPTH * np.sin(
        2.0 * np.pi * VARIANT_D_RESPIRATORY_HZ * np.asarray(timestamp_sec, dtype=np.float64)
        + float(respiratory_phase)
    )
    return (
        float(amplitude) * carrier * respiratory
        / (VARIANT_D_CARRIER_BOUND * (1.0 + VARIANT_D_RESPIRATORY_DEPTH))
    )


def generate_variant_d(
    duration_sec: float,
    fs: float = 30.0,
    bpm: float = 75.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
    hrv_std_hz: float = 0.06,
    seed: int = 42,
) -> np.ndarray:
    """Variant D: HRV pulse with a second-harmonic dicrotic notch.

    The arterial carrier is ``sin(phi) + 0.25*sin(2*phi - 0.6)``.  A slow
    0.25 Hz respiratory envelope varies its amplitude by +/-12%; the complete
    generated window is then normalized so its largest absolute sample equals
    the requested ``amplitude``.  HRV and respiratory phase are seeded so
    repeated attacks remain exactly reproducible.
    """
    _validate_pulse_params(duration_sec, fs, bpm, amplitude)
    if not np.isfinite(phase):
        raise ValueError("phase must be finite")
    if not np.isfinite(hrv_std_hz) or hrv_std_hz < 0:
        raise ValueError("hrv_std_hz must be non-negative and finite")
    inst_phase = _hrv_instantaneous_phase(
        duration_sec, fs, bpm, phase=phase, hrv_std_hz=hrv_std_hz, seed=seed
    )
    n_samples = len(inst_phase)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    # Keep respiratory phase on its own deterministic stream so adding Variant
    # D does not perturb Variant C's existing per-patch random sequence.
    respiratory_rng = np.random.default_rng(int(seed) + 104729)
    respiratory_phase = float(respiratory_rng.uniform(0.0, 2.0 * np.pi))
    raw = variant_d_sample(inst_phase, t, respiratory_phase=respiratory_phase)
    peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    if peak <= 1e-12 or amplitude == 0.0:
        return np.zeros_like(raw)
    return float(amplitude) * raw / peak


def generate_variant_c(
    duration_sec: float,
    roi_names: list | tuple = SKIN_ROI_PATCHES,
    fs: float = 30.0,
    bpm: float = 75.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
    hrv_std_hz: float = 0.06,
    max_phase_offset: float = 0.35,
    amp_jitter: float = 0.20,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Variant C: Per-patch phase and amplitude jitter across facial skin regions."""
    _validate_pulse_params(duration_sec, fs, bpm, amplitude)
    if not roi_names:
        raise ValueError("roi_names cannot be empty")

    rng = np.random.default_rng(seed)
    base_phase = _hrv_instantaneous_phase(
        duration_sec, fs, bpm, phase=phase, hrv_std_hz=hrv_std_hz, seed=seed
    )
    n_samples = len(base_phase)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    signals = {}
    for roi in roi_names:
        static_offset = rng.uniform(-max_phase_offset, max_phase_offset)
        drift_phase = 0.25 * max_phase_offset * np.sin(
            2.0 * np.pi * rng.uniform(0.08, 0.22) * t + rng.uniform(0.0, 2.0 * np.pi)
        )
        amp_scale = float(1.0 + rng.uniform(-amp_jitter, amp_jitter))
        signals[str(roi)] = (amplitude * amp_scale) * np.sin(
            base_phase + static_offset + drift_phase
        )

    return signals


# ============================================================
# FEATHERED SKIN ALPHA MATTE & LOSSLESS VIDEO INJECTION
# ============================================================


def build_feathered_skin_alpha_maps(
    coordinates: np.ndarray,
    width: int,
    height: int,
    feather_sigma: float = 7.0,
) -> dict[str, np.ndarray]:
    """Construct feathered [0, 1] skin alpha matte and soft facial patch sub-weights.

    Excludes eyes, eyebrows, and mouth contour polygons before Gaussian feathering.
    """
    oval_pts = get_landmark_points(coordinates, face_oval_indices, width, height)
    skin_bin = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(skin_bin, [oval_pts], 255)

    border_px = max(3, int(round(min(height, width) * 0.008)) | 1)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border_px, border_px))
    skin_bin = cv2.erode(skin_bin, erode_kernel, iterations=1)

    excl_mask = np.zeros((height, width), dtype=np.uint8)
    for indices in (
        LEFT_EYE_CONTOUR,
        RIGHT_EYE_CONTOUR,
        LEFT_EYEBROW_CONTOUR,
        RIGHT_EYEBROW_CONTOUR,
        OUTER_LIPS_CONTOUR,
    ):
        poly = get_landmark_points(coordinates, list(indices), width, height)
        cv2.fillPoly(excl_mask, [poly], 255)

    dilate_px = max(3, int(round(min(height, width) * 0.012)) | 1)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    excl_mask = cv2.dilate(excl_mask, dilate_kernel, iterations=1)

    skin_clean = cv2.bitwise_and(skin_bin, cv2.bitwise_not(excl_mask))
    skin_alpha = skin_bin.astype(np.float32) / 255.0
    excl_float = excl_mask.astype(np.float32) / 255.0
    if feather_sigma > 0:
        skin_alpha = cv2.GaussianBlur(
            skin_alpha, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma
        )
        excl_sigma = min(2.0, float(feather_sigma))
        excl_soft = cv2.GaussianBlur(
            excl_float, (0, 0), sigmaX=excl_sigma, sigmaY=excl_sigma
        )
    else:
        excl_soft = excl_float
    # Multiply after feathering outer oval so cheek/brow blur never bleeds into eyes/mouth.
    skin_alpha = np.clip(skin_alpha * (1.0 - excl_soft), 0.0, 1.0)

    eye_points = get_landmark_points(coordinates, eye_indices, width, height)
    mouth_points = get_landmark_points(coordinates, mouth_indices, width, height)
    lower_cheek_points = calculate_lower_cheek_boundary(eye_points, mouth_points)

    patch_masks = {}
    for roi_name, fn, anchor in (
        ("left_cheek", create_left_cheek_roi_mask, lower_cheek_points[1]),
        ("right_cheek", create_right_cheek_roi_mask, lower_cheek_points[0]),
    ):
        try:
            patch_masks[roi_name] = fn(
                coordinates, anchor, face_oval_indices, width, height
            )
        except RuntimeError:
            patch_masks[roi_name] = np.zeros((height, width), dtype=np.uint8)

    try:
        patch_masks["forehead"] = create_forehead_roi_mask(
            coordinates, forehead_boundaries, width, height
        )
    except RuntimeError:
        patch_masks["forehead"] = np.zeros((height, width), dtype=np.uint8)

    named_union = np.clip(
        patch_masks["forehead"].astype(np.float32)
        + patch_masks["left_cheek"].astype(np.float32)
        + patch_masks["right_cheek"].astype(np.float32),
        0.0,
        255.0,
    )
    patch_masks["skin_rest"] = np.maximum(
        skin_clean.astype(np.float32) - named_union, 0.0
    ).astype(np.uint8)

    soft_patches = {}
    patch_sigma = max(5.0, float(feather_sigma) * 1.5)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    for name in SKIN_ROI_PATCHES:
        blurred = cv2.GaussianBlur(
            patch_masks[name].astype(np.float32) / 255.0,
            (0, 0),
            sigmaX=patch_sigma,
            sigmaY=patch_sigma,
        )
        soft_patches[name] = blurred
        weight_sum += blurred

    safe_sum = np.maximum(weight_sum, 1e-6)
    fallback_rest = (weight_sum <= 1e-6).astype(np.float32)
    out = {"skin_alpha": skin_alpha}
    for name in SKIN_ROI_PATCHES:
        norm_w = soft_patches[name] / safe_sum
        if name == "skin_rest":
            norm_w = np.where(weight_sum > 1e-6, norm_w, fallback_rest)
        out[name] = skin_alpha * norm_w

    return out


def _open_lossless_writer(
    output_path: Path, width: int, height: int, fps: float, export_format: str
):
    """Open lossless FFV1 rgb24 subprocess writer or prepare PNG sequence output dir."""
    fmt = export_format.lower().strip()
    if fmt == "png_sequence":
        output_path.mkdir(parents=True, exist_ok=True)
        return None
    if fmt != "ffv1":
        raise ValueError(f"Unsupported lossless export_format: {export_format}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-c:v",
        "ffv1",
        "-pix_fmt",
        "rgb24",
        str(output_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _generate_variant_waveforms(
    variant: str, duration_sec: float, fps: float, bpm: float, amplitude: float, seed: int
):
    """Dispatch Variant A, B, C, or D pulse signal synthesis."""
    key = variant.lower().strip()
    if key in ("a", "variant_a"):
        return {"scalar": generate_variant_a(duration_sec, fs=fps, bpm=bpm, amplitude=amplitude)}
    if key in ("b", "variant_b"):
        return {
            "scalar": generate_variant_b(
                duration_sec, fs=fps, bpm=bpm, amplitude=amplitude, seed=seed
            )
        }
    if key in ("c", "variant_c"):
        return generate_variant_c(
            duration_sec,
            roi_names=SKIN_ROI_PATCHES,
            fs=fps,
            bpm=bpm,
            amplitude=amplitude,
            seed=seed,
        )
    if key in ("d", "variant_d"):
        return {
            "scalar": generate_variant_d(
                duration_sec, fs=fps, bpm=bpm, amplitude=amplitude, seed=seed
            )
        }
    raise ValueError(f"Unsupported attack variant: {variant}")


def inject_variants_into_video(
    video_path: str,
    variant_outputs: dict[str, str],
    model_path: str = "models/face_landmarker.task",
    bpm: float = 75.0,
    amplitude: float = 0.8,
    max_seconds: float | None = 15.0,
    target_height: int | None = 720,
    feather_sigma: float = 7.0,
    rgb_weights: tuple[float, float, float] = DEFAULT_HEMOGLOBIN_WEIGHTS,
    export_format: str = "ffv1",
    seed: int = 42,
    coords_out: list[np.ndarray | None] | None = None,
    modulation_mode: ModulationMode = "additive",
    variant_seeds: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Inject pulse variants in one landmark pass and export losslessly.

    Optional per-variant seeds keep waveforms and dithering reproducible when a
    resumed attack processes only a subset of the originally requested variants.
    Unspecified seeds retain the original ordered ``seed + index`` behavior.
    """
    validate_modulation_mode(modulation_mode)
    import mediapipe as mp

    if not variant_outputs:
        raise ValueError("variant_outputs cannot be empty")

    in_path = Path(video_path)
    weights_rgb = np.asarray(rgb_weights, dtype=np.float64).reshape(1, 1, 3)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {in_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0 or raw_w <= 0 or raw_h <= 0:
        cap.release()
        raise ValueError(f"Invalid video metadata for {in_path}: fps={fps}, {raw_w}x{raw_h}")

    if target_height is not None and raw_h > target_height:
        scale = target_height / float(raw_h)
        out_w = max(2, (int(round(raw_w * scale)) // 2) * 2)
        out_h = target_height
    else:
        out_w, out_h = raw_w, raw_h

    max_frames = (
        max(1, int(round(max_seconds * fps)))
        if max_seconds is not None and max_seconds > 0
        else None
    )
    buffer_extra = int(round(5.0 * fps)) if max_frames is None else 0
    est_frames = (max_frames or max(total_frames_prop, int(round(15.0 * fps)))) + buffer_extra

    variant_keys = list(variant_outputs)
    seeds = {
        v: int((variant_seeds or {}).get(v, seed + idx))
        for idx, v in enumerate(variant_keys)
    }
    waveforms_map = {
        v: _generate_variant_waveforms(
            v,
            duration_sec=float(est_frames) / fps,
            fps=fps,
            bpm=bpm,
            amplitude=amplitude,
            seed=seeds[v],
        )
        for v in variant_keys
    }

    landmarker = None
    writers = {}
    rngs = {v: np.random.default_rng(seeds[v]) for v in variant_keys}
    mse_accums = {v: 0.0 for v in variant_keys}

    frame_index = 0
    detected_frames = 0
    last_timestamp_ms = -1
    previous_coords = None
    last_maps = None

    try:
        if coords_out is not None:
            coords_out.clear()

        landmarker = create_face_landmarker(model_path, auto_download=True, min_detection_confidence=0.35)
        for v, out_p in variant_outputs.items():
            writers[v] = _open_lossless_writer(Path(out_p), out_w, out_h, fps, export_format)

        while max_frames is None or frame_index < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break

            if (bgr.shape[1], bgr.shape[0]) != (out_w, out_h):
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

            rgb_u8 = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            current_ms = calculate_timestamp(frame_index, fps)
            timestamp_ms = max(current_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_u8)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                smoothed = smooth_landmark_coordinates(
                    result.face_landmarks[0], previous_coords, smoothing_factor=0.7
                )
                previous_coords = smoothed
                alpha_maps = build_feathered_skin_alpha_maps(
                    smoothed, out_w, out_h, feather_sigma=feather_sigma
                )
                last_maps = alpha_maps
                detected_frames += 1
                if coords_out is not None:
                    coords_out.append(smoothed.copy())
            else:
                previous_coords = None
                alpha_maps = last_maps
                if coords_out is not None:
                    coords_out.append(None)

            rgb_f64 = rgb_u8.astype(np.float64)
            for v in variant_keys:
                w_dict = waveforms_map[v]
                w_len = len(next(iter(w_dict.values())))
                if alpha_maps is not None and frame_index < w_len:
                    if "scalar" in w_dict:
                        spatial_pulse = alpha_maps["skin_alpha"] * float(
                            w_dict["scalar"][frame_index]
                        )
                    else:
                        spatial_pulse = np.zeros((out_h, out_w), dtype=np.float64)
                        for patch_name in SKIN_ROI_PATCHES:
                            spatial_pulse += alpha_maps[patch_name] * float(
                                w_dict[patch_name][frame_index]
                            )
                    delta = scale_pulse_delta(spatial_pulse[..., None] * weights_rgb, rgb_f64, modulation_mode)
                    modulated = rgb_f64 + delta
                    out_rgb_u8 = apply_tpdf_dithering(modulated, rng=rngs[v])
                else:
                    out_rgb_u8 = rgb_u8

                diff = out_rgb_u8.astype(np.float64) - rgb_f64
                mse_accums[v] += float(np.mean(diff * diff))

                proc = writers[v]
                if proc is not None:
                    proc.stdin.write(out_rgb_u8.tobytes())
                else:
                    out_bgr = cv2.cvtColor(out_rgb_u8, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(
                        str(Path(variant_outputs[v]) / f"frame_{frame_index:06d}.png"),
                        out_bgr,
                    )

            frame_index += 1
    finally:
        cap.release()
        if landmarker is not None:
            landmarker.close()
        errors = []
        for v, proc in writers.items():
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except Exception:
                    pass
                stderr_bytes = b""
                if proc.stderr is not None:
                    try:
                        stderr_bytes = proc.stderr.read()
                    finally:
                        proc.stderr.close()
                ret_code = proc.wait()
                if ret_code != 0:
                    errors.append(
                        f"{v} (code {ret_code}): {stderr_bytes.decode('utf-8', errors='replace')}"
                    )
        if errors:
            raise RuntimeError("FFmpeg FFV1 export failed: " + "; ".join(errors))

    if frame_index == 0:
        raise RuntimeError(f"No frames processed from {in_path}")

    results = {}
    for v in variant_keys:
        mean_mse = mse_accums[v] / frame_index
        mean_psnr_db = float(10.0 * np.log10((255.0 ** 2) / max(mean_mse, 1e-12)))
        results[v] = {
            "input_video": str(in_path),
            "output_path": str(variant_outputs[v]),
            "variant": v,
            "export_format": export_format,
            "bpm": float(bpm),
            "amplitude": float(amplitude),
            "modulation_mode": modulation_mode,
            "fps": fps,
            "num_frames": frame_index,
            "detected_frames": detected_frames,
            "mean_psnr_db": mean_psnr_db,
        }
    return results


def inject_pulse_into_video(
    video_path: str,
    output_path: str,
    variant: str = "variant_b",
    model_path: str = "models/face_landmarker.task",
    bpm: float = 75.0,
    amplitude: float = 0.8,
    max_seconds: float | None = 15.0,
    target_height: int | None = 720,
    feather_sigma: float = 7.0,
    rgb_weights: tuple[float, float, float] = DEFAULT_HEMOGLOBIN_WEIGHTS,
    export_format: str = "ffv1",
    seed: int = 42,
    modulation_mode: ModulationMode = "additive",
) -> dict:
    """Inject synthetic pulse into a fake video and export losslessly (FFV1 rgb24 or PNG sequence)."""
    return inject_variants_into_video(
        video_path=video_path,
        variant_outputs={variant: output_path},
        model_path=model_path,
        bpm=bpm,
        amplitude=amplitude,
        max_seconds=max_seconds,
        target_height=target_height,
        feather_sigma=feather_sigma,
        rgb_weights=rgb_weights,
        export_format=export_format,
        seed=seed,
        modulation_mode=modulation_mode,
    )[variant]


# ============================================================
# END-TO-END ADVERSARIAL PULSE ATTACK EVALUATION
# ============================================================


def _fit_frozen_detector_folds(
    dataset_root: str,
    model_path: str,
    cache_dir: str,
    max_pairs: int | None,
    max_seconds: float | None,
    window_sec: float,
    step_sec: float,
    n_splits: int,
    target_height: int | None,
    seed: int,
    ffpp_dataset_root: str | None = None,
):
    """Rebuild identity-disjoint detector folds and the clean OOF baseline."""
    clips = (
        discover_multicorpus_dataset(dataset_root, ffpp_dataset_root)
        if ffpp_dataset_root
        else discover_dfd_dataset(dataset_root)
    )
    selected_videos, subset_stats = build_matched_dfd_pairs(
        clips, max_pairs=max_pairs, n_splits=n_splits, seed=seed
    )

    X_list, y_list, pair_list, vid_list = [], [], [], []
    video_meta = {}
    skipped_videos = []
    features_by_video = {}
    for clip in selected_videos:
        try:
            rois = get_multi_roi_video_signals(
                clip["video_path"],
                model_path,
                cache_dir=roi_cache_dir_for_clip(cache_dir, clip),
                max_seconds=max_seconds,
                target_height=target_height,
            )
            x_c, x_p = extract_video_window_features(
                rois, window_sec=window_sec, step_sec=step_sec
            )
        except Exception as exc:
            skipped_videos.append({"video_id": clip["video_id"], "reason": str(exc)})
            continue
        if len(x_c) == 0:
            skipped_videos.append({"video_id": clip["video_id"], "reason": "no valid multi-ROI windows"})
            continue

        features_by_video[clip["video_id"]] = np.hstack([x_c, x_p])

    usable_ids = (
        _complete_matched_video_ids(selected_videos, features_by_video)
        if ffpp_dataset_root else set(features_by_video)
    )
    for clip in selected_videos:
        vid = clip["video_id"]
        if vid not in features_by_video:
            continue
        if vid not in usable_ids:
            skipped_videos.append({"video_id": vid, "reason": "matched partner has no usable multi-ROI windows"})
            continue
        x_full = features_by_video[vid]
        n_w = len(x_full)
        X_list.append(x_full)
        y_list.append(np.full(n_w, clip["label"], dtype=np.int64))
        pair_meta = {
            "source_id": clip["source_id"],
            "target_id": clip["target_id"],
            "label": clip["label"],
        }
        pair_list.extend([pair_meta] * n_w)
        vid_list.extend([clip["video_id"]] * n_w)
        video_meta[clip["video_id"]] = clip

    if not X_list:
        raise RuntimeError("No usable multi-ROI windows extracted from detector sources")
    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    folds = split_by_connected_identities(pair_list, n_splits=n_splits, seed=seed)

    fold_models = []
    video_to_fold = {}
    oof_probs = np.zeros(len(y_all), dtype=np.float64)
    oof_votes = np.zeros(len(y_all), dtype=np.int64)

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        pipe = _build_classifier_pipeline("logreg", seed=seed + fold_idx)
        pipe.fit(X_all[tr_idx], y_all[tr_idx])
        fold_models.append(pipe)

        probs = pipe.predict_proba(X_all[te_idx])[:, 1]
        oof_probs[te_idx] = probs
        oof_votes[te_idx] = (probs >= 0.5).astype(np.int64)
        for idx in te_idx:
            video_to_fold[vid_list[idx]] = fold_idx

    clean_vpreds = _aggregate_video_predictions(vid_list, y_all, oof_probs, oof_votes)
    clean_tp_fakes = sorted(
        (v for v in clean_vpreds if v["is_true_positive_fake"]),
        key=lambda item: item["mean_prob"],
        reverse=True,
    )

    # Persist provenance with later attack results. Adding a corpus changes
    # training folds even when a DFD source path and its label stay the same.
    baseline_key = {
        "seed": seed, "n_splits": n_splits,
        "window_sec": window_sec, "step_sec": step_sec,
        "video_ids": vid_list, "pairs": pair_list,
        "feature_digest": hashlib.sha256(np.ascontiguousarray(X_all).tobytes()).hexdigest(),
    }
    baseline_signature = hashlib.sha256(
        json.dumps(baseline_key, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "fold_models": fold_models,
        "video_to_fold": video_to_fold,
        "clean_video_predictions": clean_vpreds,
        "clean_tp_fakes": clean_tp_fakes,
        "video_meta": video_meta,
        "subset_stats": subset_stats,
        "skipped_videos": skipped_videos,
        "baseline_signature": baseline_signature,
    }


def _extract_rois_from_video_with_coords(
    video_path: str | Path,
    model_path: str | Path,
    cache_dir: str | Path,
    tracked_coords: list[np.ndarray | None],
    max_seconds: float | None = 15.0,
    target_height: int | None = 720,
) -> dict:
    """Decode lossless attacked frames and extract multi-ROI RGB traces using tracked landmarks."""
    v_path = Path(video_path)
    video_size = v_path.stat().st_size
    cache_path = get_multi_roi_cache_path(
        v_path,
        model_path,
        cache_dir=cache_dir,
        target_height=target_height,
        max_seconds=max_seconds,
    )

    cached = load_multi_roi_cache(cache_path, video_size)
    if cached is not None:
        return cached

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {v_path}")

    roi_names = ("forehead", "left_cheek", "right_cheek")
    roi_traces = {name: [] for name in roi_names}
    nan_vec = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    frame_index = 0

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS for {v_path}: {fps}")

        max_frames = (
            max(1, int(round(max_seconds * fps)))
            if max_seconds is not None and max_seconds > 0
            else None
        )

        while max_frames is None or frame_index < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index >= len(tracked_coords):
                raise ValueError(
                    f"tracked_coords length ({len(tracked_coords)}) is shorter than video frames in {v_path}"
                )

            if target_height is not None and frame.shape[0] > target_height:
                scale = target_height / float(frame.shape[0])
                new_width = max(1, int(round(frame.shape[1] * scale)))
                frame = cv2.resize(frame, (new_width, target_height), interpolation=cv2.INTER_AREA)

            coords = tracked_coords[frame_index]
            frame_index += 1

            if coords is None:
                for name in roi_names:
                    roi_traces[name].append(nan_vec)
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, _ = rgb_frame.shape
            frame_means = _extract_roi_rgb_means(
                rgb_frame,
                coords,
                width,
                height,
                include_forehead=True,
                allow_partial=True,
            )
            for name in roi_names:
                roi_traces[name].append(frame_means[name])
    finally:
        cap.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames were processed for video: {v_path}")

    extracted = {
        "forehead": np.asarray(roi_traces["forehead"], dtype=np.float64),
        "left_cheek": np.asarray(roi_traces["left_cheek"], dtype=np.float64),
        "right_cheek": np.asarray(roi_traces["right_cheek"], dtype=np.float64),
        "fps": fps,
        "num_frames": frame_index,
    }
    save_multi_roi_cache(cache_path, video_size, extracted)
    extracted["from_cache"] = False
    return extracted


def _score_attacked_video_oof(
    attacked_video_path: str,
    fold_model,
    model_path: str,
    cache_dir: str,
    window_sec: float,
    step_sec: float,
    max_seconds: float | None,
    target_height: int | None,
    tracked_coords: list[np.ndarray | None] | None = None,
) -> dict:
    """Re-extract M2 CHROM+PLV+Pivot features from an attacked clip and score via frozen OOF model."""
    if tracked_coords:
        rois = _extract_rois_from_video_with_coords(
            attacked_video_path,
            model_path,
            cache_dir=cache_dir,
            tracked_coords=tracked_coords,
            max_seconds=max_seconds,
            target_height=target_height,
        )
    else:
        rois = get_multi_roi_video_signals(
            attacked_video_path,
            model_path,
            cache_dir=cache_dir,
            max_seconds=max_seconds,
            target_height=target_height,
        )
    x_c, x_p = extract_video_window_features(
        rois, window_sec=window_sec, step_sec=step_sec
    )
    if len(x_c) == 0:
        raise RuntimeError(f"No valid M2 windows extracted from attacked clip {attacked_video_path}")

    x_full = np.hstack([x_c, x_p])
    probs = fold_model.predict_proba(x_full)[:, 1]
    votes = (probs >= 0.5).astype(np.int64)
    mean_prob = float(np.mean(probs))
    vote_frac = float(np.mean(votes))
    if vote_frac > 0.5:
        pred_label = 1
    elif vote_frac < 0.5:
        pred_label = 0
    else:
        pred_label = 1 if mean_prob >= 0.5 else 0

    return {
        "mean_prob": mean_prob,
        "vote_fraction": vote_frac,
        "pred_label": int(pred_label),
        "bypassed": bool(pred_label == 0),
        "num_windows": int(len(probs)),
    }


def _video_pair_psnr(
    reference_path: str | Path,
    encoded_path: str | Path,
    *,
    max_seconds: float | None = None,
) -> float | None:
    """Measure frame-aligned PSNR between an FFV1 clip and its H.264 copy.

    The helper deliberately compares decoded frames rather than trusting an
    encoder-side PSNR filter. OpenCV is already used by the attack pipeline and
    this keeps the metric consistent on Windows, where the bundled FFmpeg and
    OpenCV may expose slightly different stream metadata.
    """
    ref = cv2.VideoCapture(str(reference_path))
    enc = cv2.VideoCapture(str(encoded_path))
    if not ref.isOpened() or not enc.isOpened():
        ref.release()
        enc.release()
        return None

    ref_fps = float(ref.get(cv2.CAP_PROP_FPS))
    enc_fps = float(enc.get(cv2.CAP_PROP_FPS))
    fps = ref_fps if np.isfinite(ref_fps) and ref_fps > 0 else enc_fps
    max_frames = (
        max(1, int(round(float(max_seconds) * fps)))
        if max_seconds is not None and max_seconds > 0 and np.isfinite(fps) and fps > 0
        else None
    )
    squared_error = 0.0
    pixels = 0
    frame_count = 0
    try:
        while max_frames is None or pixels == 0 or frame_count < max_frames:
            ok_ref, ref_frame = ref.read()
            ok_enc, enc_frame = enc.read()
            if not ok_ref or not ok_enc:
                break
            if ref_frame.shape[:2] != enc_frame.shape[:2]:
                enc_frame = cv2.resize(
                    enc_frame,
                    (ref_frame.shape[1], ref_frame.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            diff = ref_frame.astype(np.float64) - enc_frame.astype(np.float64)
            squared_error += float(np.sum(diff * diff))
            pixels += int(diff.size)
            frame_count += 1
    finally:
        ref.release()
        enc.release()

    if pixels == 0:
        return None
    mse = squared_error / float(pixels)
    return float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-12)))


def _video_duration_seconds(video_path: str | Path) -> float | None:
    """Return a best-effort decoded duration for file-bitrate telemetry."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not (np.isfinite(fps) and fps > 0 and np.isfinite(frames) and frames > 0):
        return None
    return frames / fps


def _format_amplitude(amplitude: float) -> str:
    """Create a stable filename component for an attack amplitude."""
    return f"{float(amplitude):g}".replace(".", "p")


def _normalise_compression_attack_inputs(
    attacked_ffv1_path: str | Path | Mapping[float | str, Any] | Sequence[Any],
    amplitudes: Sequence[float],
) -> dict[float, dict[str, Any]]:
    """Resolve amplitude-labelled FFV1 paths and optional attack metadata.

    A compression sweep needs one lossless attack clip per amplitude. Callers
    may provide a mapping ``{amplitude: path_or_record}``, an ordered sequence
    matching ``amplitudes``, or a directory containing ``amp_0p8``-style files.
    A single path is accepted only for a one-amplitude diagnostic sweep; this
    prevents accidentally labelling one signal as four different amplitudes.
    """
    requested = [float(value) for value in amplitudes]
    if not requested or any(not np.isfinite(value) or value <= 0 for value in requested):
        raise ValueError("amplitudes must be a non-empty sequence of positive finite values")
    if len(set(requested)) != len(requested):
        raise ValueError("amplitudes must not contain duplicates")

    records: dict[float, Any] = {}
    if isinstance(attacked_ffv1_path, Mapping):
        for raw_amp, value in attacked_ffv1_path.items():
            try:
                records[float(raw_amp)] = value
            except (TypeError, ValueError):
                raise ValueError(f"Invalid attack amplitude key: {raw_amp!r}") from None
    elif isinstance(attacked_ffv1_path, Sequence) and not isinstance(
        attacked_ffv1_path, (str, bytes, Path)
    ):
        if len(attacked_ffv1_path) != len(requested):
            raise ValueError("an ordered attack path sequence must match amplitudes length")
        records = dict(zip(requested, attacked_ffv1_path))
    else:
        path = Path(attacked_ffv1_path)
        if path.is_dir():
            candidates = [item for item in path.rglob("*") if item.is_file()]
            for item in candidates:
                match = re.search(
                    r"(?:amp(?:litude)?)[_=-]?(\d+(?:[p.]\d+)?)",
                    item.stem.lower(),
                )
                if match is None:
                    continue
                try:
                    value = float(match.group(1).replace("p", "."))
                except ValueError:
                    continue
                records.setdefault(value, item)
        else:
            if len(requested) != 1:
                raise ValueError(
                    "one attacked FFV1 path cannot represent multiple amplitudes; "
                    "provide an amplitude mapping/sequence, a directory, or clean_video_path"
                )
            records[requested[0]] = path

    missing = [value for value in requested if value not in records]
    if missing:
        formatted = ", ".join(f"{value:g}" for value in missing)
        raise ValueError(f"No attacked FFV1 clip supplied for amplitude(s): {formatted}")

    resolved: dict[float, dict[str, Any]] = {}
    for amplitude in requested:
        value = records[amplitude]
        if isinstance(value, Mapping):
            clip_path = value.get("path", value.get("output_path"))
            metadata = dict(value)
        else:
            clip_path = value
            metadata = {}
        if not clip_path:
            raise ValueError(f"Missing attacked FFV1 path for amplitude {amplitude:g}")
        resolved[amplitude] = {**metadata, "path": Path(clip_path)}
    return resolved


def _recover_compressed_pulse_bpm(
    video_path: str | Path,
    *,
    model_path: str,
    cache_dir: str | Path,
    max_seconds: float | None,
    target_height: int | None,
    tracked_coords: list[np.ndarray | None] | None = None,
) -> float | None:
    """Recover a compressed clip's mean facial CHROM BPM when possible."""
    try:
        if tracked_coords:
            rois = _extract_rois_from_video_with_coords(
                video_path,
                model_path=model_path,
                cache_dir=cache_dir,
                tracked_coords=tracked_coords,
                max_seconds=max_seconds,
                target_height=target_height,
            )
        else:
            rois = get_multi_roi_video_signals(
                video_path,
                model_path=model_path,
                cache_dir=cache_dir,
                max_seconds=max_seconds,
                target_height=target_height,
            )
        names = ("forehead", "left_cheek", "right_cheek")
        traces = [np.asarray(rois[name], dtype=np.float64) for name in names]
        if not traces or any(trace.ndim != 2 or trace.shape[1] != 3 for trace in traces):
            return None
        n_frames = min(trace.shape[0] for trace in traces)
        if n_frames < 30:
            return None
        stacked = np.stack([trace[:n_frames] for trace in traces], axis=0)
        valid = np.all(np.isfinite(stacked), axis=2)
        combined = np.full((n_frames, 3), np.nan, dtype=np.float64)
        for frame_idx in np.flatnonzero(np.any(valid, axis=0)):
            combined[frame_idx] = np.mean(stacked[valid[:, frame_idx], frame_idx], axis=0)
        combined = interpolate_missing_rgb(combined, max_gap=5)
        if not np.all(np.isfinite(combined)):
            return None
        fps = float(rois.get("fps", 0.0))
        if not np.isfinite(fps) or fps <= 0:
            return None
        pulse = extract_chrom(combined, fs=fps)
        return float(estimate_bpm_fft(pulse, fs=fps))
    except (RuntimeError, ValueError, OSError, KeyError, TypeError):
        return None


def evaluate_attack_under_compression(
    attacked_ffv1_path: str | Path | Mapping[float | str, Any] | Sequence[Any],
    bitrates_kbps: Sequence[int] = (2000, 1000, 500),
    model_path: str = "models/face_landmarker.task",
    fold_model=None,
    *,
    amplitudes: Sequence[float] = (0.8, 1.2, 1.6, 2.2),
    detector_bundle: dict | None = None,
    video_id: str | None = None,
    clean_video_path: str | Path | None = None,
    target_bpm: float | None = None,
    pulse_tolerance_bpm: float = 8.0,
    cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    keep_encoded: bool = False,
    results_path: str | Path | None = None,
    max_seconds: float | None = 15.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    target_height: int | None = 720,
    preset: str = "ultrafast",
    tracked_coords: list[np.ndarray | None] | None = None,
    resume: bool = True,
    seed: int = 42,
) -> dict:
    """Measure attack survival after real H.264 compression.

    ``attacked_ffv1_path`` identifies one lossless FFV1 clip per amplitude. It
    may be an amplitude-to-path mapping, an ordered path sequence, or a folder
    containing names such as ``amplitude_0p8.mkv``. A single path is supported
    for a one-amplitude diagnostic by passing ``amplitudes=(0.8,)``.

    The detector must be a frozen identity-disjoint OOF model. Pass it through
    ``fold_model`` or provide ``detector_bundle`` and ``video_id`` so the fold
    used for the source clip can be selected automatically. Each encoded clip
    is scored with ``_score_attacked_video_oof``. ``bypass_survives`` therefore
    means that the attack still flips the frozen detector after H.264; it does
    not claim that the pulse was physiologically recovered independently.

    The returned curve records the attack PSNR (from supplied attack metadata or
    an optional clean reference), decoded FFV1-to-H.264 PSNR, measured file
    bitrate, detector probability, and bypass survival at every
    amplitude/bitrate point. Encoded files are temporary and removed unless
    ``keep_encoded=True`` is explicitly requested.
    """
    if isinstance(bitrates_kbps, (str, bytes)) or not bitrates_kbps:
        raise ValueError("bitrates_kbps must be a non-empty sequence of positive integers")
    kbps_list = [int(value) for value in bitrates_kbps]
    if len(set(kbps_list)) != len(kbps_list) or any(value <= 0 for value in kbps_list):
        raise ValueError("bitrates_kbps must contain unique positive integers")
    if keep_encoded and output_dir is None:
        raise ValueError("output_dir is required when keep_encoded=True")
    if target_bpm is not None and (not np.isfinite(float(target_bpm)) or float(target_bpm) <= 0):
        raise ValueError("target_bpm must be positive and finite when supplied")
    if not np.isfinite(float(pulse_tolerance_bpm)) or float(pulse_tolerance_bpm) <= 0:
        raise ValueError("pulse_tolerance_bpm must be positive and finite")

    attack_inputs = _normalise_compression_attack_inputs(attacked_ffv1_path, amplitudes)
    amp_list = [float(value) for value in amplitudes]
    result_file = Path(results_path) if results_path is not None else None

    # Resolve the frozen fold once. A per-amplitude mapping may still override
    # this with a fold_model field, which is useful for clips from different
    # source videos.
    resolved_fold_model = fold_model
    if resolved_fold_model is None and detector_bundle is not None:
        if video_id is None:
            video_id = str(detector_bundle.get("video_id", "")) or None
        fold_map = detector_bundle.get("video_to_fold", {})
        fold_models = detector_bundle.get("fold_models", [])
        if video_id is not None and video_id in fold_map:
            resolved_fold_model = fold_models[fold_map[video_id]]
    records_have_folds = all(
        attack_inputs[amplitude].get("fold_model") is not None for amplitude in amp_list
    )
    if resolved_fold_model is None and not records_have_folds:
        raise ValueError(
            "evaluate_attack_under_compression requires fold_model or "
            "detector_bundle plus a matching video_id"
        )

    def _attack_psnr(record: dict[str, Any], attacked_path: Path) -> float | None:
        for key in ("attack_psnr_db", "mean_psnr_db", "psnr_db"):
            value = record.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
        clean = record.get("clean_video_path", clean_video_path)
        if clean is None:
            return None
        return _video_pair_psnr(clean, attacked_path, max_seconds=max_seconds)

    def _load_saved() -> dict:
        if not (resume and result_file is not None and result_file.is_file()):
            return {}
        try:
            saved = json.loads(result_file.read_text(encoding="utf-8"))
            if (
                [float(value) for value in saved.get("amplitudes", [])] == amp_list
                and [int(value) for value in saved.get("bitrates_kbps", [])] == kbps_list
            ):
                return saved
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return {}

    saved = _load_saved()
    curves: dict[str, dict[str, Any]] = {}
    for amplitude in amp_list:
        prior = saved.get("curves", {}).get(str(amplitude), {})
        curves[str(amplitude)] = {
            "amplitude": amplitude,
            "attack_video_path": str(attack_inputs[amplitude]["path"]),
            "attack_psnr_db": prior.get("attack_psnr_db"),
            "mean_attack_psnr_db": prior.get("mean_attack_psnr_db"),
            "bitrates": dict(prior.get("bitrates", {})),
        }

    skipped: list[dict[str, Any]] = list(saved.get("skipped", []))
    summary = {
        "evaluation_mode": "frozen_oof",
        "amplitudes": amp_list,
        "bitrates_kbps": kbps_list,
        "model_path": str(model_path),
        "window_sec": float(window_sec),
        "step_sec": float(step_sec),
        "preset": str(preset),
        "curves": curves,
        "skipped": skipped,
    }

    # A temporary scratch root is used for both encoded files and default ROI
    # caches. This keeps a failed Windows run from leaving locked MP4/NPZ files.
    scratch_context = (
        tempfile.TemporaryDirectory(prefix="cardiobreak_compression_", dir=None)
        if not (keep_encoded and output_dir is not None)
        else contextlib.nullcontext(str(Path(output_dir)))
    )
    # Import here to avoid the forensics_benchmark -> pulse_attacker import cycle.
    from forensics_benchmark import reencode_h264_bitrate

    with scratch_context as scratch_root:
        scratch = Path(scratch_root)
        scratch.mkdir(parents=True, exist_ok=True)
        active_cache_dir = Path(cache_dir) if cache_dir is not None else scratch / "roi_cache"
        if keep_encoded:
            active_output_dir = Path(output_dir or scratch / "encoded")
            active_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            active_output_dir = scratch / "encoded"
            active_output_dir.mkdir(parents=True, exist_ok=True)

        for amplitude in amp_list:
            amplitude_key = str(amplitude)
            input_record = attack_inputs[amplitude]
            attacked_path = Path(input_record["path"])
            if not attacked_path.is_file():
                for bitrate in kbps_list:
                    skipped.append({
                        "amplitude": amplitude,
                        "bitrate_kbps": bitrate,
                        "reason": f"Attacked FFV1 clip not found: {attacked_path}",
                    })
                continue

            attack_psnr = _attack_psnr(input_record, attacked_path)
            curves[amplitude_key]["attack_psnr_db"] = attack_psnr
            curves[amplitude_key]["mean_attack_psnr_db"] = attack_psnr
            per_record_fold = input_record.get("fold_model", resolved_fold_model)
            if per_record_fold is None:
                raise ValueError(f"No frozen fold model supplied for amplitude {amplitude:g}")
            per_record_video_id = input_record.get("video_id", video_id)
            per_record_coords = input_record.get("tracked_coords", tracked_coords)
            raw_target_bpm = input_record.get("target_bpm", input_record.get("bpm", target_bpm))
            try:
                per_target_bpm = float(raw_target_bpm) if raw_target_bpm is not None else None
            except (TypeError, ValueError):
                per_target_bpm = None

            for bitrate in kbps_list:
                bitrate_key = str(bitrate)
                if bitrate_key in curves[amplitude_key]["bitrates"]:
                    continue
                encoded_path = active_output_dir / (
                    f"amplitude_{_format_amplitude(amplitude)}_{bitrate}k.mp4"
                )
                try:
                    encode_info = reencode_h264_bitrate(
                        attacked_path,
                        encoded_path,
                        bitrate_kbps=bitrate,
                        max_seconds=max_seconds,
                        target_height=target_height,
                        preset=preset,
                    )
                    score_info = _score_attacked_video_oof(
                        str(encoded_path),
                        fold_model=per_record_fold,
                        model_path=model_path,
                        cache_dir=str(active_cache_dir),
                        window_sec=window_sec,
                        step_sec=step_sec,
                        max_seconds=max_seconds,
                        target_height=target_height,
                        tracked_coords=per_record_coords,
                    )
                    duration_sec = _video_duration_seconds(encoded_path)
                    file_bitrate = (
                        float(encode_info["size_bytes"] * 8 / duration_sec / 1000.0)
                        if duration_sec is not None and duration_sec > 0
                        else None
                    )
                    compression_psnr = _video_pair_psnr(
                        attacked_path, encoded_path, max_seconds=max_seconds
                    )
                    recovered_bpm = None
                    pulse_error_bpm = None
                    pulse_survives = None
                    if per_target_bpm is not None and np.isfinite(per_target_bpm):
                        recovered_bpm = _recover_compressed_pulse_bpm(
                            encoded_path,
                            model_path=model_path,
                            cache_dir=active_cache_dir,
                            max_seconds=max_seconds,
                            target_height=target_height,
                            tracked_coords=per_record_coords,
                        )
                        if recovered_bpm is not None:
                            pulse_error_bpm = float(abs(recovered_bpm - per_target_bpm))
                            pulse_survives = bool(pulse_error_bpm <= pulse_tolerance_bpm)
                    record = {
                        "amplitude": amplitude,
                        "bitrate_kbps": bitrate,
                        "target_bitrate_kbps": bitrate,
                        "file_bitrate_kbps": file_bitrate,
                        "encoded_size_bytes": int(encode_info["size_bytes"]),
                        "encoded_duration_sec": duration_sec,
                        "attack_psnr_db": attack_psnr,
                        "mean_attack_psnr_db": attack_psnr,
                        "compression_psnr_db": compression_psnr,
                        # ``psnr_db`` is the compression PSNR; the attack PSNR
                        # remains explicit so downstream plots cannot conflate them.
                        "psnr_db": compression_psnr,
                        "target_bpm": per_target_bpm,
                        "recovered_bpm": recovered_bpm,
                        "pulse_error_bpm": pulse_error_bpm,
                        "pulse_survives": pulse_survives,
                        "mean_prob": float(score_info["mean_prob"]),
                        "pred_label": int(score_info["pred_label"]),
                        "bypassed": bool(score_info["bypassed"]),
                        "bypass_survives": bool(score_info["bypassed"]),
                        "detector_survives": bool(score_info["bypassed"]),
                        "h264_survives": bool(score_info["bypassed"]),
                        "num_windows": int(score_info["num_windows"]),
                        "video_id": per_record_video_id,
                        "codec": "h264",
                        "pixel_format": "yuv420p",
                    }
                    if keep_encoded:
                        record["encoded_path"] = str(encoded_path)
                    curves[amplitude_key]["bitrates"][bitrate_key] = record
                except Exception as exc:
                    skipped.append({
                        "amplitude": amplitude,
                        "bitrate_kbps": bitrate,
                        "reason": str(exc),
                    })
                finally:
                    if not keep_encoded:
                        encoded_path.unlink(missing_ok=True)

                summary["skipped"] = skipped
                if result_file is not None:
                    _atomic_write_json(result_file, summary)

    # Add a flat row list for plotting/export consumers while keeping the
    # amplitude-first structure convenient for the survival curve UI.
    rows = []
    for curve in curves.values():
        rows.extend(curve["bitrates"].values())
    summary["results"] = rows
    summary["by_amplitude"] = curves
    survival_curve: dict[str, dict[str, dict[str, Any]]] = {}
    for amplitude_key, curve in curves.items():
        by_bitrate: dict[str, dict[str, Any]] = {}
        for bitrate_key, row in curve["bitrates"].items():
            records = [row]
            detector_values = [bool(item["detector_survives"]) for item in records]
            pulse_values = [
                bool(item["pulse_survives"])
                for item in records
                if item.get("pulse_survives") is not None
            ]
            by_bitrate[bitrate_key] = {
                "amplitude": float(curve["amplitude"]),
                "bitrate_kbps": int(row["bitrate_kbps"]),
                "num_results": len(records),
                "detector_survival_rate": float(np.mean(detector_values)) if detector_values else None,
                "pulse_survival_rate": float(np.mean(pulse_values)) if pulse_values else None,
                "mean_attack_psnr_db": float(np.mean([
                    item["attack_psnr_db"] for item in records
                    if item.get("attack_psnr_db") is not None
                ])) if any(item.get("attack_psnr_db") is not None for item in records) else None,
                "mean_compression_psnr_db": float(np.mean([
                    item["compression_psnr_db"] for item in records
                    if item.get("compression_psnr_db") is not None
                ])) if any(item.get("compression_psnr_db") is not None for item in records) else None,
                "mean_file_bitrate_kbps": float(np.mean([
                    item["file_bitrate_kbps"] for item in records
                    if item.get("file_bitrate_kbps") is not None
                ])) if any(item.get("file_bitrate_kbps") is not None for item in records) else None,
            }
        survival_curve[amplitude_key] = by_bitrate
    summary["survival_curve"] = survival_curve
    if result_file is not None:
        _atomic_write_json(result_file, summary)
    return summary


def _summarize_attack_results(
    variants: tuple[str, ...],
    per_clip_by_variant: dict[str, list[dict]],
    skipped_by_variant: dict[str, list[dict]],
    attacked_prob_maps: dict[str, dict[str, float]],
    clean_vpreds: list[dict],
    clean_auc: float,
    num_targeted: int,
    amplitude: float,
    require_nonempty: bool = False,
    modulation_mode: ModulationMode = "additive",
    baseline_signature: str | None = None,
) -> dict:
    """Assemble per-variant attack summary metrics."""
    variant_summaries = {}
    for v in variants:
        per_clip = per_clip_by_variant[v]
        if not per_clip:
            if require_nonempty:
                raise RuntimeError(f"All attacked clips failed for variant={v}")
            continue

        attacked_scores = [
            attacked_prob_maps[v].get(item["video_id"], item["mean_prob"])
            for item in clean_vpreds
        ]
        attacked_auc = float(
            roc_auc_score([item["true_label"] for item in clean_vpreds], attacked_scores)
        )
        bypass_rate = float(np.mean([c["bypassed"] for c in per_clip]))
        mean_prob_drop = float(np.mean([c["prob_drop"] for c in per_clip]))
        mean_psnr_db = float(np.mean([c["mean_psnr_db"] for c in per_clip]))

        variant_summaries[v] = {
            "num_attacked": len(per_clip),
            "num_skipped": len(skipped_by_variant[v]),
            "bypass_rate": bypass_rate,
            "mean_clean_prob": float(np.mean([c["clean_prob"] for c in per_clip])),
            "mean_attacked_prob": float(np.mean([c["attacked_prob"] for c in per_clip])),
            "mean_prob_drop": mean_prob_drop,
            "clean_video_roc_auc": clean_auc,
            "attacked_video_roc_auc": attacked_auc,
            "auc_drop": float(clean_auc - attacked_auc),
            "mean_psnr_db": mean_psnr_db,
            "clips": per_clip,
            "skipped": skipped_by_variant[v],
        }

    summary = {
        "clean_video_roc_auc": clean_auc,
        "num_tp_fakes_targeted": num_targeted,
        "amplitude": float(amplitude),
        "modulation_mode": modulation_mode,
        "variants": variant_summaries,
    }
    if baseline_signature is not None:
        summary["baseline_signature"] = baseline_signature
    return summary


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically write JSON results so interrupted runs never leave truncated state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.json")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def run_pulse_attack(
    dataset_root: str = "data/faceforensics_c23",
    model_path: str = "models/face_landmarker.task",
    detector_cache_dir: str = "cache/roi_signals",
    injected_output_dir: str = "data/injected_samples",
    attack_cache_dir: str = "cache/attack_roi_signals",
    results_path: str = "cache/attack_results.json",
    variants: tuple[str, ...] = ("variant_a", "variant_b", "variant_c", "variant_d"),
    max_clips: int | None = None,
    detector_max_pairs: int | None = 80,
    detector_max_seconds: float | None = 20.0,
    attack_max_seconds: float = 15.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    bpm: float = 72.0,
    amplitude: float = 0.8,
    n_splits: int = 5,
    target_height: int | None = 720,
    keep_sample_videos: int = 3,
    purge_after_eval: bool = True,
    resume: bool = True,
    seed: int = 42,
    modulation_mode: ModulationMode = "additive",
    ffpp_dataset_root: str | None = None,
    defense_features_dir: str | None = None,
) -> dict:
    """Inject A-D pulses and quantify bypass using frozen identity-disjoint folds.

    ``defense_features_dir`` saves aligned spoof-defense features before temporary
    FFV1 cleanup, allowing Step 4.2 to run without retaining the whole video cohort.
    Feature extraction failures are recorded as skipped attacks.
    """
    validate_modulation_mode(modulation_mode)
    print("Running adversarial pulse injection attack...")
    detector_bundle = _fit_frozen_detector_folds(
        dataset_root=dataset_root,
        model_path=model_path,
        cache_dir=detector_cache_dir,
        max_pairs=detector_max_pairs,
        max_seconds=detector_max_seconds,
        window_sec=window_sec,
        step_sec=step_sec,
        n_splits=n_splits,
        target_height=target_height,
        seed=seed,
        ffpp_dataset_root=ffpp_dataset_root,
    )
    on_scored_video = None
    if defense_features_dir is not None:
        from spoof_defense import save_attack_spoof_features

        def on_scored_video(video_id, variant, path):
            return save_attack_spoof_features(
                video_id, variant, path,
                baseline_signature=detector_bundle["baseline_signature"],
                model_path=model_path, output_dir=defense_features_dir,
                max_seconds=detector_max_seconds, window_sec=window_sec,
                step_sec=step_sec, target_height=target_height,
            )

    if modulation_mode != "additive":
        injected_output_dir = str(Path(injected_output_dir) / modulation_mode)
        attack_cache_dir = str(Path(attack_cache_dir) / modulation_mode)
    return _evaluate_pulse_attack(
        detector_bundle, model_path=model_path, injected_output_dir=injected_output_dir,
        attack_cache_dir=attack_cache_dir, results_path=results_path, variants=variants,
        max_clips=max_clips, attack_max_seconds=attack_max_seconds, window_sec=window_sec,
        step_sec=step_sec, bpm=bpm, amplitude=amplitude, target_height=target_height,
        keep_sample_videos=keep_sample_videos, purge_after_eval=purge_after_eval,
        resume=resume, seed=seed, modulation_mode=modulation_mode,
        on_scored_video=on_scored_video,
    )


def _evaluate_pulse_attack(
    detector_bundle: dict,
    *,
    model_path: str,
    injected_output_dir: str,
    attack_cache_dir: str,
    results_path: str,
    variants: tuple[str, ...],
    max_clips: int | None,
    attack_max_seconds: float,
    window_sec: float,
    step_sec: float,
    bpm: float,
    amplitude: float,
    target_height: int | None,
    keep_sample_videos: int,
    purge_after_eval: bool,
    resume: bool,
    seed: int,
    modulation_mode: ModulationMode,
    on_scored_video: Callable[[str, str, Path], dict[str, str]] | None = None,
) -> dict:
    """Evaluate a modulation mode against an already frozen clean OOF baseline."""
    clean_vpreds = detector_bundle["clean_video_predictions"]
    clean_auc = float(
        roc_auc_score(
            [v["true_label"] for v in clean_vpreds],
            [v["mean_prob"] for v in clean_vpreds],
        )
    )
    tp_targets = detector_bundle["clean_tp_fakes"]
    if max_clips is not None:
        tp_targets = tp_targets[:max_clips]
    if not tp_targets:
        raise RuntimeError("No true-positive fake videos available from deepfake detector baseline.")

    print(
        f"Clean Detector Video ROC-AUC={clean_auc:.4f} | Attacking {len(tp_targets)} "
        f"true-positive fakes across {len(variants)} variants ({modulation_mode})..."
    )

    clean_prob_by_vid = {v["video_id"]: v["mean_prob"] for v in clean_vpreds}
    out_dir = Path(injected_output_dir)
    res_file = Path(results_path) if results_path else None
    per_clip_by_variant = {v: [] for v in variants}
    skipped_by_variant = {v: [] for v in variants}
    attacked_prob_maps = {v: {} for v in variants}
    done_by_variant = {v: set() for v in variants}
    target_ids = {target["video_id"] for target in tp_targets}
    baseline_signature = detector_bundle.get("baseline_signature")

    if resume and res_file is not None and res_file.is_file():
        try:
            saved = json.loads(res_file.read_text(encoding="utf-8"))
            if (
                abs(float(saved.get("clean_video_roc_auc", -1.0)) - clean_auc) < 1e-6
                and abs(float(saved.get("amplitude", -1.0)) - float(amplitude)) < 1e-6
                and saved.get("modulation_mode", "additive") == modulation_mode
                and (
                    saved.get("baseline_signature") == baseline_signature
                    or (saved.get("baseline_signature") is None and not any(
                        meta.get("corpus") == "FF++" for meta in detector_bundle["video_meta"].values()
                    ))
                )
            ):
                for v in variants:
                    v_data = saved.get("variants", {}).get(v, {})
                    for clip_rec in v_data.get("clips", []):
                        vid_id = clip_rec["video_id"]
                        if vid_id not in target_ids:
                            continue
                        if on_scored_video is not None:
                            artifacts = clip_rec.get("auxiliary_artifacts", {})
                            if not artifacts or not all(Path(p).is_file() for p in artifacts.values()):
                                continue
                        clip_num = next(i for i, target in enumerate(tp_targets, start=1) if target["video_id"] == vid_id)
                        retain_video = not purge_after_eval or clip_num <= keep_sample_videos
                        if retain_video:
                            safe_stem = Path(vid_id.replace("/", "__")).stem
                            retained_path = Path(clip_rec.get("attacked_video_path") or (
                                out_dir / v / f"{safe_stem}_{v}.mkv"
                            ))
                            if not retained_path.is_file():
                                # A metrics-only run can be resumed with retention
                                # enabled to regenerate the files needed by defense.
                                continue
                            clip_rec = {**clip_rec, "attacked_video_path": str(retained_path.resolve())}
                        per_clip_by_variant[v].append(clip_rec)
                        attacked_prob_maps[v][vid_id] = float(clip_rec["attacked_prob"])
                        done_by_variant[v].add(vid_id)
                resumed_n = min(len(done_by_variant[v]) for v in variants)
                if resumed_n > 0:
                    print(f"Resumed {resumed_n}/{len(tp_targets)} already-completed clips from {res_file}")
        except Exception:
            pass

    # Write transient purged FFV1 files to fast local temp storage to avoid Drive FUSE stalls.
    with tempfile.TemporaryDirectory(prefix="cardiobreak_attack_") as tmp_root:
        tmp_dir = Path(tmp_root)

        for clip_num, target in enumerate(tp_targets, start=1):
            vid = target["video_id"]
            pending_variants = tuple(v for v in variants if vid not in done_by_variant[v])
            if not pending_variants:
                continue

            clip_meta = detector_bundle["video_meta"][vid]
            fold_idx = detector_bundle["video_to_fold"][vid]
            fold_model = detector_bundle["fold_models"][fold_idx]

            safe_stem = Path(vid.replace("/", "__")).stem
            use_local_tmp = purge_after_eval and clip_num > keep_sample_videos
            base_dir = tmp_dir / modulation_mode if use_local_tmp else out_dir
            variant_paths = {
                v: str(base_dir / v / f"{safe_stem}_{v}.mkv") for v in pending_variants
            }
            clip_bpm = float(bpm + ((clip_num * 5) % 21) - 10)  # 62..82 BPM spread

            tracked_coords: list[np.ndarray | None] = []
            try:
                inj_results = inject_variants_into_video(
                    clip_meta["video_path"],
                    variant_paths,
                    model_path=model_path,
                    bpm=clip_bpm,
                    amplitude=amplitude,
                    max_seconds=attack_max_seconds,
                    target_height=target_height,
                    export_format="ffv1",
                    seed=seed + clip_num * 100,
                    coords_out=tracked_coords,
                    modulation_mode=modulation_mode,
                    variant_seeds={
                        v: seed + clip_num * 100 + variants.index(v)
                        for v in pending_variants
                    },
                )
            except Exception as exc:
                for v in pending_variants:
                    skipped_by_variant[v].append({"video_id": vid, "reason": str(exc)})
                    p = Path(variant_paths[v])
                    if p.exists() and purge_after_eval:
                        p.unlink()
                print(f"  [{clip_num}/{len(tp_targets)}] Skipped {vid}: {exc}", flush=True)
                continue

            for v in pending_variants:
                mkv_path = Path(variant_paths[v])
                try:
                    score_info = _score_attacked_video_oof(
                        str(mkv_path),
                        fold_model=fold_model,
                        model_path=model_path,
                        cache_dir=attack_cache_dir,
                        window_sec=window_sec,
                        step_sec=step_sec,
                        max_seconds=attack_max_seconds,
                        target_height=target_height,
                        tracked_coords=tracked_coords,
                    )
                    artifacts = on_scored_video(vid, v, mkv_path) if on_scored_video is not None else None
                    if on_scored_video is not None and (
                        not isinstance(artifacts, dict) or not artifacts
                        or not all(isinstance(p, str) and Path(p).is_file() for p in artifacts.values())
                    ):
                        raise ValueError("on_scored_video must return existing auxiliary artifact paths")
                except Exception as exc:
                    skipped_by_variant[v].append({"video_id": vid, "reason": str(exc)})
                    continue
                finally:
                    if purge_after_eval and clip_num > keep_sample_videos and mkv_path.exists():
                        mkv_path.unlink()

                clean_p = clean_prob_by_vid[vid]
                attacked_prob_maps[v][vid] = score_info["mean_prob"]
                per_clip_by_variant[v].append(
                    {
                        "video_id": vid,
                        "clean_prob": clean_p,
                        "attacked_prob": score_info["mean_prob"],
                        "prob_drop": float(clean_p - score_info["mean_prob"]),
                        "bypassed": score_info["bypassed"],
                        "mean_psnr_db": inj_results[v]["mean_psnr_db"],
                        "bpm": clip_bpm,
                        "modulation_mode": modulation_mode,
                        "attacked_video_path": str(mkv_path.resolve()) if mkv_path.is_file() else None,
                        **({"auxiliary_artifacts": artifacts} if artifacts is not None else {}),
                    }
                )
                done_by_variant[v].add(vid)

            status_parts = [
                f"{v}={np.mean([c['bypassed'] for c in per_clip_by_variant[v]]) * 100:.1f}%"
                if per_clip_by_variant[v]
                else f"{v}=N/A"
                for v in variants
            ]
            print(
                f"  [{clip_num}/{len(tp_targets)}] {safe_stem} | Bypass: " + " | ".join(status_parts),
                flush=True,
            )

            if res_file is not None:
                partial = _summarize_attack_results(
                    variants,
                    per_clip_by_variant,
                    skipped_by_variant,
                    attacked_prob_maps,
                    clean_vpreds,
                    clean_auc,
                    len(tp_targets),
                    amplitude=amplitude,
                    require_nonempty=False,
                    modulation_mode=modulation_mode,
                    baseline_signature=baseline_signature,
                )
                _atomic_write_json(res_file, partial)

    summary = _summarize_attack_results(
        variants,
        per_clip_by_variant,
        skipped_by_variant,
        attacked_prob_maps,
        clean_vpreds,
        clean_auc,
        len(tp_targets),
        amplitude=amplitude,
        require_nonempty=True,
        modulation_mode=modulation_mode,
        baseline_signature=baseline_signature,
    )
    for v, vs in summary["variants"].items():
        print(
            f"[{v}] Bypass={vs['bypass_rate'] * 100:.1f}% | "
            f"ROC-AUC {vs['clean_video_roc_auc']:.4f} -> {vs['attacked_video_roc_auc']:.4f} "
            f"(Drop={vs['auc_drop']:+.4f}) | Mean PSNR={vs['mean_psnr_db']:.1f} dB"
        )

    if res_file is not None:
        _atomic_write_json(res_file, summary)
        print(f"Saved attack results to {res_file}")

    return summary


def benchmark_modulation_modes(
    dataset_root: str,
    model_path: str = "models/face_landmarker.task",
    detector_cache_dir: str = "cache/roi_signals",
    output_dir: str = "data/modulation_comparison",
    attack_cache_dir: str = "cache/modulation_roi_signals",
    results_path: str = "cache/modulation_comparison.json",
    *,
    variants: tuple[str, ...] = ("variant_a", "variant_b", "variant_c", "variant_d"),
    max_clips: int = 36,
    detector_max_pairs: int | None = 80,
    detector_max_seconds: float = 20.0,
    attack_max_seconds: float = 15.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    bpm: float = 72.0,
    amplitude: float = 0.8,
    n_splits: int = 5,
    target_height: int | None = 720,
    keep_sample_videos: int = 0,
    seed: int = 42,
    ffpp_dataset_root: str | None = None,
) -> dict:
    """Compare both modes on paired clean TP fakes using the same frozen OOF models.

    Each mode starts fresh with identical waveform/dither seeds. Separate output,
    ROI cache and result paths prevent mixing modes. Paired metrics replace scores
    only for clips successfully attacked in both modes in the full clean baseline.
    """
    if max_clips < 1 or not variants:
        raise ValueError("max_clips must be positive and variants cannot be empty")
    bundle = _fit_frozen_detector_folds(
        dataset_root=dataset_root, model_path=model_path, cache_dir=detector_cache_dir,
        max_pairs=detector_max_pairs, max_seconds=detector_max_seconds,
        window_sec=window_sec, step_sec=step_sec, n_splits=n_splits,
        target_height=target_height, seed=seed,
        ffpp_dataset_root=ffpp_dataset_root,
    )
    result_file = Path(results_path) if results_path else None
    modes = ("additive", "multiplicative")
    runs = {}
    for mode in modes:
        mode_result = result_file.with_name(f"{result_file.stem}_{mode}.json") if result_file else None
        runs[mode] = _evaluate_pulse_attack(
            bundle, model_path=model_path, injected_output_dir=str(Path(output_dir) / mode),
            attack_cache_dir=str(Path(attack_cache_dir) / mode),
            results_path=str(mode_result) if mode_result else "",
            variants=variants, max_clips=max_clips, attack_max_seconds=attack_max_seconds,
            window_sec=window_sec, step_sec=step_sec, bpm=bpm, amplitude=amplitude,
            target_height=target_height, keep_sample_videos=keep_sample_videos,
            purge_after_eval=True, resume=False, seed=seed, modulation_mode=mode,
        )

    clean = bundle["clean_video_predictions"]
    clean_auc = runs["additive"]["clean_video_roc_auc"]
    comparisons = {}
    for variant in variants:
        clip_maps = {
            mode: {clip["video_id"]: clip for clip in runs[mode]["variants"].get(variant, {}).get("clips", [])}
            for mode in modes
        }
        common_ids = sorted(set(clip_maps["additive"]) & set(clip_maps["multiplicative"]))
        if not common_ids:
            raise RuntimeError(f"No paired successful clips available for {variant}")
        paired = {}
        for mode in modes:
            clips = [clip_maps[mode][vid] for vid in common_ids]
            paired[mode] = _summarize_attack_results(
                (variant,), {variant: clips}, {variant: []},
                {variant: {clip["video_id"]: clip["attacked_prob"] for clip in clips}},
                clean, clean_auc, runs[mode]["num_tp_fakes_targeted"], amplitude,
                require_nonempty=True, modulation_mode=mode,
            )["variants"][variant]
        comparisons[variant] = {
            "num_paired": len(common_ids),
            "video_ids": common_ids,
            "modes": paired,
            "multiplicative_minus_additive": {
                key: paired["multiplicative"][key] - paired["additive"][key]
                for key in ("bypass_rate", "auc_drop", "mean_psnr_db")
            },
        }
    result = {
        "amplitude": float(amplitude),
        "clean_video_roc_auc": clean_auc,
        "num_tp_fakes_targeted": runs["additive"]["num_tp_fakes_targeted"],
        "comparison": comparisons,
        "runs": runs,
    }
    if result_file:
        _atomic_write_json(result_file, result)
    return result


if __name__ == "__main__":
    run_pulse_attack()
