"""Core rPPG Signal Extraction, Facial ROI Tracking & UBFC-rPPG Validation.

Implements:
- Landmark-based facial skin ROI masking (forehead, left cheek, right cheek)
- Gap interpolation & 4th-order zero-phase Butterworth bandpass filtering (0.7-3.0 Hz)
- Green, CHROM, and POS pulse extraction algorithms
- Zero-padded FFT spectral peak BPM estimation & UBFC-rPPG ground-truth evaluation
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy import signal


face_oval_indices = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109,
]

eye_indices = [33, 133, 159, 145, 362, 263, 386, 374]
mouth_indices = [61, 291, 13, 14]
forehead_boundaries = {
    "upper": [103, 67, 109, 10, 338, 297, 332],
    "lower": [71, 68, 104, 69, 108, 337, 299, 333],
}

LEFT_CHEEK_LANDMARKS = (362, 374, 263, 454, 323, 327)
RIGHT_CHEEK_LANDMARKS = (133, 145, 33, 234, 93, 98)

UPPER_CHEEK_OFFSET_RATIO = 0.36
INNER_CHEEK_HORIZONTAL_RATIO = 0.12
INNER_CHEEK_VERTICAL_RATIO = 0.08

CACHE_VERSION = 3
GROUND_TRUTH_TIMESTAMP_COLUMN = 0
GROUND_TRUTH_HR_COLUMN = 1
GROUND_TRUTH_SPO2_COLUMN = 2
GROUND_TRUTH_PPG_COLUMN = 3


# ============================================================
# INPUT VALIDATION, INTERPOLATION & FILTERING
# ============================================================


def validate_rgb_traces(rgb_traces: np.ndarray, fs: float) -> np.ndarray:
    """Validate and coerce an (N, 3) finite RGB array and positive sampling rate."""
    arr = np.asarray(rgb_traces, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("RGB traces must have shape (N, 3)")
    if arr.shape[0] == 0:
        raise ValueError("RGB traces cannot be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("RGB traces cannot contain NaN or infinite values")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling Frequency must be a positive finite number")
    return arr


def padlen_calculation(sos: np.ndarray) -> int:
    """Compute scipy sosfiltfilt required minimum padding length."""
    return int(3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())))


def signal_failsafe(sig: np.ndarray) -> np.ndarray:
    """Validate and coerce a 1D non-empty finite float64 signal."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Signal must be a 1D array")
    if len(arr) == 0:
        raise ValueError("Signal cannot be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal cannot contain NaN or infinite values")
    return arr


def interpolate_missing_rgb(rgb_traces: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Linearly interpolate short internal NaN/inf gaps across RGB traces."""
    if not isinstance(rgb_traces, np.ndarray):
        raise TypeError("RGB traces must be a NumPy array")
    if rgb_traces.ndim != 2 or rgb_traces.shape[1] != 3:
        raise ValueError("RGB traces must have shape (N, 3)")
    if len(rgb_traces) == 0:
        raise ValueError("RGB traces cannot be empty")
    if not np.issubdtype(rgb_traces.dtype, np.number):
        raise TypeError("RGB traces must contain numeric values")
    if not isinstance(max_gap, (int, np.integer)) or isinstance(max_gap, (bool, np.bool_)):
        raise TypeError("Maximum gap must be an integer")
    if max_gap < 0:
        raise ValueError("Maximum gap cannot be negative")

    out = rgb_traces.astype(np.float64, copy=True)
    missing_frames = np.any(~np.isfinite(out), axis=1)
    if not np.any(missing_frames):
        return out

    missing_indices = np.where(missing_frames)[0]
    gaps = []
    gap_start = int(missing_indices[0])
    gap_end = gap_start
    for index in missing_indices[1:]:
        idx = int(index)
        if idx == gap_end + 1:
            gap_end = idx
        else:
            gaps.append((gap_start, gap_end))
            gap_start = gap_end = idx
    gaps.append((gap_start, gap_end))

    for start, end in gaps:
        gap_length = end - start + 1
        if gap_length > max_gap:
            raise ValueError(
                f"Missing RGB gap at frames {start}-{end} "
                f"exceeds maximum allowed gap of {max_gap} frames"
            )
        if start == 0 or end == len(out) - 1:
            raise ValueError(
                f"Cannot interpolate missing RGB gap at frames {start}-{end}: "
                "missing boundary frames have no neighbors on both sides"
            )

    frame_indices = np.arange(len(out))
    for channel in range(3):
        valid = np.isfinite(out[:, channel])
        out[~valid, channel] = np.interp(
            frame_indices[~valid], frame_indices[valid], out[valid, channel]
        )

    if not np.all(np.isfinite(out)):
        raise ValueError("RGB interpolation produced non-finite values")
    return out


def filter_rppg(
    sig: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
) -> np.ndarray:
    """Linearly detrend and apply a 4th-order zero-phase Butterworth bandpass filter."""
    if fs <= 0 or not np.isfinite(fs):
        raise ValueError("Sampling frequency must be positive")
    if not (0 < low_hz < high_hz < fs / 2):
        raise ValueError("Invalid frequency range for the given sampling frequency")

    clean = signal.detrend(signal_failsafe(sig), type="linear")
    # Bandpass transform doubles prototype order -> N=2 produces 4th-order filter.
    sos = signal.butter(2, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    if len(clean) <= padlen_calculation(sos):
        raise ValueError("Signal is too short for zero-phase filtering")
    return signal.sosfiltfilt(sos, clean)


# ============================================================
# PULSE EXTRACTION ALGORITHMS & FFT BPM ESTIMATION
# ============================================================


def extract_green(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
) -> np.ndarray:
    """Extract bandpass-filtered green-channel rPPG pulse."""
    validated = validate_rgb_traces(rgb_traces, fs)
    return filter_rppg(validated[:, 1], fs, low_hz=low_hz, high_hz=high_hz)


def _run_overlap_add_rppg(
    rgb_traces: np.ndarray,
    fs: float,
    win_sec: float,
    low_hz: float,
    high_hz: float,
    method_name: str,
    project_window_fn,
) -> np.ndarray:
    """Shared Hann-weighted overlap-add chrominance pipeline for CHROM and POS."""
    validated = validate_rgb_traces(rgb_traces, fs)
    if not np.isfinite(win_sec) or win_sec <= 0:
        raise ValueError("Window duration must be positive and finite")

    win_samples = int(round(win_sec * fs))
    if win_samples < 2:
        raise ValueError(f"{method_name} window is too short")
    if len(validated) < win_samples:
        raise ValueError(f"Video is too short for a {method_name} window")

    step = win_samples // 2
    if step <= 0:
        raise ValueError("Step must be positive")

    starts = list(range(0, len(validated) - win_samples + 1, step))
    last_start = len(validated) - win_samples
    if starts[-1] != last_start:
        starts.append(last_start)

    # Nonzero-endpoint Hann taper prevents zero weighting at signal boundaries.
    hanning_win = np.hanning(win_samples + 2)[1:-1]
    pulse_sum = np.zeros(len(validated), dtype=np.float64)
    weight_sum = np.zeros(len(validated), dtype=np.float64)

    for start in starts:
        end = start + win_samples
        window = validated[start:end]
        mean_rgb = np.mean(window, axis=0)
        if np.any(np.abs(mean_rgb) < 1e-8):
            raise ValueError("RGB channel mean is too close to zero")

        window_pulse = project_window_fn(window, mean_rgb)
        window_pulse = window_pulse - np.mean(window_pulse)
        pulse_sum[start:end] += window_pulse * hanning_win
        weight_sum[start:end] += hanning_win

    if np.any(weight_sum <= 0):
        raise ValueError(f"Some frames were not covered by {method_name} windows")

    return filter_rppg(pulse_sum / weight_sum, fs, low_hz=low_hz, high_hz=high_hz)


def extract_chrom(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    filter_chrom_components: bool = True,
) -> np.ndarray:
    """Extract motion-robust rPPG pulse using the CHROM chrominance projection."""

    def _project_chrom(window: np.ndarray, mean_rgb: np.ndarray) -> np.ndarray:
        norm_win = window / mean_rgb
        r, g, b = norm_win[:, 0], norm_win[:, 1], norm_win[:, 2]
        xs = signal.detrend(3.0 * r - 2.0 * g, type="linear")
        ys = signal.detrend(1.5 * r + g - 1.5 * b, type="linear")
        xs_f = filter_rppg(xs, fs)
        ys_f = filter_rppg(ys, fs)
        std_ys = np.std(ys_f)
        alpha = 0.0 if std_ys < 1e-8 else np.std(xs_f) / std_ys
        return xs_f - alpha * ys_f if filter_chrom_components else xs - alpha * ys

    return _run_overlap_add_rppg(
        rgb_traces, fs, win_sec, low_hz, high_hz, "CHROM", _project_chrom
    )


def extract_pos(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
) -> np.ndarray:
    """Extract motion-robust rPPG pulse using the Plane-Orthogonal-to-Skin (POS) method."""

    def _project_pos(window: np.ndarray, mean_rgb: np.ndarray) -> np.ndarray:
        norm_win = (window / mean_rgb) - 1.0
        r, g, b = norm_win[:, 0], norm_win[:, 1], norm_win[:, 2]
        s1 = g - b
        s2 = -2.0 * r + g + b
        std_s2 = np.std(s2)
        alpha = 0.0 if std_s2 < 1e-8 else np.std(s1) / std_s2
        win_pulse = s1 + alpha * s2
        win_pulse = win_pulse - np.mean(win_pulse)
        std_w = np.std(win_pulse)
        return win_pulse / std_w if std_w > 1e-8 else win_pulse

    return _run_overlap_add_rppg(
        rgb_traces, fs, win_sec, low_hz, high_hz, "POS", _project_pos
    )


def estimate_bpm_fft(pulse: np.ndarray, fs: float = 30.0) -> float:
    """Estimate dominant heart rate in BPM via zero-padded real FFT over 0.7-3.0 Hz."""
    clean = signal_failsafe(pulse)
    if np.std(clean) < 1e-12:
        raise ValueError("Pulse signal has no measurable variation")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive and finite")
    if fs <= 6.0:
        raise ValueError("Sampling frequency is too low for the physiological range")

    windowed = clean * np.hanning(len(clean))
    n_fft = max(4096, 1 << (len(clean) - 1).bit_length() + 2)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mags = np.abs(np.fft.rfft(windowed, n=n_fft))

    valid = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(valid):
        raise ValueError("No FFT frequency bins within the physiological range")

    peak_freq = freqs[valid][np.argmax(mags[valid])]
    return float(peak_freq * 60.0)


# ============================================================
# FACIAL LANDMARK TRACKING & ROI MASKING
# ============================================================


def ensure_face_landmarker_model(
    model_path: str | Path,
    auto_download: bool = False,
) -> Path:
    """Validate Face Landmarker task path and download official float16 model if allowed."""
    if not model_path:
        raise ValueError("Model path must be provided")

    resolved = Path(model_path)
    if resolved.is_file():
        return resolved
    if not auto_download:
        raise FileNotFoundError(f"Face Landmarker model not found: {resolved}")

    model_url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.with_suffix(".tmp")
    print(f"Downloading Face Landmarker model to {resolved}...")
    try:
        from urllib.request import urlretrieve

        urlretrieve(model_url, tmp_path)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError("Downloaded model file is empty")
        tmp_path.replace(resolved)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Could not download the Face Landmarker model to {resolved}"
        ) from exc
    return resolved


def create_face_landmarker(
    model_path: str,
    auto_download: bool = False,
    min_detection_confidence: float = 0.5,
):
    """Initialize MediaPipe FaceLandmarker in VIDEO mode (auto-downloading if allowed)."""
    resolved = ensure_face_landmarker_model(model_path, auto_download=auto_download)

    import mediapipe as mp

    base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=min_detection_confidence,
        min_face_presence_confidence=min_detection_confidence,
        min_tracking_confidence=min_detection_confidence,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def smooth_landmark_coordinates(
    landmarks,
    previous_coordinates: np.ndarray | None = None,
    smoothing_factor: float = 0.7,
) -> np.ndarray:
    """Apply temporal Exponential Moving Average (EMA) smoothing to facial landmarks."""
    if not np.isfinite(smoothing_factor) or not 0 < smoothing_factor <= 1:
        raise ValueError("Smoothing factor must be finite and between 0 and 1")

    current = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)
    if not np.all(np.isfinite(current)):
        raise ValueError("Landmark coordinates must be finite")
    if previous_coordinates is None:
        return current

    prev = np.asarray(previous_coordinates, dtype=np.float64)
    if prev.shape != current.shape:
        raise ValueError("Previous and current landmark shapes must be equal")
    return smoothing_factor * current + (1.0 - smoothing_factor) * prev


def get_landmark_points(landmarks, indices, width: int, height: int) -> np.ndarray:
    """Convert normalized landmark coordinates for given indices into int32 pixel coordinates."""
    if isinstance(landmarks, np.ndarray):
        normalized = landmarks[indices]
    else:
        normalized = np.array(
            [[landmarks[idx].x, landmarks[idx].y] for idx in indices], dtype=np.float64
        )
    return (normalized * np.array([width, height])).astype(np.int32)


def calculate_timestamp(frame_index: int, fps: float) -> int:
    """Convert non-negative integer frame index and FPS to millisecond timestamp."""
    if (
        not isinstance(frame_index, (int, np.integer))
        or isinstance(frame_index, (bool, np.bool_))
        or frame_index < 0
    ):
        raise ValueError("Frame index must be a non-negative integer")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and greater than zero")
    return int((frame_index / fps) * 1000)


def erode_roi_mask(roi_mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """Erode a 2D binary ROI mask to exclude mixed boundary/hair pixels."""
    if roi_mask.ndim != 2:
        raise ValueError("ROI mask must be a 2D array")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    if iterations < 1:
        raise ValueError("Iterations must be >= 1")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.erode(roi_mask, kernel, iterations=iterations)


def calculate_lower_cheek_boundary(eye_points: np.ndarray, mouth_points: np.ndarray, ratio: float = 0.55) -> np.ndarray:
    """Interpolate lower cheek anchors vertically between lower eyelids and mouth corners."""
    lower_eye = eye_points[[3, 7]]
    mouth_corners = mouth_points[[0, 1]]
    return np.round(lower_eye + ratio * (mouth_corners - lower_eye)).astype(np.int32)


def create_clipped_roi_mask(
    roi_polygon: np.ndarray,
    face_oval_points: np.ndarray,
    width: int,
    height: int,
    kernel_size: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Rasterize and intersect an ROI polygon with the face oval inside a local bbox."""
    all_pts = np.asarray(roi_polygon, dtype=np.int32)
    x_min = max(0, int(np.min(all_pts[:, 0])))
    y_min = max(0, int(np.min(all_pts[:, 1])))
    x_max = min(width - 1, int(np.max(all_pts[:, 0])))
    y_max = min(height - 1, int(np.max(all_pts[:, 1])))
    if x_min >= x_max or y_min >= y_max:
        raise RuntimeError("ROI bounding box is invalid")

    local_w = x_max - x_min + 1
    local_h = y_max - y_min + 1
    offset = np.array([x_min, y_min], dtype=np.int32)

    local_roi = np.zeros((local_h, local_w), dtype=np.uint8)
    local_face = np.zeros((local_h, local_w), dtype=np.uint8)
    cv2.fillPoly(local_roi, [all_pts - offset], 255)
    cv2.fillPoly(local_face, [np.asarray(face_oval_points, dtype=np.int32) - offset], 255)

    local_mask = erode_roi_mask(cv2.bitwise_and(local_roi, local_face), kernel_size, iterations)
    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y_min:y_max + 1, x_min:x_max + 1] = local_mask
    return full_mask


def _create_cheek_roi_mask(
    landmarks,
    lower_anchor: np.ndarray,
    oval_indices: list[int],
    width: int,
    height: int,
    cheek_indices: tuple[int, ...],
    inner_x_sign: float,
) -> np.ndarray:
    """Construct a cheek ROI polygon clipped to the facial oval and eroded away from boundaries."""
    pts = get_landmark_points(landmarks, list(cheek_indices), width, height)
    inner_eye, lower_lid, outer_eye, outer_upper, outer_lower, inner_lower = pts

    eye_width = float(np.linalg.norm(outer_eye - inner_eye))
    eye_dir = outer_eye - inner_eye
    down = np.array([-eye_dir[1], eye_dir[0]], dtype=np.float64)
    down_norm = float(np.linalg.norm(down))
    if down_norm < 1e-6:
        raise RuntimeError("Invalid downward direction: zero-length vector")
    down /= down_norm
    if down[1] < 0:
        down *= -1.0

    upper_offset = down * (eye_width * UPPER_CHEEK_OFFSET_RATIO)
    inner_eye = inner_eye + upper_offset
    lower_lid = lower_lid + upper_offset
    outer_eye = outer_eye + upper_offset
    inner_lower = inner_lower + np.array([
        inner_x_sign * eye_width * INNER_CHEEK_HORIZONTAL_RATIO,
        -eye_width * INNER_CHEEK_VERTICAL_RATIO,
    ])

    polygon = np.array(
        [inner_eye, lower_lid, outer_eye, outer_upper, outer_lower, lower_anchor, inner_lower],
        dtype=np.int32,
    )
    oval_pts = get_landmark_points(landmarks, oval_indices, width, height)
    return create_clipped_roi_mask(polygon, oval_pts, width, height)


def create_left_cheek_roi_mask(
    landmarks, lower_anchor, oval_indices, width: int, height: int
) -> np.ndarray:
    """Construct the subject's left cheek binary ROI mask."""
    return _create_cheek_roi_mask(
        landmarks, lower_anchor, oval_indices, width, height, LEFT_CHEEK_LANDMARKS, +1.0
    )


def create_right_cheek_roi_mask(
    landmarks, lower_anchor, oval_indices, width: int, height: int
) -> np.ndarray:
    """Construct the subject's right cheek binary ROI mask."""
    return _create_cheek_roi_mask(
        landmarks, lower_anchor, oval_indices, width, height, RIGHT_CHEEK_LANDMARKS, -1.0
    )


def create_forehead_roi_mask(
    landmarks, boundaries: dict, width: int, height: int
) -> np.ndarray:
    """Construct the eroded forehead binary ROI mask inset below the hairline."""
    upper_pts = get_landmark_points(landmarks, boundaries["upper"], width, height)
    lower_pts = get_landmark_points(landmarks, boundaries["lower"], width, height)
    direction = np.mean(lower_pts, axis=0) - np.mean(upper_pts, axis=0)
    upper_pts = np.round(upper_pts + 0.18 * direction).astype(np.int32)
    polygon = np.vstack((upper_pts, lower_pts[::-1]))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return erode_roi_mask(mask)


def extract_roi_mean_rgb(rgb_frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute mean [R, G, B] intensity across foreground pixels (mask == 255)."""
    pixels = rgb_frame[mask == 255]
    if len(pixels) == 0:
        raise RuntimeError("ROI mask contains no selected pixels")
    return np.mean(pixels, axis=0)


def _extract_roi_rgb_means(
    rgb_frame: np.ndarray,
    coordinates: np.ndarray,
    width: int,
    height: int,
    include_forehead: bool = False,
    allow_partial: bool = False,
) -> dict[str, np.ndarray]:
    """Extract mean RGB vectors for forehead and cheek skin ROIs from landmarks."""
    eye_pts = get_landmark_points(coordinates, eye_indices, width, height)
    mouth_pts = get_landmark_points(coordinates, mouth_indices, width, height)
    lower_cheek_pts = calculate_lower_cheek_boundary(eye_pts, mouth_pts)

    roi_means: dict[str, np.ndarray] = {}
    nan_vec = np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    for roi_name, mask_fn, anchor in (
        ("left_cheek", create_left_cheek_roi_mask, lower_cheek_pts[1]),
        ("right_cheek", create_right_cheek_roi_mask, lower_cheek_pts[0]),
    ):
        try:
            roi_means[roi_name] = extract_roi_mean_rgb(
                rgb_frame, mask_fn(coordinates, anchor, face_oval_indices, width, height)
            )
        except RuntimeError:
            if not allow_partial:
                raise
            roi_means[roi_name] = nan_vec.copy()

    if include_forehead:
        try:
            roi_means["forehead"] = extract_roi_mean_rgb(
                rgb_frame, create_forehead_roi_mask(coordinates, forehead_boundaries, width, height)
            )
        except RuntimeError:
            if not allow_partial:
                raise
            roi_means["forehead"] = nan_vec.copy()

    return roi_means


# ============================================================
# VIDEO EXTRACTION & RGB SIGNAL CACHING
# ============================================================


def extract_video_rgb_signals(
    video_path: str | Path,
    model_path: str | Path,
    *,
    landmarker_reset_interval: int | None = 500,
):
    """Extract cheek RGB/motion, refreshing MediaPipe every 500 frames by default.

    Refreshing preserves EMA coordinates and timestamps. Use ``None`` to disable
    the refresh when comparing fresh extractions against older runs.
    """
    if landmarker_reset_interval is not None and (
        isinstance(landmarker_reset_interval, (bool, np.bool_))
        or not isinstance(landmarker_reset_interval, (int, np.integer))
        or landmarker_reset_interval <= 0
    ):
        raise ValueError("landmarker_reset_interval must be a positive integer or None")
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    landmarker = None
    raw_rgb, smoothed_rgb, raw_motion, smoothed_motion = [], [], [], []
    prev_raw = prev_smoothed = None
    last_ts = -1
    frame_idx = 0

    try:
        landmarker = create_face_landmarker(model_path, auto_download=True)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if (
                landmarker_reset_interval is not None
                and frame_idx > 0
                and frame_idx % landmarker_reset_interval == 0
            ):
                try:
                    landmarker.close()
                finally:
                    landmarker = None
                landmarker = create_face_landmarker(model_path, auto_download=True)

            ts = max(calculate_timestamp(frame_idx, fps), last_ts + 1)
            last_ts = ts
            frame_idx += 1

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                h, w, _ = rgb.shape
                raw_coords = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float64)
                smooth_coords = smooth_landmark_coordinates(lms, prev_smoothed, smoothing_factor=0.7)

                if prev_raw is not None:
                    raw_motion.append(float(np.mean(np.linalg.norm(raw_coords - prev_raw, axis=1))))
                    smoothed_motion.append(
                        float(np.mean(np.linalg.norm(smooth_coords - prev_smoothed, axis=1)))
                    )
                prev_raw = raw_coords
                prev_smoothed = smooth_coords

                try:
                    s_rois = _extract_roi_rgb_means(rgb, smooth_coords, w, h, False, False)
                    r_rois = _extract_roi_rgb_means(rgb, raw_coords, w, h, False, False)
                    raw_rgb.append(np.mean([r_rois["left_cheek"], r_rois["right_cheek"]], axis=0))
                    smoothed_rgb.append(np.mean([s_rois["left_cheek"], s_rois["right_cheek"]], axis=0))
                except RuntimeError:
                    raw_rgb.append([np.nan, np.nan, np.nan])
                    smoothed_rgb.append([np.nan, np.nan, np.nan])
            else:
                prev_raw = prev_smoothed = None
                raw_rgb.append([np.nan, np.nan, np.nan])
                smoothed_rgb.append([np.nan, np.nan, np.nan])
    finally:
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cap.release()

    if not raw_rgb:
        raise RuntimeError("No frames were processed")

    return (
        np.asarray(raw_rgb, dtype=np.float64),
        np.asarray(smoothed_rgb, dtype=np.float64),
        raw_motion,
        smoothed_motion,
        fps,
    )


def extract_multi_roi_rgb_signals(
    video_path: str,
    model_path: str,
    max_frames: int | None = None,
    target_height: int | None = 720,
    auto_download: bool = True,
    min_detection_confidence: float = 0.35,
) -> dict:
    """Extract independent smoothed RGB traces for forehead, left cheek, and right cheek."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid video FPS: {fps}")

    landmarker = None
    roi_names = ("forehead", "left_cheek", "right_cheek")
    roi_traces = {name: [] for name in roi_names}
    nan_vec = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    frame_index = 0
    last_ts = -1
    prev_coords = None

    try:
        landmarker = create_face_landmarker(
            model_path,
            auto_download=auto_download,
            min_detection_confidence=min_detection_confidence,
        )
        while max_frames is None or frame_index < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if target_height is not None and frame.shape[0] > target_height:
                scale = target_height / float(frame.shape[0])
                new_w = max(1, int(round(frame.shape[1] * scale)))
                frame = cv2.resize(frame, (new_w, target_height), interpolation=cv2.INTER_AREA)

            ts = max(calculate_timestamp(frame_index, fps), last_ts + 1)
            last_ts = ts
            frame_index += 1

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            if res.face_landmarks:
                h, w, _ = rgb.shape
                smoothed = smooth_landmark_coordinates(
                    res.face_landmarks[0], prev_coords, smoothing_factor=0.7
                )
                prev_coords = smoothed
                means = _extract_roi_rgb_means(
                    rgb, smoothed, w, h, include_forehead=True, allow_partial=True
                )
                for name in roi_names:
                    roi_traces[name].append(means[name])
            else:
                prev_coords = None
                for name in roi_names:
                    roi_traces[name].append(nan_vec)
    finally:
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cap.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames were processed for video: {video_path}")

    return {
        "forehead": np.asarray(roi_traces["forehead"], dtype=np.float64),
        "left_cheek": np.asarray(roi_traces["left_cheek"], dtype=np.float64),
        "right_cheek": np.asarray(roi_traces["right_cheek"], dtype=np.float64),
        "fps": fps,
        "num_frames": frame_index,
    }


def get_cache_path(video_path: str, model_path: str) -> Path:
    """Compute deterministic cache file path for single-trace video RGB extraction."""
    v = Path(video_path).resolve()
    m = Path(model_path).resolve()
    key = hashlib.sha256(f"{v}|{m}".encode("utf-8")).hexdigest()[:16]
    return Path("cache/rgb_signals") / f"{key}.npz"


def _index_rppg_rgb_cache(rgb_cache_dir: str | Path | None) -> dict[int, Path]:
    """Index portable M1 caches by video size without relying on machine paths.

    Older minimal benchmark entries remain readable; explicit schema versions
    must match v3. Ambiguous sizes and unfinished atomic writes are ignored.
    """
    index: dict[int, Path] = {}
    ambiguous: set[int] = set()
    if rgb_cache_dir is None:
        return index
    root = Path(rgb_cache_dir)
    if not root.is_dir():
        return index
    for npz_path in sorted(root.glob("*.npz")):
        if npz_path.name.endswith(".tmp.npz"):
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as cached:
                if not all(key in cached for key in ("video_size", "smoothed_rgb_signals", "fps")):
                    continue
                if "cache_version" in cached and cached["cache_version"].item() != CACHE_VERSION:
                    continue
                video_size = int(cached["video_size"].item())
                if video_size <= 0 or video_size in ambiguous:
                    continue
                if video_size in index:
                    del index[video_size]
                    ambiguous.add(video_size)
                else:
                    index[video_size] = npz_path
        except (OSError, ValueError, KeyError, TypeError, OverflowError, EOFError, zipfile.BadZipFile):
            continue
    return index


def _read_rgb_cache_arrays(cached):
    """Load and validate the existing v3 RGB/motion payload, allowing short NaN gaps."""
    raw_rgb = cached["raw_rgb_signals"].copy()
    smooth_rgb = cached["smoothed_rgb_signals"].copy()
    raw_mot = cached["raw_motion"].copy()
    smooth_mot = cached["smoothed_motion"].copy()
    fps = float(cached["fps"].item())

    if (
        raw_rgb.ndim != 2
        or raw_rgb.shape[1] != 3
        or smooth_rgb.shape != raw_rgb.shape
        or raw_rgb.shape[0] == 0
        or not np.issubdtype(raw_rgb.dtype, np.number)
        or not np.issubdtype(smooth_rgb.dtype, np.number)
        or np.any(np.isinf(raw_rgb))
        or np.any(np.isinf(smooth_rgb))
        or raw_mot.ndim != 1
        or smooth_mot.shape != raw_mot.shape
        or not np.all(np.isfinite(raw_mot))
        or not np.all(np.isfinite(smooth_mot))
        or not np.isfinite(fps)
        or fps <= 0
    ):
        return None
    return raw_rgb, smooth_rgb, raw_mot, smooth_mot, fps


def load_cached_rgb_signals(video_path: str, model_path: str):
    """Load validated cached single-trace RGB & motion arrays, or return None on miss."""
    v = Path(video_path).resolve()
    m = Path(model_path).resolve()
    cache_path = get_cache_path(str(v), str(m))
    try:
        if not cache_path.exists() or not v.exists() or not m.exists():
            return None
        with np.load(cache_path, allow_pickle=False) as c:
            if (
                c["cache_version"].item() != CACHE_VERSION
                or c["video_size"].item() != v.stat().st_size
                or c["video_mtime"].item() != v.stat().st_mtime_ns
                or c["model_size"].item() != m.stat().st_size
                or c["model_mtime"].item() != m.stat().st_mtime_ns
            ):
                return None

            return _read_rgb_cache_arrays(c)
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        return None


def save_cached_rgb_signals(
    video_path: str,
    model_path: str,
    raw_rgb_signals: np.ndarray,
    smoothed_rgb_signals: np.ndarray,
    raw_motion: np.ndarray,
    smoothed_motion: np.ndarray,
    fps: float,
) -> None:
    """Atomically save single-trace RGB signals and motion statistics to disk cache."""
    v = Path(video_path).resolve()
    m = Path(model_path).resolve()
    cache_path = get_cache_path(str(v), str(m))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.tmp.npz")
    try:
        np.savez(
            tmp_path,
            cache_version=CACHE_VERSION,
            video_size=v.stat().st_size,
            video_mtime=v.stat().st_mtime_ns,
            model_size=m.stat().st_size,
            model_mtime=m.stat().st_mtime_ns,
            raw_rgb_signals=raw_rgb_signals,
            smoothed_rgb_signals=smoothed_rgb_signals,
            raw_motion=raw_motion,
            smoothed_motion=smoothed_motion,
            fps=fps,
        )
        tmp_path.replace(cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def get_video_rgb_signals(
    video_path: str | Path,
    model_path: str | Path,
    rgb_cache_dir: str | Path | None = None,
):
    """Use a local fingerprint cache, an optional portable v3 cache, or extraction.

    Portable entries match the source byte size; machine-specific mtimes and
    model paths are intentionally ignored. They are read without modification.
    """
    cached = load_cached_rgb_signals(video_path, model_path)
    if cached is not None:
        return cached
    if rgb_cache_dir is not None:
        video_size = Path(video_path).stat().st_size
        cache_path = _index_rppg_rgb_cache(rgb_cache_dir).get(video_size)
        if cache_path is not None:
            try:
                with np.load(cache_path, allow_pickle=False) as portable:
                    if (
                        portable["cache_version"].item() == CACHE_VERSION
                        and portable["video_size"].item() == video_size
                    ):
                        cached = _read_rgb_cache_arrays(portable)
                if cached is not None:
                    return cached
            except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
                pass
    extracted = extract_video_rgb_signals(video_path, model_path)
    save_cached_rgb_signals(video_path, model_path, *extracted)
    return extracted


# ============================================================
# GROUND-TRUTH EVALUATION (UBFC-rPPG)
# ============================================================


def load_ubfc_ground_truth(ground_truth_path: str | Path):
    """Load 4-column comma-separated UBFC Dataset 1 gtdump.xmp -> (ts_sec, hr_bpm, raw)."""
    try:
        gt = np.loadtxt(ground_truth_path, delimiter=",", ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load UBFC ground-truth file: {ground_truth_path}") from exc

    if gt.ndim != 2 or gt.shape[1] != 4:
        raise ValueError(
            "UBFC Dataset 1 ground truth must contain exactly four "
            "comma-separated columns: timestamp, HR, SpO2, and PPG"
        )
    if gt.shape[0] < 2 or not np.all(np.isfinite(gt)):
        raise ValueError("Ground-truth data must have >= 2 finite samples")

    timestamps_ms = gt[:, GROUND_TRUTH_TIMESTAMP_COLUMN]
    reference_hr = gt[:, GROUND_TRUTH_HR_COLUMN]
    if np.any(np.diff(timestamps_ms) <= 0) or np.any(reference_hr <= 0):
        raise ValueError("Ground-truth timestamps must increase and HR must be positive")

    return (timestamps_ms - timestamps_ms[0]) / 1000.0, reference_hr, gt


def evaluate_hr_methods(
    pulse_signals: dict[str, np.ndarray],
    video_timestamps: np.ndarray,
    ground_truth_timestamps: np.ndarray,
    reference_hr: np.ndarray,
    overlap_duration: float,
    window_sec: float = 15.0,
    step_sec: float = 5.0,
) -> dict[str, dict]:
    """Compare Green, CHROM, and POS FFT heart-rate estimates against reference HR."""
    v_ts = np.asarray(video_timestamps, dtype=np.float64)
    gt_ts = np.asarray(ground_truth_timestamps, dtype=np.float64)
    ref_hr = np.asarray(reference_hr, dtype=np.float64)

    if v_ts.ndim != 1 or len(v_ts) < 2:
        raise ValueError("Video timestamps must be a 1D array with at least two samples")
    if gt_ts.ndim != 1 or len(gt_ts) == 0 or ref_hr.shape != gt_ts.shape:
        raise ValueError("Reference heart rate must match ground-truth timestamps")
    if not (np.all(np.isfinite(v_ts)) and np.all(np.isfinite(gt_ts)) and np.all(np.isfinite(ref_hr))):
        raise ValueError("Timestamps and reference heart rates must be finite")

    v_dt = np.diff(v_ts)
    if np.any(v_dt <= 0) or np.any(np.diff(gt_ts) <= 0):
        raise ValueError("Video and ground-truth timestamps must be strictly increasing")
    if not np.allclose(v_dt, v_dt[0], rtol=1e-3, atol=1e-6):
        raise ValueError("Video timestamps must have a consistent sampling interval")
    if not np.isfinite(overlap_duration) or overlap_duration <= 0:
        raise ValueError("Overlap duration must be positive and finite")
    if not np.isfinite(window_sec) or window_sec <= 0 or not np.isfinite(step_sec) or step_sec <= 0:
        raise ValueError("Evaluation window and step durations must be positive and finite")

    fs = float(1.0 / v_dt[0])
    validated_pulses = {}
    for name in ("Green", "CHROM", "POS"):
        if name not in pulse_signals:
            raise ValueError(f"Missing pulse signal for {name}")
        sig = signal_failsafe(pulse_signals[name])
        if len(sig) != len(v_ts):
            raise ValueError(f"{name} pulse length must match the video timestamp length")
        validated_pulses[name] = sig

    edge_margin = 2.0
    results = {name: [] for name in ("Green", "CHROM", "POS")}
    win_start = edge_margin
    win_limit = overlap_duration - edge_margin

    while win_start + window_sec <= win_limit:
        win_stop = win_start + window_sec
        v_mask = (v_ts >= win_start) & (v_ts < win_stop)
        gt_mask = (gt_ts >= win_start) & (gt_ts < win_stop)
        if np.sum(v_mask) < 2 or np.sum(gt_mask) == 0:
            win_start += step_sec
            continue

        ref_bpm = float(np.mean(ref_hr[gt_mask]))
        for name, pulse in validated_pulses.items():
            est_bpm = estimate_bpm_fft(pulse[v_mask], fs=fs)
            results[name].append((win_start, ref_bpm, est_bpm))
        win_start += step_sec

    summary: dict[str, dict] = {}
    for name, rows in results.items():
        if not rows:
            raise ValueError(f"No evaluation windows available for {name}")
        refs = np.array([r[1] for r in rows], dtype=np.float64)
        preds = np.array([r[2] for r in rows], dtype=np.float64)
        errs = preds - refs
        corr = (
            np.nan
            if (len(refs) < 2 or np.std(refs) == 0 or np.std(preds) == 0)
            else float(np.corrcoef(refs, preds)[0, 1])
        )
        summary[name] = {
            "windows": len(rows),
            "mae": float(np.mean(np.abs(errs))),
            "rmse": float(np.sqrt(np.mean(errs ** 2))),
            "mean_error": float(np.mean(errs)),
            "correlation": corr,
        }

    return summary


def evaluate_ubfc_clip(
    video_path: str | Path,
    model_path: str | Path,
    ground_truth_path: str | Path,
    rgb_cache_dir: str | Path | None = None,
) -> dict:
    """Evaluate UBFC heart rate, optionally reusing portable cache/rgb_signals traces."""
    gt_ts, ref_hr, _ = load_ubfc_ground_truth(ground_truth_path)
    _, smoothed_rgb, _, _, fps = get_video_rgb_signals(
        video_path, model_path, rgb_cache_dir=rgb_cache_dir
    )
    processed = interpolate_missing_rgb(smoothed_rgb, max_gap=5)
    video_ts = np.arange(len(processed), dtype=np.float64) / fps
    overlap = float(min(video_ts[-1], gt_ts[-1]))
    if overlap <= 0:
        raise ValueError("Video and ground-truth recordings have no positive time overlap")

    pulses = {
        "Green": extract_green(processed, fs=fps),
        "CHROM": extract_chrom(processed, fs=fps),
        "POS": extract_pos(processed, fs=fps),
    }
    return evaluate_hr_methods(pulses, video_ts, gt_ts, ref_hr, overlap)


if __name__ == "__main__":
    summary = evaluate_ubfc_clip(
        "data/ubfc_rppg/6-gt/vid.avi",
        "models/face_landmarker.task",
        "data/ubfc_rppg/6-gt/gtdump.xmp",
    )
    for alg, metrics in summary.items():
        print(f"{alg}: MAE={metrics['mae']:.2f} BPM | RMSE={metrics['rmse']:.2f} BPM")
