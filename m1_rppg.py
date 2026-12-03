"""
Milestone 1: rPPG Pulse Extraction & Validation (UBFC-rPPG).

Implements:
- 4th-order zero-phase Butterworth bandpass filtering (0.7-3.0 Hz).
- Green, CHROM, and POS pulse extraction algorithms.
- FFT spectral peak BPM estimation.
- Heart rate evaluation against ground truth.
"""

from __future__ import annotations


# ============================================================
# REQUIRED MEDIA PIPE MODEL
# ============================================================

"""
CardioBreak requires the MediaPipe Face Landmarker model.

Download:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

Place it at:
models/face_landmarker.task
"""


# ============================================================
# IMPORTS
# ============================================================

import numpy as np
from scipy import signal
import cv2
import hashlib
import matplotlib.pyplot as plt

from pathlib import Path
import zipfile


try:
    from signal_quality_tests import (
        test_rgb_signal_shapes,
        test_rgb_signal_correlation,
        test_rgb_frame_variation,
        test_landmark_smoothing,
        test_missing_rgb_frames,
        test_missing_rgb_gaps,
        plot_reference_heart_rate,
    )
    SIGNAL_QUALITY_TESTS_AVAILABLE = True

except ModuleNotFoundError as exc:
    if exc.name != "signal_quality_tests":
        raise

    # Keep signal-processing functions usable when the optional quality-test
    # module is not present in the current environment.
    test_rgb_signal_shapes = None
    test_rgb_signal_correlation = None
    test_rgb_frame_variation = None
    test_landmark_smoothing = None
    test_missing_rgb_frames = None
    test_missing_rgb_gaps = None
    plot_reference_heart_rate = None
    SIGNAL_QUALITY_TESTS_AVAILABLE = False


# ============================================================
# GLOBAL LANDMARKS AND CONFIGURATION
# ============================================================

face_oval_indices = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

eye_indices = [
    33, 133, 159, 145,
    362, 263, 386, 374
]

mouth_indices = [
    61, 291,
    13, 14
]

forehead_boundaries = {
    "upper": [103, 67, 109, 10, 338, 297, 332],
    "lower": [71, 68, 104, 69, 108, 337, 299, 333]
}

UPPER_CHEEK_OFFSET_RATIO = 0.36
INNER_CHEEK_HORIZONTAL_RATIO = 0.12
INNER_CHEEK_VERTICAL_RATIO = 0.08

CACHE_VERSION = 3

# UBFC-rPPG Dataset 1 gtdump.xmp columns:
# timestamp (ms), heart rate (BPM), SpO2 (%), and raw PPG.
GROUND_TRUTH_TIMESTAMP_COLUMN = 0
GROUND_TRUTH_HR_COLUMN = 1
GROUND_TRUTH_SPO2_COLUMN = 2
GROUND_TRUTH_PPG_COLUMN = 3


# ============================================================
# INPUT VALIDATION AND SETUP HELPERS
# ============================================================

"""
Validates RGB traces and the sampling frequency.

This function:
- Converts RGB traces into a float64 NumPy array.
- Checks that the input has the expected (N, 3) shape.
- Rejects empty RGB traces.
- Rejects NaN and infinite values.
- Validates the sampling frequency.

Returns the validated RGB traces.
"""
def validate_rgb_traces(rgb_traces, fs):

    rgb_traces = np.asarray(rgb_traces, dtype=np.float64)

    if rgb_traces.ndim != 2 or rgb_traces.shape[1] != 3:
        raise ValueError(
            "RGB traces must have shape (N, 3)"
        )

    if rgb_traces.shape[0] == 0:
        raise ValueError(
            "RGB traces cannot be empty"
        )

    if not np.all(np.isfinite(rgb_traces)):
        raise ValueError(
            "RGB traces cannot contain NaN or infinite values"
        )

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(
            "Sampling Frequency must be a positive finite number"
        )

    return rgb_traces


"""
Calculates the required padding length for second-order-section filtering.

The calculation accounts for the number of filter sections
and any zero coefficients in the SOS representation.

Returns the required padding length.
"""
def padlen_calculation(sos):

    pad_length = 3 * (
        2 * len(sos) + 1
        - min(
            (sos[:, 2] == 0).sum(),
            (sos[:, 5] == 0).sum()
        )
    )

    return pad_length


"""
Validates a one-dimensional signal before signal processing.

This function:
- Converts the input into a float64 NumPy array.
- Checks that the signal is one-dimensional.
- Rejects empty signals.
- Rejects NaN and infinite values.

Returns the validated signal.
"""
def signal_failsafe(sig):

    sig = np.asarray(sig, dtype=np.float64)

    if sig.ndim != 1:
        raise ValueError("Signal must be a 1D array")

    if len(sig) == 0:
        raise ValueError("Signal cannot be empty")

    if not np.all(np.isfinite(sig)):
        raise ValueError("Signal cannot contain NaN or infinite values")

    return sig


"""
Interpolates short gaps containing missing RGB measurements.

This function:
- Validates the RGB input and maximum allowed gap.
- Identifies consecutive missing-frame gaps.
- Rejects gaps exceeding the configured limit.
- Rejects missing gaps at video boundaries.
- Interpolates each RGB channel independently.
- Verifies that the resulting RGB traces contain finite values.

Returns a copy of the interpolated RGB traces.
"""
def interpolate_missing_rgb(
    rgb_traces: np.ndarray,
    max_gap: int = 5
) -> np.ndarray:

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

    rgb_traces = rgb_traces.astype(np.float64, copy=True)

    missing_frames = np.any(~np.isfinite(rgb_traces), axis=1)

    if not np.any(missing_frames):
        return rgb_traces

    missing_indices = np.where(missing_frames)[0]

    # Identify consecutive missing-frame gaps.
    gaps = []
    gap_start = missing_indices[0]
    gap_end = missing_indices[0]

    for index in missing_indices[1:]:

        if index == gap_end + 1:
            gap_end = index

        else:
            gaps.append((gap_start, gap_end))
            gap_start = index
            gap_end = index

    gaps.append((gap_start, gap_end))

    # Reject gaps that exceed the configured limit.
    for start, end in gaps:

        gap_length = end - start + 1

        if gap_length > max_gap:
            raise ValueError(
                f"Missing RGB gap at frames {start}-{end} "
                f"exceeds maximum allowed gap of {max_gap} frames"
            )

        # Interpolation requires valid frames on both sides.
        if start == 0 or end == len(rgb_traces) - 1:
            raise ValueError(
                f"Cannot interpolate missing RGB gap at frames {start}-{end}: "
                "missing boundary frames have no neighbors on both sides"
            )

    # Interpolate each RGB channel independently.
    frame_indices = np.arange(len(rgb_traces))

    for channel in range(3):

        valid_frames = np.isfinite(rgb_traces[:, channel])

        rgb_traces[~valid_frames, channel] = np.interp(
            frame_indices[~valid_frames],
            frame_indices[valid_frames],
            rgb_traces[valid_frames, channel]
        )

    if not np.all(np.isfinite(rgb_traces)):
        raise ValueError("RGB interpolation produced non-finite values")

    return rgb_traces


# ============================================================
# SIGNAL PROCESSING AND PULSE EXTRACTION
# ============================================================

"""
Applies a 4th-order zero-phase Butterworth bandpass filter.

SciPy's bandpass transformation doubles the prototype order. Therefore,
this function uses a 2nd-order prototype to produce a 4th-order bandpass.

This function:
- Validates the sampling frequency and frequency range.
- Validates the input signal.
- Removes the linear trend from the signal.
- Constructs a Butterworth bandpass filter.
- Calculates the required padding length.
- Rejects signals that are too short for filtering.
- Applies zero-phase filtering using SOS representation.

Returns the filtered pulse signal.
"""
def filter_rppg(
    sig: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 3.0
) -> np.ndarray:

    if fs <= 0 or not np.isfinite(fs):
        raise ValueError("Sampling frequency must be positive")

    if not (0 < low_hz < high_hz < fs / 2):
        raise ValueError("Invalid frequency range for the given sampling frequency")

    sig = signal_failsafe(sig)
    sig = signal.detrend(sig, type="linear")

    # A bandpass transformation doubles the prototype order in SciPy.
    # N=2 therefore produces the required 4th-order bandpass filter.
    sos = signal.butter(
        2,
        [low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    padlen = padlen_calculation(sos)

    if len(sig) <= padlen:
        raise ValueError(
            "Signal is too short for zero-phase filtering"
        )

    filtered = signal.sosfiltfilt(sos, sig)

    return filtered


"""
Extracts a pulse signal using the green channel.

This function:
- Validates the RGB traces and sampling frequency.
- Selects the green channel.
- Applies the rPPG bandpass filter.

Returns the filtered green-channel pulse signal.
"""
def extract_green(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 3.0
) -> np.ndarray:

    rgb_traces = validate_rgb_traces(rgb_traces, fs)

    green = rgb_traces[:, 1]
    pulse = filter_rppg(green, fs, low_hz=low_hz, high_hz=high_hz)

    return pulse


"""
Extracts a pulse signal using the CHROM algorithm.

This function:
- Validates the RGB traces and window duration.
- Divides the RGB traces into overlapping windows.
- Normalizes each RGB channel by its temporal window mean.
- Calculates the CHROM Xs and Ys chrominance signals.
- Estimates the alpha weighting factor for each window.
- Reconstructs the pulse using overlapping window contributions.
- Applies the rPPG bandpass filter.

Returns the filtered CHROM pulse signal.
"""
def extract_chrom(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    filter_chrom_components: bool = True,
) -> np.ndarray:

    rgb_traces = validate_rgb_traces(rgb_traces, fs)

    if not np.isfinite(win_sec) or win_sec <= 0:
        raise ValueError("Window duration must be positive and finite")

    win_samples = int(round(win_sec * fs))

    if win_samples < 2:
        raise ValueError("CHROM window is too short")

    if len(rgb_traces) < win_samples:
        raise ValueError("Video is too short for a CHROM window")

    step = win_samples // 2

    if step <= 0:
        raise ValueError("Step must be positive")

    pulse_sum = np.zeros(len(rgb_traces))
    weight_sum = np.zeros(len(rgb_traces))

    starts = list(range(0, len(rgb_traces) - win_samples + 1, step))

    last_start = len(rgb_traces) - win_samples

    if starts[-1] != last_start:
        starts.append(last_start)

    # Use a Hann window with nonzero endpoints so the first and last
    # samples are included in the overlap-add reconstruction.
    hanning_win = np.hanning(win_samples + 2)[1:-1]

    for start in starts:

        end = start + win_samples
        window = rgb_traces[start:end]

        mean_rgb = np.mean(window, axis=0)

        if np.any(np.abs(mean_rgb) < 1e-8):
            raise ValueError("RGB channel mean is too close to zero")

        norm_win = window / mean_rgb

        R = norm_win[:, 0]
        G = norm_win[:, 1]
        B = norm_win[:, 2]

        Xs = 3 * R - 2 * G
        Ys = 1.5 * R + G - 1.5 * B

        Xs = signal.detrend(Xs, type="linear")
        Ys = signal.detrend(Ys, type="linear")

        # Filter both chrominance signals before calculating alpha.
        Xs_filtered = filter_rppg(Xs, fs)
        Ys_filtered = filter_rppg(Ys, fs)

        std_Ys = np.std(Ys_filtered)

        if std_Ys < 1e-8:
            alpha = 0.0
        else:
            alpha = np.std(Xs_filtered) / std_Ys

        if filter_chrom_components:
            window_pulse = Xs_filtered - alpha * Ys_filtered
        else:
            window_pulse = Xs - alpha * Ys

        window_pulse -= np.mean(window_pulse)

        pulse_sum[start:end] += window_pulse * hanning_win
        weight_sum[start:end] += hanning_win

    if np.any(weight_sum <= 0):
        raise ValueError("Some frames were not covered by CHROM windows")

    pulse = pulse_sum / weight_sum

    return filter_rppg(pulse, fs, low_hz=low_hz, high_hz=high_hz)

"""
Extracts a pulse signal using the POS algorithm.

This function:
- Validates the RGB traces and window duration.
- Divides the RGB traces into overlapping windows.
- Normalizes the RGB channels within each window.
- Calculates the POS S1 and S2 signals.
- Estimates the alpha weighting factor.
- Removes the mean from each reconstructed window pulse.
- Reconstructs the pulse using overlapping window contributions.
- Applies the rPPG bandpass filter.

Returns the filtered POS pulse signal.
"""
def extract_pos(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.0
) -> np.ndarray:

    rgb_traces = validate_rgb_traces(rgb_traces, fs)

    if not np.isfinite(win_sec) or win_sec <= 0:
        raise ValueError("Window duration must be positive and finite")

    win_samples = int(round(win_sec * fs))

    if win_samples < 2:
        raise ValueError("POS window is too short")

    if len(rgb_traces) < win_samples:
        raise ValueError("Video is too short for a POS window")

    step = win_samples // 2

    if step <= 0:
        raise ValueError("Step must be positive")

    pulse_sum = np.zeros(len(rgb_traces))
    weight_sum = np.zeros(len(rgb_traces))

    starts = list(range(0, len(rgb_traces) - win_samples + 1, step))

    last_start = len(rgb_traces) - win_samples

    if starts[-1] != last_start:
        starts.append(last_start)

    hanning_win = np.hanning(win_samples + 2)[1:-1]

    for start in starts:

        end = start + win_samples
        window = rgb_traces[start:end]

        mean_rgb = np.mean(window, axis=0)

        if np.any(np.abs(mean_rgb) < 1e-8):
            raise ValueError("RGB channel mean is too close to zero")

        norm_win = (window / mean_rgb) - 1

        R = norm_win[:, 0]
        G = norm_win[:, 1]
        B = norm_win[:, 2]

        S1 = G - B
        S2 = -2 * R + G + B

        std_S1 = np.std(S1)
        std_S2 = np.std(S2)

        if std_S2 < 1e-8:
            alpha = 0.0
        else:
            alpha = std_S1 / std_S2

        window_pulse = S1 + alpha * S2

        window_pulse -= np.mean(window_pulse)

        # Normalize each reconstructed window to unit variance.
        std_w = np.std(window_pulse)

        if std_w > 1e-8:
            window_pulse /= std_w

        # Accumulate every window using Hann weighting.
        pulse_sum[start:end] += window_pulse * hanning_win
        weight_sum[start:end] += hanning_win

    if np.any(weight_sum <= 0):
        raise ValueError("Some frames were not covered by POS windows")

    pulse = pulse_sum / weight_sum

    return filter_rppg(pulse, fs, low_hz=low_hz, high_hz=high_hz)

"""
Estimates heart rate using the dominant FFT frequency.

This function:
- Validates the input pulse signal and sampling frequency.
- Applies a Hann window to reduce spectral leakage.
- Performs a zero-padded real FFT.
- Restricts the search to the physiological frequency range.
- Identifies the dominant frequency.
- Converts the frequency from Hz to BPM.

Returns the estimated heart rate as a float.
"""
def estimate_bpm_fft(
    pulse: np.ndarray,
    fs: float = 30.0
) -> float:

    pulse = signal_failsafe(pulse)

    if np.std(pulse) < 1e-12:
        raise ValueError("Pulse signal has no measurable variation")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive and finite")

    if fs <= 6.0:
        raise ValueError("Sampling frequency is too low for the physiological range")

    window = np.hanning(len(pulse))
    windowed_pulse = pulse * window

    n_fft = max(4096, 1 << (len(pulse) - 1).bit_length() + 2)

    frequencies = np.fft.rfftfreq(n_fft, d=1/fs)
    magnitudes = np.abs(np.fft.rfft(windowed_pulse, n=n_fft))

    valid = (frequencies >= 0.7) & (frequencies <= 3.0)

    if not np.any(valid):
        raise ValueError("No FFT frequency bins within the physiological range")

    valid_frequencies = frequencies[valid]
    valid_magnitudes = magnitudes[valid]

    peak_index = np.argmax(valid_magnitudes)
    peak_frequency = valid_frequencies[peak_index]

    bpm = peak_frequency * 60

    return float(bpm)



# def inspect_fft_peaks(
#     pulse: np.ndarray,
#     fs: float,
#     reference_bpm: float,
#     top_n: int = 5
# ):

#     pulse = signal_failsafe(pulse)

#     window = np.hanning(len(pulse))
#     windowed_pulse = pulse * window

#     n_fft = max(4096, 1 << (len(pulse) - 1).bit_length() + 2)

#     frequencies = np.fft.rfftfreq(n_fft, d=1/fs)
#     magnitudes = np.abs(np.fft.rfft(windowed_pulse, n=n_fft))

#     valid = (frequencies >= 0.7) & (frequencies <= 3.0)

#     valid_frequencies = frequencies[valid]
#     valid_magnitudes = magnitudes[valid]

#     # Identify distinct local spectral peaks.
#     peak_indices, _ = signal.find_peaks(valid_magnitudes)

#     # Sort local peaks by magnitude, strongest first.
#     sorted_indices = peak_indices[
#         np.argsort(valid_magnitudes[peak_indices])[::-1]
#     ]

#     # Find the FFT bin closest to the reference heart rate.
#     reference_frequency = reference_bpm / 60.0

#     reference_index = np.argmin(
#         np.abs(valid_frequencies - reference_frequency)
#     )


#     # Find the local spectral peak closest to the reference frequency.
#     closest_peak_index = peak_indices[
#         np.argmin(
#             np.abs(
#                 valid_frequencies[peak_indices] - reference_frequency
#             )
#         )
#     ]

#     closest_peak_frequency = valid_frequencies[closest_peak_index]
#     closest_peak_bpm = closest_peak_frequency * 60
#     closest_peak_magnitude = valid_magnitudes[closest_peak_index]

#     strongest_peak_index = sorted_indices[0]

#     strongest_peak_frequency = valid_frequencies[strongest_peak_index]
#     strongest_peak_bpm = strongest_peak_frequency * 60
#     strongest_peak_magnitude = valid_magnitudes[strongest_peak_index]

#     frequency_difference = abs(
#         strongest_peak_bpm - closest_peak_bpm
#     )

#     magnitude_ratio = (
#         strongest_peak_magnitude / closest_peak_magnitude
#         if closest_peak_magnitude > 0
#         else np.nan
#     )

#     print("\nSTRONGEST PEAK VS REFERENCE-NEAREST PEAK")

#     print(
#         f"Strongest peak: {strongest_peak_bpm:.2f} BPM | "
#         f"Magnitude: {strongest_peak_magnitude:.4f}"
#     )

#     print(
#         f"Closest local peak: {closest_peak_bpm:.2f} BPM | "
#         f"Magnitude: {closest_peak_magnitude:.4f}"
#     )

#     print(
#         f"Distance between peaks: {frequency_difference:.2f} BPM"
#     )

#     print(
#         f"Magnitude ratio (strongest / closest): {magnitude_ratio:.3f}"
#     )


#     print("\nFFT PEAK INSPECTION")

#     print("Reference BPM:", reference_bpm)

#     print(
#         "Magnitude near reference:",
#         valid_magnitudes[reference_index]
#     )

#     print(
#         "Frequency near reference:",
#         valid_frequencies[reference_index],
#         "Hz"
#     )

#     print("\nStrongest distinct peaks:")

#     for rank, index in enumerate(sorted_indices[:top_n], start=1):

#         peak_frequency = valid_frequencies[index]
#         peak_bpm = peak_frequency * 60
#         peak_magnitude = valid_magnitudes[index]

#         print(
#             f"{rank}. "
#             f"{peak_bpm:.2f} BPM | "
#             f"{peak_frequency:.4f} Hz | "
#             f"Magnitude: {peak_magnitude:.4f}"
#         )


# ============================================================
# FACE LANDMARKER INITIALIZATION
# ============================================================

"""
Initializes the MediaPipe Face Landmarker.

This function:
- Validates that the model file exists before initialization.
- Lazily imports MediaPipe when needed.
- Configures the model asset location.
- Sets the detector to video running mode.
- Configures the detector to process one face.
- Creates and returns the Face Landmarker object.

Args:
    model_path: Path to the .task model file.

Returns:
    Initialized Face Landmarker object.
"""

def create_face_landmarker(
    model_path,
    auto_download: bool = False,
    min_detection_confidence: float = 0.5,
):

    if not model_path:
        raise ValueError("Model path must be provided")

    resolved_model_path = Path(model_path)

    if not resolved_model_path.is_file():
        if not auto_download:
            raise FileNotFoundError(
                f"Face Landmarker model not found: {resolved_model_path}"
            )

        model_url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/"
            "face_landmarker.task"
        )

        resolved_model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = resolved_model_path.with_suffix(".tmp")

        print("Face Landmarker model not found.")
        print("Downloading model...")

        try:
            from urllib.request import urlretrieve

            urlretrieve(model_url, temporary_path)

            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise RuntimeError("Downloaded model file is empty")

            temporary_path.replace(resolved_model_path)

            print("Face Landmarker model downloaded successfully.")

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()

            raise RuntimeError(
                f"Could not download the Face Landmarker model to "
                f"{resolved_model_path}"
            )

    import mediapipe as mp

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(resolved_model_path)
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=min_detection_confidence,
        min_face_presence_confidence=min_detection_confidence,
        min_tracking_confidence=min_detection_confidence,
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(options)

# ============================================================
# LANDMARK COORDINATE PROCESSING
# ============================================================

"""
Smooths facial landmark coordinates using Exponential Moving Average (EMA).

This function:
- Converts the current landmark coordinates into a NumPy array.
- Validates the smoothing factor.
- Validates the coordinate values.
- Uses the current coordinates directly when no previous coordinates exist.
- Otherwise, combines current and previous coordinates using EMA.

Returns the smoothed landmark coordinates.
"""
def smooth_landmark_coordinates(
    landmarks,
    previous_coordinates=None,
    smoothing_factor=0.7
):

    if not np.isfinite(smoothing_factor) or not 0 < smoothing_factor <= 1:
        raise ValueError("Smoothing factor must be finite and between 0 and 1")

    current_coordinates = np.array(
        [[landmark.x, landmark.y] for landmark in landmarks],
        dtype=np.float64
    )

    if not np.all(np.isfinite(current_coordinates)):
        raise ValueError("Landmark coordinates must be finite")

    if previous_coordinates is None:
        return current_coordinates

    previous_coordinates = np.asarray(
        previous_coordinates,
        dtype=np.float64
    )

    if previous_coordinates.shape != current_coordinates.shape:
        raise ValueError("Previous and current landmark shapes must be equal")

    smoothed_coordinates = (
        smoothing_factor * current_coordinates
        + (1 - smoothing_factor) * previous_coordinates
    )

    return smoothed_coordinates


"""
Converts normalized facial landmark coordinates into pixel coordinates.

This function:
- Accepts either a NumPy array or MediaPipe landmark objects.
- Extracts the requested landmark indices.
- Scales normalized coordinates using frame width and height.
- Converts the resulting pixel coordinates into int32.

Returns the selected landmark points in pixel coordinates.
"""
def get_landmark_points(landmarks, indices, width, height):

    if isinstance(landmarks, np.ndarray):
        normalized_points = landmarks[indices]

    else:
        normalized_points = np.array(
            [
                [landmarks[index].x, landmarks[index].y]
                for index in indices
            ],
            dtype=np.float64
        )

    pixel_points = normalized_points * np.array([width, height])

    return pixel_points.astype(np.int32)


"""
Calculates the timestamp of a video frame in milliseconds.

This function:
- Validates the frame index.
- Validates the video FPS.
- Converts the frame index into elapsed time.

Returns the timestamp as an integer in milliseconds.
"""
def calculate_timestamp(frame_index, fps):

    if (
        not isinstance(frame_index, (int, np.integer))
        or isinstance(frame_index, (bool, np.bool_))
        or frame_index < 0
    ):
        raise ValueError("Frame index must be a non-negative integer")

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and greater than zero")

    timestamp = (frame_index / fps) * 1000

    return int(timestamp)


# ============================================================
# ROI MASK PROCESSING
# ============================================================

"""
Erodes a Region of Interest (ROI) mask.

This function:
- Validates that the mask is two-dimensional.
- Validates the erosion kernel size.
- Validates the number of erosion iterations.
- Creates an elliptical structuring element.
- Applies morphological erosion to the mask.

Returns the eroded ROI mask.
"""
def erode_roi_mask(roi_mask, kernel_size=3, iterations=1):

    if roi_mask.ndim != 2:
        raise ValueError("ROI mask must be a 2D array")

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be an odd number greater than or equal to 3")

    if iterations < 1:
        raise ValueError("Iterations must be atleast 1")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    eroded_mask = cv2.erode(
        roi_mask,
        kernel,
        iterations=iterations
    )

    return eroded_mask


"""
Calculates the lower cheek boundary using eye and mouth landmarks.

This function:
- Selects the lower eye landmarks.
- Selects the mouth corner landmarks.
- Calculates an interpolated boundary using the provided ratio.

Returns the calculated lower cheek boundary as int32 coordinates.
"""
def calculate_lower_cheek_boundary(eye_points, mouth_points, ratio=0.55):

    lower_eye_points = eye_points[[3, 7]]
    mouth_corner_points = mouth_points[[0, 1]]

    lower_boundary = (
        lower_eye_points
        + ratio * (mouth_corner_points - lower_eye_points)
    )

    return np.round(lower_boundary).astype(np.int32)


def create_clipped_roi_mask(
    roi_polygon,
    face_oval_points,
    width,
    height,
    kernel_size=3,
    iterations=1
):
    """
    Rasterizes a cheek ROI and its face-oval boundary inside a local
    bounding box instead of allocating two full-resolution masks.
    """

    all_points = np.asarray(roi_polygon, dtype=np.int32)

    x_min = max(0, int(np.min(all_points[:, 0])))
    y_min = max(0, int(np.min(all_points[:, 1])))
    x_max = min(width - 1, int(np.max(all_points[:, 0])))
    y_max = min(height - 1, int(np.max(all_points[:, 1])))

    if x_min >= x_max or y_min >= y_max:
        raise RuntimeError("ROI bounding box is invalid")

    local_width = x_max - x_min + 1
    local_height = y_max - y_min + 1

    offset = np.array([x_min, y_min], dtype=np.int32)

    local_roi_polygon = (
        np.asarray(roi_polygon, dtype=np.int32) - offset
    )

    local_face_polygon = (
        np.asarray(face_oval_points, dtype=np.int32) - offset
    )

    local_roi_mask = np.zeros(
        (local_height, local_width),
        dtype=np.uint8
    )

    local_face_mask = np.zeros(
        (local_height, local_width),
        dtype=np.uint8
    )

    cv2.fillPoly(local_roi_mask, [local_roi_polygon], 255)
    cv2.fillPoly(local_face_mask, [local_face_polygon], 255)

    local_mask = cv2.bitwise_and(
        local_roi_mask,
        local_face_mask
    )

    local_mask = erode_roi_mask(
        local_mask,
        kernel_size,
        iterations
    )

    # Return one full-frame mask for compatibility with extract_roi_mean_rgb.
    full_mask = np.zeros((height, width), dtype=np.uint8)

    full_mask[y_min:y_max + 1, x_min:x_max + 1] = local_mask

    return full_mask


"""
Creates the first cheek ROI mask.

This function:
- Extracts the required facial landmarks.
- Calculates eye width and the downward direction.
- Adjusts the upper and inner cheek boundaries.
- Constructs the cheek polygon.
- Creates a binary cheek mask.
- Restricts the cheek mask to the face oval.
- Applies erosion to remove boundary pixels.

Returns the resulting cheek ROI mask.
"""
def create_left_cheek_roi_mask(
    landmarks,
    lower_anchor,
    face_oval_indices,
    width,
    height
):

    # Extract the landmarks defining the cheek polygon.
    cheek_indices = [
        362,  # Inner eye corner
        374,  # Lower eyelid
        263,  # Outer eye corner
        454,  # Outer face contour
        323,  # Lower outer face contour
        327   # Nostril base
    ]

    cheek_points = get_landmark_points(
        landmarks,
        cheek_indices,
        width,
        height
    )

    inner_eye, lower_lid, outer_eye, outer_upper, outer_lower, inner_lower = cheek_points

    # Calculate eye width to scale adjustments with face size.
    eye_width = np.linalg.norm(outer_eye - inner_eye)

    # Calculate the downward direction perpendicular to the eye line.
    eye_direction = outer_eye - inner_eye

    downward_direction = np.array([
        -eye_direction[1],
        eye_direction[0]
    ])

    direction_norm = np.linalg.norm(downward_direction)

    if direction_norm < 1e-6:
        raise RuntimeError("Invalid downward direction: zero-length vector")

    downward_direction = downward_direction / direction_norm

    if downward_direction[1] < 0:
        downward_direction *= -1

    # Move the upper boundary below the eyeglasses.
    upper_offset = eye_width * UPPER_CHEEK_OFFSET_RATIO

    inner_eye = inner_eye + downward_direction * upper_offset
    lower_lid = lower_lid + downward_direction * upper_offset
    outer_eye = outer_eye + downward_direction * upper_offset

    # Move the inner boundary away from the nose.
    inner_lower = inner_lower + np.array([
        eye_width * INNER_CHEEK_HORIZONTAL_RATIO,
        -eye_width * INNER_CHEEK_VERTICAL_RATIO
    ])

    # Define the polygon.
    cheek_polygon = np.array([
        inner_eye,
        lower_lid,
        outer_eye,
        outer_upper,
        outer_lower,
        lower_anchor,
        inner_lower
    ], dtype=np.int32)

    # Extract the face oval boundary.
    face_oval_points = get_landmark_points(
        landmarks,
        face_oval_indices,
        width,
        height
    )

    # Rasterize both polygons within a local bounding box.
    cheek_mask = create_clipped_roi_mask(
        cheek_polygon,
        face_oval_points,
        width,
        height
    )

    return cheek_mask


"""
Creates the second cheek ROI mask.

This function:
- Extracts the required facial landmarks.
- Calculates eye width and the downward direction.
- Adjusts the upper and inner cheek boundaries.
- Constructs the cheek polygon.
- Creates a binary cheek mask.
- Restricts the cheek mask to the face oval.
- Applies erosion to remove boundary pixels.

Returns the resulting cheek ROI mask.
"""
def create_right_cheek_roi_mask(
    landmarks,
    lower_anchor,
    face_oval_indices,
    width,
    height
):

    # Extract landmarks for the second cheek.
    cheek_indices = [
        133,  # Inner eye corner
        145,  # Lower eyelid
        33,   # Outer eye corner
        234,  # Outer face contour
        93,   # Lower outer face contour
        98    # Nostril base
    ]

    cheek_points = get_landmark_points(
        landmarks,
        cheek_indices,
        width,
        height
    )

    inner_eye, lower_lid, outer_eye, outer_upper, outer_lower, inner_lower = cheek_points

    # Calculate eye width.
    eye_width = np.linalg.norm(outer_eye - inner_eye)

    # Calculate the downward direction.
    eye_direction = outer_eye - inner_eye

    downward_direction = np.array([
        -eye_direction[1],
        eye_direction[0]
    ])

    direction_norm = np.linalg.norm(downward_direction)

    if direction_norm < 1e-6:
        raise RuntimeError("Invalid downward direction: zero-length vector")

    downward_direction = downward_direction / direction_norm

    if downward_direction[1] < 0:
        downward_direction *= -1

    # Move the upper boundary below the eyeglasses.
    upper_offset = eye_width * UPPER_CHEEK_OFFSET_RATIO

    inner_eye = inner_eye + downward_direction * upper_offset
    lower_lid = lower_lid + downward_direction * upper_offset
    outer_eye = outer_eye + downward_direction * upper_offset

    # Move the inner boundary away from the nose.
    inner_lower = inner_lower + np.array([
        -eye_width * INNER_CHEEK_HORIZONTAL_RATIO,
        -eye_width * INNER_CHEEK_VERTICAL_RATIO
    ])

    # Define the polygon.
    cheek_polygon = np.array([
        inner_eye,
        lower_lid,
        outer_eye,
        outer_upper,
        outer_lower,
        lower_anchor,
        inner_lower
    ], dtype=np.int32)

    # Create the cheek mask.
    cheek_mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillPoly(
        cheek_mask,
        [cheek_polygon],
        255
    )

    # Create the face oval mask.
    face_oval_points = get_landmark_points(
        landmarks,
        face_oval_indices,
        width,
        height
    )

    face_oval_mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillPoly(
        face_oval_mask,
        [face_oval_points.astype(np.int32)],
        255
    )

    # Keep only the cheek area inside the face oval.
    cheek_mask = cv2.bitwise_and(
        cheek_mask,
        face_oval_mask
    )

    cheek_mask = erode_roi_mask(cheek_mask)

    return cheek_mask


"""
Creates the forehead ROI mask.

This function:
- Extracts the upper forehead boundary landmarks.
- Extracts the lower forehead boundary landmarks.
- Combines both boundaries into a closed polygon.
- Creates and fills the binary ROI mask.
- Applies erosion to remove boundary pixels.

Returns the resulting forehead ROI mask.
"""
def create_forehead_roi_mask(landmarks, boundaries, width, height):

    upper_points = get_landmark_points(
        landmarks,
        boundaries["upper"],
        width,
        height
    )

    lower_points = get_landmark_points(
        landmarks,
        boundaries["lower"],
        width,
        height
    )

    # Move the upper boundary toward the eyebrow-side boundary.
    # This reduces the chance of including hair around the hairline.
    direction = (
        np.mean(lower_points, axis=0)
        - np.mean(upper_points, axis=0)
    )

    upper_points = np.round(
        upper_points + 0.18 * direction
    ).astype(np.int32)

    forehead_polygon = np.vstack((
        upper_points,
        lower_points[::-1]
    ))

    roi_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.fillPoly(
        roi_mask,
        [forehead_polygon],
        255
    )

    return erode_roi_mask(roi_mask)
"""
Extracts the average RGB values from a selected ROI.

This function:
- Selects pixels inside the provided binary mask.
- Rejects masks that contain no selected pixels.
- Calculates the average RGB value of the selected pixels.

Returns the average RGB values.
"""
def extract_roi_mean_rgb(rgb_frame, mask):

    frame_mask = rgb_frame[mask == 255]

    if len(frame_mask) == 0:
        raise RuntimeError("ROI mask contains no selected pixels")

    color_average = np.mean(frame_mask, axis=0)

    return color_average


# ============================================================
# FACE DETECTION AND ROI VISUALIZATION
# ============================================================

"""
Tests facial landmark detection and ROI construction.

Steps:
    1. Opens the video and reads its first frame.
    2. Initializes the MediaPipe Face Landmarker.
    3. Converts the frame into the format required by MediaPipe.
    4. Detects facial landmarks.
    5. Constructs the forehead ROI.
    6. Calculates the lower cheek boundaries.
    7. Constructs both cheek ROIs.
    8. Optionally visualizes the individual and combined ROI masks.
    9. Releases the MediaPipe and video capture resources safely.
"""
def test_face_detection(video_path, model_path, show_visualizations: bool = False):

    import mediapipe as mp

    # VIDEO INITIALIZATION
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video")

    landmarker = None

    try:
        ret, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_index = 0

        if not ret:
            raise RuntimeError("Could not read first frame")

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        # MEDIAPIPE INITIALIZATION
        landmarker = create_face_landmarker(model_path, auto_download=True)

        # FRAME PREPARATION
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = calculate_timestamp(frame_index, fps)

        # FACE DETECTION
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]
            height, width, _ = frame.shape

            # ----------------------------------------------------
            # FOREHEAD ROI CONSTRUCTION AND VISUALIZATION
            # ----------------------------------------------------

            # Construct the forehead ROI mask.
            forehead_roi_mask = create_forehead_roi_mask(
                landmarks,
                forehead_boundaries,
                width,
                height
            )

            # Visualize the forehead ROI when enabled.
            if show_visualizations:
                overlay = frame.copy()

                overlay[forehead_roi_mask == 255] = (
                    overlay[forehead_roi_mask == 255] * 0.5
                    + np.array([0, 255, 0]) * 0.5
                ).astype(np.uint8)

                cv2.imshow("Forehead ROI Overlay", overlay)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            # ----------------------------------------------------
            # LOWER CHEEK BOUNDARY CALCULATION
            # ----------------------------------------------------

            # Extract eye landmarks to establish the lower cheek reference.
            eye_points = get_landmark_points(
                landmarks,
                eye_indices,
                width,
                height
            )

            # Extract mouth landmarks to establish the lower cheek reference.
            mouth_points = get_landmark_points(
                landmarks,
                mouth_indices,
                width,
                height
            )

            # Calculate the dynamic lower cheek boundary.
            lower_cheek_points = calculate_lower_cheek_boundary(
                eye_points,
                mouth_points
            )

            # ----------------------------------------------------
            # FIRST AND SECOND CHEEK CONSTRUCTION
            # ----------------------------------------------------

            # Construct the first cheek ROI.
            first_cheek_mask = create_left_cheek_roi_mask(
                landmarks,
                lower_cheek_points[1],
                face_oval_indices,
                width,
                height
            )

            # Construct the second cheek ROI.
            second_cheek_mask = create_right_cheek_roi_mask(
                landmarks,
                lower_cheek_points[0],
                face_oval_indices,
                width,
                height
            )

            # ----------------------------------------------------
            # INDIVIDUAL CHEEK VISUALIZATION
            # ----------------------------------------------------

            if show_visualizations:
                # First cheek.
                overlay = frame.copy()

                overlay[first_cheek_mask == 255] = (
                    overlay[first_cheek_mask == 255] * 0.5
                    + np.array([0, 255, 0]) * 0.5
                ).astype(np.uint8)

                cv2.imshow("First Cheek ROI", overlay)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

                overlay = frame.copy()

                # Second cheek.
                overlay[second_cheek_mask == 255] = (
                    overlay[second_cheek_mask == 255] * 0.5
                    + np.array([0, 255, 0]) * 0.5
                ).astype(np.uint8)

                cv2.imshow("Second Cheek ROI", overlay)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            # ----------------------------------------------------
            # COMBINED ROI VISUALIZATION
            # ----------------------------------------------------

            # Combine both cheek masks.
            combined_cheek_mask = cv2.bitwise_or(
                first_cheek_mask,
                second_cheek_mask
            )

            combined_cheek_mask = cv2.bitwise_or(
                combined_cheek_mask,
                forehead_roi_mask
            )

            if show_visualizations:
                overlay = frame.copy()

                overlay[combined_cheek_mask == 255] = (
                    overlay[combined_cheek_mask == 255] * 0.5
                    + np.array([0, 255, 0]) * 0.5
                ).astype(np.uint8)

                # Display the final ROI visualization.
                cv2.imshow("Cheek ROI", overlay)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            print("Landmarks detected:", len(landmarks))

        else:
            print("No face detected")

    finally:
        # Release MediaPipe and video capture resources independently.
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cap.release()


# ============================================================
# CONTINUOUS VIDEO FRAME PROCESSING
# ============================================================

"""
Extracts raw and smoothed RGB signals from a video.

This function:
- Opens the video and retrieves its FPS.
- Initializes the MediaPipe Face Landmarker.
- Processes video frames continuously.
- Detects facial landmarks in each frame.
- Calculates raw and EMA-smoothed landmark coordinates.
- Measures raw and smoothed landmark displacement.
- Constructs cheek ROI masks using both coordinate sets.
- Extracts the corresponding RGB measurements.
- Handles frames where face detection or ROI extraction fails.
- Releases video and MediaPipe resources.
- Validates the resulting RGB signal shapes.

Returns:
    Raw RGB signals, smoothed RGB signals, raw motion,
    smoothed motion, and video FPS.
"""
def _extract_roi_rgb_means(
    rgb_frame: np.ndarray,
    coordinates: np.ndarray,
    width: int,
    height: int,
    include_forehead: bool = False,
    allow_partial: bool = False,
):
    """Extract mean RGB vectors for forehead and cheek skin ROIs from landmarks."""
    eye_points = get_landmark_points(coordinates, eye_indices, width, height)
    mouth_points = get_landmark_points(coordinates, mouth_indices, width, height)
    lower_cheek_points = calculate_lower_cheek_boundary(eye_points, mouth_points)

    roi_means = {}
    cheek_specs = (
        ("left_cheek", create_left_cheek_roi_mask, lower_cheek_points[1]),
        ("right_cheek", create_right_cheek_roi_mask, lower_cheek_points[0]),
    )

    for roi_name, mask_fn, lower_anchor in cheek_specs:
        try:
            mask = mask_fn(coordinates, lower_anchor, face_oval_indices, width, height)
            roi_means[roi_name] = extract_roi_mean_rgb(rgb_frame, mask)
        except RuntimeError:
            if not allow_partial:
                raise
            roi_means[roi_name] = np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    if include_forehead:
        try:
            forehead_mask = create_forehead_roi_mask(
                coordinates, forehead_boundaries, width, height
            )
            roi_means["forehead"] = extract_roi_mean_rgb(rgb_frame, forehead_mask)
        except RuntimeError:
            if not allow_partial:
                raise
            roi_means["forehead"] = np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    return roi_means


def extract_video_rgb_signals(video_path, model_path):

    import mediapipe as mp

    # VIDEO INITIALIZATION
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video")

    # RETRIEVE VIDEO FPS
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    landmarker = None

    try:
        landmarker = create_face_landmarker(model_path, auto_download=True)
        frame_index = 0
        last_timestamp_ms = -1

        previous_coordinates = None
        previous_raw_coordinates = None

        raw_motion = []
        smoothed_motion = []

        raw_rgb_signals = []
        smoothed_rgb_signals = []

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            current_timestamp_ms = calculate_timestamp(frame_index, fps)

            timestamp_ms = max(
                current_timestamp_ms,
                last_timestamp_ms + 1
            )

            last_timestamp_ms = timestamp_ms
            frame_index += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]
                height, width, _ = rgb_frame.shape

                # Extract raw landmark coordinates.
                raw_coordinates = np.array(
                    [[landmark.x, landmark.y] for landmark in landmarks],
                    dtype=np.float64
                )

                # Apply EMA landmark smoothing.
                smoothed_coordinates = smooth_landmark_coordinates(
                    landmarks,
                    previous_coordinates,
                    smoothing_factor=0.7
                )

                # Calculate raw and smoothed landmark displacement.
                if previous_raw_coordinates is not None:

                    raw_displacement = np.mean(
                        np.linalg.norm(
                            raw_coordinates - previous_raw_coordinates,
                            axis=1
                        )
                    )

                    smoothed_displacement = np.mean(
                        np.linalg.norm(
                            smoothed_coordinates - previous_coordinates,
                            axis=1
                        )
                    )

                    raw_motion.append(raw_displacement)
                    smoothed_motion.append(smoothed_displacement)

                previous_raw_coordinates = raw_coordinates
                previous_coordinates = smoothed_coordinates

                # ------------------------------------------------
                # ROI CONSTRUCTION AND RGB EXTRACTION
                # ------------------------------------------------

                try:
                    smoothed_rois = _extract_roi_rgb_means(
                        rgb_frame,
                        smoothed_coordinates,
                        width,
                        height,
                        include_forehead=False,
                        allow_partial=False,
                    )
                    raw_rois = _extract_roi_rgb_means(
                        rgb_frame,
                        raw_coordinates,
                        width,
                        height,
                        include_forehead=False,
                        allow_partial=False,
                    )

                    raw_frame_rgb_mean = np.mean(
                        [raw_rois["left_cheek"], raw_rois["right_cheek"]],
                        axis=0
                    )
                    frame_rgb_mean = np.mean(
                        [smoothed_rois["left_cheek"], smoothed_rois["right_cheek"]],
                        axis=0
                    )

                    raw_rgb_signals.append(raw_frame_rgb_mean)
                    smoothed_rgb_signals.append(frame_rgb_mean)

                except RuntimeError:

                    raw_rgb_signals.append([np.nan, np.nan, np.nan])
                    smoothed_rgb_signals.append([np.nan, np.nan, np.nan])

            else:
                previous_coordinates = None
                previous_raw_coordinates = None

                raw_rgb_signals.append([np.nan, np.nan, np.nan])
                smoothed_rgb_signals.append([np.nan, np.nan, np.nan])

        # print("Raw average landmark movement:", np.mean(raw_motion))
        # print("Smoothed average landmark movement:", np.mean(smoothed_motion))
        # print("==========================\n")

    finally:
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cap.release()

    if not raw_rgb_signals:
        raise RuntimeError("No frames were processed")

    raw_rgb_signals = np.array(raw_rgb_signals, dtype=np.float64)
    smoothed_rgb_signals = np.array(smoothed_rgb_signals, dtype=np.float64)

    # Validate the resulting RGB signal shapes.
    if raw_rgb_signals.ndim != 2 or raw_rgb_signals.shape[1] != 3:
        raise RuntimeError("Invalid raw RGB signal shape")

    if smoothed_rgb_signals.ndim != 2 or smoothed_rgb_signals.shape[1] != 3:
        raise RuntimeError("Invalid smoothed RGB signal shape")

    # print("Raw RGB shape:", raw_rgb_signals.shape)
    # print("Smoothed RGB shape:", smoothed_rgb_signals.shape)

    return (
        raw_rgb_signals,
        smoothed_rgb_signals,
        raw_motion,
        smoothed_motion,
        fps
    )


def extract_multi_roi_rgb_signals(
    video_path: str,
    model_path: str,
    max_frames: int | None = None,
    target_height: int | None = 720,
    auto_download: bool = True,
    min_detection_confidence: float = 0.35,
):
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

    try:
        landmarker = create_face_landmarker(
            model_path,
            auto_download=auto_download,
            min_detection_confidence=min_detection_confidence,
        )
        frame_index = 0
        last_timestamp_ms = -1
        previous_coordinates = None

        while max_frames is None or frame_index < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if target_height is not None and frame.shape[0] > target_height:
                scale = target_height / float(frame.shape[0])
                new_width = max(1, int(round(frame.shape[1] * scale)))
                frame = cv2.resize(frame, (new_width, target_height), interpolation=cv2.INTER_AREA)

            current_timestamp_ms = calculate_timestamp(frame_index, fps)
            timestamp_ms = max(current_timestamp_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            frame_index += 1

            rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                height, width, _ = rgb_frame.shape
                smoothed_coordinates = smooth_landmark_coordinates(
                    landmarks, previous_coordinates, smoothing_factor=0.7
                )
                previous_coordinates = smoothed_coordinates

                frame_means = _extract_roi_rgb_means(
                    rgb_frame,
                    smoothed_coordinates,
                    width,
                    height,
                    include_forehead=True,
                    allow_partial=True,
                )
                for name in roi_names:
                    roi_traces[name].append(frame_means[name])
            else:
                previous_coordinates = None
                nan_vec = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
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


# ============================================================
# CACHE MANAGEMENT
# ============================================================

"""
Generates the cache file path for a video and model combination.

This function:
- Resolves the video and model paths.
- Generates a SHA-256 hash from both paths.
- Uses the first 16 characters of the hash as the cache key.

Returns the corresponding cache file path.
"""
def get_cache_path(video_path: str, model_path: str) -> Path:

    video_path = Path(video_path).resolve()
    model_path = Path(model_path).resolve()

    cache_key = hashlib.sha256(
        f"{video_path}|{model_path}".encode()
    ).hexdigest()[:16]

    return Path("cache/rgb_signals") / f"{cache_key}.npz"


"""
Loads previously extracted RGB signals from the cache.

This function:
- Checks whether the cache file exists.
- Verifies that the original video and model still exist.
- Validates the cache version.
- Validates source-file sizes and modification timestamps.
- Loads independent copies of the cached arrays.
- Validates RGB arrays, motion arrays, and FPS.
- Returns None if the cache is missing, invalid, or corrupted.

Returns the cached signals and FPS when validation succeeds.
"""
def load_cached_rgb_signals(video_path: str, model_path: str):

    video_path = Path(video_path).resolve()
    model_path = Path(model_path).resolve()

    cache_path = get_cache_path(video_path, model_path)

    try:
        if not cache_path.exists():
            return None

        # Check whether the original files still exist.
        if not video_path.exists() or not model_path.exists():
            return None

        with np.load(cache_path, allow_pickle=False) as cache:

            # 1. Validate cache version.
            if cache["cache_version"].item() != CACHE_VERSION:
                return None

            # 2. Validate source-file metadata.
            if cache["video_size"].item() != video_path.stat().st_size:
                return None

            if cache["video_mtime"].item() != video_path.stat().st_mtime_ns:
                return None

            if cache["model_size"].item() != model_path.stat().st_size:
                return None

            if cache["model_mtime"].item() != model_path.stat().st_mtime_ns:
                return None

            # 3. Load independent copies of the cached arrays.
            raw_rgb_signals = cache["raw_rgb_signals"].copy()
            smoothed_rgb_signals = cache["smoothed_rgb_signals"].copy()

            raw_motion = cache["raw_motion"].copy()
            smoothed_motion = cache["smoothed_motion"].copy()

            fps = float(cache["fps"].item())

            # 4. Validate RGB array dimensions.
            if raw_rgb_signals.ndim != 2 or raw_rgb_signals.shape[1] != 3:
                return None

            if smoothed_rgb_signals.ndim != 2 or smoothed_rgb_signals.shape[1] != 3:
                return None

            if raw_rgb_signals.shape != smoothed_rgb_signals.shape:
                return None

            if raw_rgb_signals.shape[0] == 0:
                return None

            # 5. Validate RGB data types and values.
            if not np.issubdtype(raw_rgb_signals.dtype, np.number):
                return None

            if not np.issubdtype(smoothed_rgb_signals.dtype, np.number):
                return None

            if np.any(np.isinf(raw_rgb_signals)):
                return None

            if np.any(np.isinf(smoothed_rgb_signals)):
                return None

            # 6. Validate motion array dimensions.
            if raw_motion.ndim != 1 or smoothed_motion.ndim != 1:
                return None

            if raw_motion.shape != smoothed_motion.shape:
                return None

            # Motion arrays may be empty if no consecutive
            # frames contained detected faces.

            # 7. Validate motion data types and values.
            if not np.issubdtype(raw_motion.dtype, np.number):
                return None

            if not np.issubdtype(smoothed_motion.dtype, np.number):
                return None

            if not np.all(np.isfinite(raw_motion)):
                return None

            if not np.all(np.isfinite(smoothed_motion)):
                return None

            # 8. Validate FPS.
            if not np.isfinite(fps) or fps <= 0:
                return None

            return (
                raw_rgb_signals,
                smoothed_rgb_signals,
                raw_motion,
                smoothed_motion,
                fps
            )

    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


"""
Saves extracted RGB signals and landmark movement measurements to the cache.

This function:
- Resolves the original video and model paths.
- Creates the cache directory when necessary.
- Saves the cache version and source-file metadata.
- Stores RGB signals, motion measurements, and FPS.
- Writes to a temporary cache file first.
- Replaces the final cache after the temporary file is complete.
- Removes any leftover temporary file.

This allows previously extracted signals to be reused.
"""
def save_cached_rgb_signals(
    video_path: str,
    model_path: str,
    raw_rgb_signals: np.ndarray,
    smoothed_rgb_signals: np.ndarray,
    raw_motion: np.ndarray,
    smoothed_motion: np.ndarray,
    fps: float
):

    video_path = Path(video_path).resolve()
    model_path = Path(model_path).resolve()

    cache_path = get_cache_path(video_path, model_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    temp_cache_path = cache_path.with_name(
        f"{cache_path.stem}.tmp.npz"
    )

    try:
        np.savez(
            temp_cache_path,
            cache_version=CACHE_VERSION,
            video_size=video_path.stat().st_size,
            video_mtime=video_path.stat().st_mtime_ns,
            model_size=model_path.stat().st_size,
            model_mtime=model_path.stat().st_mtime_ns,
            raw_rgb_signals=raw_rgb_signals,
            smoothed_rgb_signals=smoothed_rgb_signals,
            raw_motion=raw_motion,
            smoothed_motion=smoothed_motion,
            fps=fps
        )

        # Replace the final cache only after the temporary file is complete.
        temp_cache_path.replace(cache_path)

    finally:
        # Remove any leftover temporary file.
        if temp_cache_path.exists():
            temp_cache_path.unlink()


"""
Retrieves RGB signals using the cache when available.

This function:
- Attempts to load previously extracted signals.
- Returns cached signals when validation succeeds.
- Extracts signals from the video when the cache is missing or invalid.
- Saves newly extracted signals to the cache.
- Returns the resulting signals and FPS.

This avoids repeating video processing when valid cached data exists.
"""
def get_video_rgb_signals(video_path: str, model_path: str):

    # 1. Try loading previously extracted signals.
    cached_signals = load_cached_rgb_signals(video_path, model_path)

    if cached_signals is not None:
        print("Loading RGB signals from cache...")
        return cached_signals

    # 2. Cache miss: extract signals from the video.
    print("Cache not found or invalid. Extracting RGB signals...")

    (
        raw_rgb_signals,
        smoothed_rgb_signals,
        raw_motion,
        smoothed_motion,
        fps
    ) = extract_video_rgb_signals(video_path, model_path)

    # 3. Save the newly extracted signals.
    save_cached_rgb_signals(
        video_path,
        model_path,
        raw_rgb_signals,
        smoothed_rgb_signals,
        raw_motion,
        smoothed_motion,
        fps
    )

    print("RGB signals saved to cache.")

    # 4. Return the extracted signals.
    return (
        raw_rgb_signals,
        smoothed_rgb_signals,
        raw_motion,
        smoothed_motion,
        fps
    )


# ============================================================
# TEMPORARY SIGNAL VALIDATION TESTS
# ============================================================

"""
Evaluates how RGB interpolation affects the extracted pulse signals.

This test:
- Validates signal length before placing simulated missing gaps.
- Generates baseline Green, CHROM, and POS pulse signals.
- Simulates two missing-frame gaps within valid interior indices.
- Interpolates the missing RGB measurements.
- Extracts the three pulse signals again.
- Compares baseline and interpolated signals using:
    - Pearson correlation.
    - Mean Absolute Error (MAE).
    - Root Mean Squared Error (RMSE).
    - Estimated BPM.
    - BPM difference.
"""
def test_interpolation_signal_effect(smoothed_rgb_signals, fps):

    validated_rgb = validate_rgb_traces(smoothed_rgb_signals, fps)
    n_samples = len(validated_rgb)

    # Ensure the input is long enough for CHROM/POS windows and filtering.
    win_samples = int(round(1.6 * fps))
    filter_sos = signal.butter(
        2,
        [0.7, 3.0],
        btype="bandpass",
        fs=fps,
        output="sos"
    )
    minimum_filter_samples = padlen_calculation(filter_sos) + 1
    minimum_samples = max(win_samples, minimum_filter_samples)

    if n_samples < minimum_samples:
        raise ValueError(
            "RGB signal is too short for CHROM/POS extraction and filtering; "
            f"at least {minimum_samples} frames are required"
        )

    # 1. Generate baseline pulse signals.
    baseline_green = extract_green(validated_rgb, fs=fps)
    baseline_chrom = extract_chrom(validated_rgb, fs=fps)
    baseline_pos = extract_pos(validated_rgb, fs=fps)

    # 2. Simulate two missing-frame gaps safely within interior frames.
    test_rgb = validated_rgb.copy()

    first_start = max(1, min(100, n_samples // 4))
    first_end = min(first_start + 3, n_samples - 2)
    test_rgb[first_start:first_end] = np.nan

    second_start = max(first_end + 2, min(500, (3 * n_samples) // 4))
    second_end = min(second_start + 5, n_samples - 1)

    if second_start >= second_end or second_end >= n_samples - 1:
        raise ValueError(
            "RGB signal is too short to place two valid interior missing-frame gaps"
        )

    test_rgb[second_start:second_end] = np.nan

    # 3. Interpolate the missing RGB values.
    interpolated_rgb = interpolate_missing_rgb(
        test_rgb,
        max_gap=5
    )

    # 4. Generate pulse signals from interpolated RGB.
    test_green = extract_green(interpolated_rgb, fs=fps)
    test_chrom = extract_chrom(interpolated_rgb, fs=fps)
    test_pos = extract_pos(interpolated_rgb, fs=fps)

    # 5. Compare baseline and interpolated signals.
    comparisons = [
        ("Green", baseline_green, test_green),
        ("CHROM", baseline_chrom, test_chrom),
        ("POS", baseline_pos, test_pos)
    ]

    print("\nINTERPOLATION SIGNAL COMPARISON")
    comparison_metrics = {}

    for name, baseline, test in comparisons:

        correlation = float(np.corrcoef(baseline, test)[0, 1])
        mae = float(np.mean(np.abs(baseline - test)))
        rmse = float(np.sqrt(np.mean((baseline - test) ** 2)))

        baseline_bpm = estimate_bpm_fft(baseline, fs=fps)
        test_bpm = estimate_bpm_fft(test, fs=fps)
        bpm_difference = abs(baseline_bpm - test_bpm)

        comparison_metrics[name] = {
            "correlation": correlation,
            "mae": mae,
            "rmse": rmse,
            "baseline_bpm": baseline_bpm,
            "interpolated_bpm": test_bpm,
            "bpm_difference": bpm_difference
        }

        print(f"\n{name}")
        print("Correlation:", correlation)
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("Baseline BPM:", baseline_bpm)
        print("Interpolated BPM:", test_bpm)
        print("BPM difference:", bpm_difference)

    return comparison_metrics


"""
Validates FFT BPM estimation using synthetic signals with known heart rates.

This test:
- Generates sinusoidal signals at predefined BPM values.
- Adds a small amount of random noise.
- Estimates BPM using the FFT implementation.
- Calculates the estimation error.
- Checks whether the error is within 1 BPM.
- Asserts that all synthetic heart rate tests pass.
- Prints individual results and the total number of passed tests.
"""
def test_fft_known_heart_rates():

    fs = 30.0
    duration = 30.0

    known_bpm_values = [45, 60, 72, 84, 96, 120, 150, 175]

    rng = np.random.default_rng(42)

    print("\nFFT KNOWN HEART RATE VALIDATION")

    passed = 0

    for known_bpm in known_bpm_values:

        frequency = known_bpm / 60.0

        timestamps = np.arange(int(fs * duration)) / fs

        # Generate a synthetic pulse with a known frequency.
        pulse = np.sin(2 * np.pi * frequency * timestamps)

        # Add a small amount of random noise.
        pulse += rng.normal(0, 0.1, len(pulse))

        estimated_bpm = estimate_bpm_fft(pulse, fs=fs)

        error = abs(estimated_bpm - known_bpm)

        test_passed = error <= 1.0

        if test_passed:
            passed += 1

        print(
            f"Expected: {known_bpm:6.2f} BPM | "
            f"Estimated: {estimated_bpm:6.2f} BPM | "
            f"Error: {error:.2f} BPM | "
            f"{'PASS' if test_passed else 'FAIL'}"
        )

    print(f"\nPassed: {passed}/{len(known_bpm_values)}")
    assert passed == len(known_bpm_values), (
        f"FFT BPM estimation failed for {len(known_bpm_values) - passed} test case(s)"
    )


"""
Validates the rPPG Butterworth bandpass filter.

This test:
- Generates sinusoidal signals at different frequencies.
- Applies the rPPG bandpass filter.
- Measures RMS before and after filtering.
- Calculates the attenuation ratio.
- Compares the measured attenuation with the theoretical zero-phase
  response of the designed Butterworth filter.
- Asserts that all frequency test cases pass.
- Prints the results.
"""
def test_bandpass_filter():

    fs = 30.0
    duration = 30.0

    test_frequencies = [0.3, 1.2, 2.0, 4.0]

    timestamps = np.arange(int(fs * duration)) / fs

    # Ignore the beginning and end to reduce edge effects.
    middle = slice(int(5 * fs), int(25 * fs))

    print("\nBANDPASS FILTER VALIDATION")

    passed_count = 0

    # Calculate the theoretical magnitude response. Forward-backward filtering
    # applies the filter twice, so its zero-phase amplitude response is |H(f)|^2.
    sos = signal.butter(
        2,
        [0.7, 3.0],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    for frequency in test_frequencies:

        # Generate a sinusoidal signal.
        original = np.sin(2 * np.pi * frequency * timestamps)

        # Apply the rPPG bandpass filter.
        filtered = filter_rppg(original, fs=fs)

        # Measure RMS before and after filtering.
        original_rms = np.sqrt(np.mean(original[middle] ** 2))
        filtered_rms = np.sqrt(np.mean(filtered[middle] ** 2))

        attenuation_ratio = filtered_rms / original_rms

        # Compare the measured response with the designed zero-phase response.
        _, frequency_response = signal.sosfreqz(
            sos,
            worN=[frequency],
            fs=fs
        )
        expected_ratio = abs(frequency_response[0]) ** 2

        passed = np.isclose(
            attenuation_ratio,
            expected_ratio,
            rtol=1e-5,
            atol=1e-7
        )

        if passed:
            passed_count += 1

        print(
            f"Frequency: {frequency:.1f} Hz | "
            f"Measured: {attenuation_ratio:.6f} | "
            f"Expected: {expected_ratio:.6f} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    assert passed_count == len(test_frequencies), (
        f"Bandpass filter validation failed for "
        f"{len(test_frequencies) - passed_count} frequency case(s)"
    )


# ============================================================
# GROUND-TRUTH HEART RATE EVALUATION
# ============================================================

"""
Evaluates Green, CHROM, and POS heart rate estimates against ground truth.

This function:
- Divides the overlapping video and ground-truth duration into windows.
- Selects video pulse samples and ground-truth HR samples per window.
- Calculates the average reference heart rate.
- Estimates BPM for each pulse signal.
- Stores window-by-window evaluation results.
- Calculates MAE, RMSE, mean error, and correlation.
- Prints and returns the evaluation results per method.
"""
def load_ubfc_ground_truth(ground_truth_path):
    """
    Loads and validates a UBFC-rPPG Dataset 1 gtdump.xmp file.

    Expected columns:
        0: timestamp in milliseconds
        1: reference heart rate in BPM
        2: SpO2 percentage
        3: raw PPG measurement

    Returns:
        ground_truth_timestamps: elapsed seconds from the first sample
        reference_hr: heart-rate values in BPM
        ground_truth: original four-column array
    """

    try:
        ground_truth = np.loadtxt(
            ground_truth_path,
            delimiter=",",
            ndmin=2
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Could not load UBFC ground-truth file: {ground_truth_path}"
        ) from exc

    if ground_truth.ndim != 2 or ground_truth.shape[1] != 4:
        raise ValueError(
            "UBFC Dataset 1 ground truth must contain exactly four "
            "comma-separated columns: timestamp, HR, SpO2, and PPG"
        )

    if ground_truth.shape[0] < 2:
        raise ValueError("Ground-truth data must contain at least two samples")

    if not np.all(np.isfinite(ground_truth)):
        raise ValueError("Ground-truth data contains NaN or infinite values")

    timestamps_ms = ground_truth[:, GROUND_TRUTH_TIMESTAMP_COLUMN]
    reference_hr = ground_truth[:, GROUND_TRUTH_HR_COLUMN]

    if np.any(np.diff(timestamps_ms) <= 0):
        raise ValueError("Ground-truth timestamps must be strictly increasing")

    if np.any(reference_hr <= 0):
        raise ValueError("Ground-truth heart-rate values must be positive")

    # gtdump.xmp timestamps are milliseconds; convert to elapsed seconds.
    ground_truth_timestamps = (
        timestamps_ms - timestamps_ms[0]
    ) / 1000.0

    return ground_truth_timestamps, reference_hr, ground_truth


def evaluate_hr_methods(
    pulse_signals,
    video_timestamps,
    ground_truth_timestamps,
    reference_hr,
    overlap_duration,
    window_sec=15.0,
    step_sec=5.0
):

    video_timestamps = np.asarray(video_timestamps, dtype=np.float64)
    ground_truth_timestamps = np.asarray(ground_truth_timestamps, dtype=np.float64)
    reference_hr = np.asarray(reference_hr, dtype=np.float64)

    if video_timestamps.ndim != 1 or len(video_timestamps) < 2:
        raise ValueError("Video timestamps must be a 1D array with at least two samples")

    if ground_truth_timestamps.ndim != 1 or len(ground_truth_timestamps) == 0:
        raise ValueError("Ground-truth timestamps must be a non-empty 1D array")

    if reference_hr.ndim != 1 or len(reference_hr) != len(ground_truth_timestamps):
        raise ValueError("Reference heart rate must match the ground-truth timestamps")

    if not np.all(np.isfinite(video_timestamps)):
        raise ValueError("Video timestamps contain non-finite values")

    if not np.all(np.isfinite(ground_truth_timestamps)):
        raise ValueError("Ground-truth timestamps contain non-finite values")

    if not np.all(np.isfinite(reference_hr)):
        raise ValueError("Reference heart rate contains non-finite values")

    video_intervals = np.diff(video_timestamps)
    ground_truth_intervals = np.diff(ground_truth_timestamps)

    if np.any(video_intervals <= 0) or np.any(ground_truth_intervals <= 0):
        raise ValueError("Video and ground-truth timestamps must be strictly increasing")

    if not np.allclose(video_intervals, video_intervals[0], rtol=1e-3, atol=1e-6):
        raise ValueError("Video timestamps must have a consistent sampling interval")

    if not np.isfinite(overlap_duration) or overlap_duration <= 0:
        raise ValueError("Overlap duration must be positive and finite")

    if not np.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("Evaluation window duration must be positive and finite")

    if not np.isfinite(step_sec) or step_sec <= 0:
        raise ValueError("Evaluation step duration must be positive and finite")

    sampling_frequency = 1.0 / video_intervals[0]

    for name in ("Green", "CHROM", "POS"):
        if name not in pulse_signals:
            raise ValueError(f"Missing pulse signal for {name}")

        pulse_signals[name] = signal_failsafe(pulse_signals[name])

        if len(pulse_signals[name]) != len(video_timestamps):
            raise ValueError(
                f"{name} pulse length must match the video timestamp length"
            )

    edge_margin = 2.0

    results = {
        "Green": [],
        "CHROM": [],
        "POS": []
    }

    metrics_summary = {}

    window_start = edge_margin
    window_end = overlap_duration - edge_margin

    while window_start + window_sec <= window_end:

        window_stop = window_start + window_sec

        # Select video samples within this window.
        video_mask = (
            (video_timestamps >= window_start) &
            (video_timestamps < window_stop)
        )

        # Select corresponding ground-truth HR samples.
        gt_mask = (
            (ground_truth_timestamps >= window_start) &
            (ground_truth_timestamps < window_stop)
        )

        if np.sum(video_mask) < 2 or np.sum(gt_mask) == 0:
            window_start += step_sec
            continue

        # Average reference HR over the same time window.
        reference_bpm = np.mean(reference_hr[gt_mask])

        for name, pulse in pulse_signals.items():

            pulse_segment = pulse[video_mask]

            estimated_bpm = estimate_bpm_fft(
                pulse_segment,
                fs=sampling_frequency
            )

            if window_start in (27.0, 62.0):

                print(f"\n{name} evaluation window: {window_start:.1f}s")
                print(f"Reference BPM: {reference_bpm:.2f}")
                print(f"Estimated BPM: {estimated_bpm:.2f}")

                # inspect_fft_peaks(
                #     pulse_segment,
                #     fs=1.0 / (video_timestamps[1] - video_timestamps[0]),
                #     reference_bpm=reference_bpm
                # )

            results[name].append(
                (window_start, reference_bpm, estimated_bpm)
            )

        window_start += step_sec

    print("\nGROUND-TRUTH HR EVALUATION")

    for name, measurements in results.items():

        if not measurements:
            print(f"\n{name}: No valid evaluation windows")
            metrics_summary[name] = {
                "windows": 0,
                "mae": np.nan,
                "rmse": np.nan,
                "mean_error": np.nan,
                "correlation": np.nan
            }
            continue

        reference_values = np.array([
            item[1] for item in measurements
        ])

        predicted_values = np.array([
            item[2] for item in measurements
        ])

        errors = predicted_values - reference_values

        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mean_error = float(np.mean(errors))

        correlation = np.nan

        if (
            np.std(reference_values) > 0 and
            np.std(predicted_values) > 0
        ):
            correlation = float(
                np.corrcoef(
                    reference_values,
                    predicted_values
                )[0, 1]
            )

        metrics_summary[name] = {
            "windows": len(measurements),
            "mae": mae,
            "rmse": rmse,
            "mean_error": mean_error,
            "correlation": correlation
        }

        print(f"\n{name}")
        print("Evaluation windows:", len(measurements))
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("Mean Error:", mean_error)
        print("Correlation:", correlation)

        print("\nWindow-by-window comparison:")
        print("Start (s) | Reference | Predicted | Absolute Error")

        for start, reference, predicted in measurements:

            print(
                f"{start:8.1f} | "
                f"{reference:9.2f} | "
                f"{predicted:9.2f} | "
                f"{abs(predicted - reference):14.2f}"
            )

    return metrics_summary


# ============================================================
# MILESTONE 1 EXECUTION
# ============================================================

"""
Runs the complete Milestone 1 rPPG evaluation pipeline.

This function:
- Loads and validates the ground-truth data.
- Retrieves raw and smoothed RGB signals.
- Analyzes missing RGB frames and gaps.
- Interpolates missing RGB measurements.
- Generates video timestamps.
- Determines the overlapping video and ground-truth duration.
- Extracts Green, CHROM, and POS pulse signals.
- Evaluates estimated heart rates against ground truth.
"""
def run_m1(
    video_path: str,
    model_path: str,
    ground_truth_path: str,
    run_quality_diagnostics: bool = True,
    show_ground_truth_plot: bool = False
):

    print("Running Milestone 1...")

    # Load and validate the four-column UBFC Dataset 1 ground-truth file.
    ground_truth_timestamps, reference_hr, ground_truth = (
        load_ubfc_ground_truth(ground_truth_path)
    )
    timestamps = ground_truth[:, GROUND_TRUTH_TIMESTAMP_COLUMN]

    if show_ground_truth_plot and SIGNAL_QUALITY_TESTS_AVAILABLE:
        plot_reference_heart_rate(timestamps, reference_hr)

    # Extract RGB signals and video FPS.
    (
        raw_rgb_signals,
        smoothed_rgb_signals,
        raw_motion,
        smoothed_motion,
        fps
    ) = get_video_rgb_signals(video_path, model_path)

    # --------------------------------------------------------
    # RGB SIGNAL QUALITY ANALYSIS
    # --------------------------------------------------------

    if run_quality_diagnostics and SIGNAL_QUALITY_TESTS_AVAILABLE:
        print("\nRAW VS SMOOTHED RGB QUALITY")

        test_rgb_signal_shapes(raw_rgb_signals, smoothed_rgb_signals)
        test_rgb_signal_correlation(raw_rgb_signals, smoothed_rgb_signals)
        test_rgb_frame_variation(raw_rgb_signals, smoothed_rgb_signals)

        print("\nRAW RGB MISSING-FRAME ANALYSIS")
        test_missing_rgb_frames(raw_rgb_signals)
        test_missing_rgb_gaps(raw_rgb_signals)

        print("\nSMOOTHED RGB MISSING-FRAME ANALYSIS")
        test_missing_rgb_frames(smoothed_rgb_signals)
        test_missing_rgb_gaps(smoothed_rgb_signals)

        if len(raw_motion) > 0 and len(smoothed_motion) > 0:
            test_landmark_smoothing(raw_motion, smoothed_motion)
        else:
            print(
                "\nLANDMARK SMOOTHING ANALYSIS SKIPPED: "
                "not enough consecutive face detections"
            )

    elif run_quality_diagnostics:
        print(
            "\nWARNING: signal_quality_tests.py is unavailable. "
            "RGB quality diagnostics were skipped."
        )

    # --------------------------------------------------------
    # RGB INTERPOLATION
    # --------------------------------------------------------

    # Interpolate missing values in a separate copy.
    processed_rgb_signals = interpolate_missing_rgb(
        smoothed_rgb_signals,
        max_gap=5
    )

    print(
        "Remaining missing RGB values:",
        np.sum(~np.isfinite(processed_rgb_signals))
    )

    # --------------------------------------------------------
    # VIDEO AND GROUND-TRUTH TIMESTAMP ALIGNMENT
    # --------------------------------------------------------

    # Generate video timestamps.
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS must be positive and finite")

    if len(processed_rgb_signals) < 2:
        raise ValueError("At least two processed RGB frames are required")

    video_timestamps = np.arange(len(processed_rgb_signals)) / fps

    overlap_duration = min(
        video_timestamps[-1],
        ground_truth_timestamps[-1]
    )

    if overlap_duration <= 0:
        raise ValueError("Video and ground-truth recordings have no positive time overlap")

    print("\nVideo FPS:", fps)
    print("Video duration:", video_timestamps[-1])
    print("Ground-truth duration:", ground_truth_timestamps[-1])

    # --------------------------------------------------------
    # PULSE SIGNAL EXTRACTION
    # --------------------------------------------------------

    # inspect_normalized_rgb(
    #     processed_rgb_signals,
    #     video_timestamps,
    #     window_start=27.0
    # )

    # inspect_normalized_rgb(
    #     processed_rgb_signals,
    #     video_timestamps,
    #     window_start=62.0
    # )

    # plot_normalized_rgb_relationships(
    #     processed_rgb_signals,
    #     video_timestamps,
    #     window_start=27.0
    # )

    # plot_normalized_rgb_relationships(
    #     processed_rgb_signals,
    #     video_timestamps,
    #     window_start=62.0
    # )

    green_pulse = extract_green(processed_rgb_signals, fs=fps)

    # inspect_green_spectrum(
    #     green_pulse,
    #     fs=fps,
    #     window_start=27.0
    # )

    # inspect_green_spectrum(
    #     green_pulse,
    #     fs=fps,
    #     window_start=62.0
    # )

    # plot_green_diagnostics(
    #     green_pulse,
    #     fs=fps,
    #     window_start=27.0,
    #     reference_bpm=82.61
    # )

    # plot_green_diagnostics(
    #     green_pulse,
    #     fs=fps,
    #     window_start=62.0,
    #     reference_bpm=87.71
    # )

    # compare_green_subsegments(
    #     green_pulse,
    #     fs = fps,
    #     segments=[
    #         (64.0, 68.0),
    #         (68.0, 72.0),
    #         (71.0, 75.0)
    #     ]
    # )

    # plot_raw_vs_filtered_green(
    #     processed_rgb_signals,
    #     green_pulse,
    #     fs=fps,
    #     start_time=29.0,
    #     end_time=40.0
    # )

    # plot_raw_vs_filtered_green(
    #     processed_rgb_signals,
    #     green_pulse,
    #     fs=fps,
    #     start_time=64.0,
    #     end_time=75.0
    # )

    # plot_raw_rgb_channels(
    #     processed_rgb_signals,
    #     fps,
    #     start_time=29.0,
    #     end_time=40.0
    # )

    # plot_raw_rgb_channels(
    #     processed_rgb_signals,
    #     fps,
    #     start_time=64.0,
    #     end_time=75.0
    # )

    # plot_rgb_common_mode(
    #     processed_rgb_signals,
    #     fps,
    #     start_time=29.0,
    #     end_time=40.0
    # )

    # plot_rgb_common_mode(
    #     processed_rgb_signals,
    #     fps,
    #     start_time=64.0,
    #     end_time=75.0
    # )




    chrom_pulse = extract_chrom(processed_rgb_signals, fs=fps)
    pos_pulse = extract_pos(processed_rgb_signals, fs=fps)

    print("Green pulse shape:", green_pulse.shape)
    print("CHROM pulse shape:", chrom_pulse.shape)
    print("POS pulse shape:", pos_pulse.shape)

    # --------------------------------------------------------
    # HEART RATE EVALUATION
    # --------------------------------------------------------

    pulse_signals = {
        "Green": green_pulse,
        "CHROM": chrom_pulse,
        "POS": pos_pulse
    }

    metrics_summary = evaluate_hr_methods(
        pulse_signals,
        video_timestamps,
        ground_truth_timestamps,
        reference_hr,
        overlap_duration
    )

    return metrics_summary


"""
Runs Milestone 1 across all configured UBFC-rPPG recordings.

This function:
- Iterates over the expected UBFC-rPPG recording directories.
- Invokes run_m1() for each recording without aborting on individual failures.
- Records successes and failures per recording.

Returns a dictionary mapping recording names to their execution outcome.
"""
def run_m1_all_recordings(
    dataset_root: str = r"data/ubfc_rppg",
    model_path: str = r"models/face_landmarker.task",
    recordings=None
):

    if recordings is None:
        recordings = [
            "5-gt",
            "6-gt",
            "7-gt",
            "8-gt",
            "10-gt",
            "11-gt",
            "12-gt",
            "after-exercise"
        ]

    dataset_dir = Path(dataset_root)
    all_results = {}

    for recording in recordings:
        recording_dir = dataset_dir / recording
        video_file = recording_dir / "vid.avi"
        # Dataset 1 uses gtdump.xmp; retain gtdump.txt compatibility for
        # folders that store the same four-column format under that name.
        gt_candidates = [
            recording_dir / "gtdump.xmp",
            recording_dir / "gtdump.txt"
        ]
        gt_file = next(
            (candidate for candidate in gt_candidates if candidate.is_file()),
            gt_candidates[0]
        )

        print(f"\n=== Recording: {recording} ===")

        # Catch per-recording errors so a single failure does not stop the batch.
        try:
            metrics_summary = run_m1(
                str(video_file),
                model_path,
                str(gt_file)
            )
            all_results[recording] = {
                "status": "ok",
                "metrics": metrics_summary
            }
        except Exception as exc:
            print(f"Recording '{recording}' failed: {exc}")
            all_results[recording] = {"status": "failed", "error": str(exc)}

    return all_results



# ============================================================
# TEMPORARY HELPER FUNCTIONS FOR GREEN METHOD EXTRACTION
# ============================================================


# def inspect_green_spectrum(
#     pulse: np.ndarray,
#     fs: float,
#     window_start: float,
#     window_duration: float = 15.0,
#     edge_margin: float = 2.0,
#     top_n: int = 5
# ) -> None:

#     pulse = signal_failsafe(pulse)

#     # Select the same central portion of the evaluation window.
#     start_time = window_start + edge_margin
#     end_time = window_start + window_duration - edge_margin

#     start_index = int(round(start_time * fs))
#     end_index = int(round(end_time * fs))

#     segment = pulse[start_index:end_index]

#     if len(segment) < 2:
#         raise ValueError("Selected window contains insufficient samples")

#     # Apply the same FFT processing used by estimate_bpm_fft().
#     window = np.hanning(len(segment))
#     windowed_segment = segment * window

#     n_fft = max(4096, 1 << (len(segment) - 1).bit_length() + 2)

#     frequencies = np.fft.rfftfreq(n_fft, d=1 / fs)
#     magnitudes = np.abs(
#         np.fft.rfft(windowed_segment, n=n_fft)
#     )

#     # Restrict the spectrum to the physiological frequency range.
#     valid = (frequencies >= 0.7) & (frequencies <= 3.0)

#     valid_frequencies = frequencies[valid]
#     valid_magnitudes = magnitudes[valid]

#     # Find local spectral peaks.
#     peak_indices, _ = signal.find_peaks(valid_magnitudes)

#     if len(peak_indices) == 0:
#         print("No local spectral peaks found.")
#         return

#     # Sort peaks by magnitude, strongest first.
#     strongest_indices = peak_indices[
#         np.argsort(valid_magnitudes[peak_indices])[::-1]
#     ][:top_n]

#     print(f"\nGreen spectrum: {window_start:.0f}-{window_start + window_duration:.0f}s")
#     print(f"Analyzed segment: {start_time:.2f}-{end_time:.2f}s")
#     print(f"Samples: {len(segment)}")
#     print("\nStrongest spectral peaks:")

#     for index in strongest_indices:
#         frequency = valid_frequencies[index]
#         magnitude = valid_magnitudes[index]
#         bpm = frequency * 60

#         print(
#             f"Frequency: {frequency:.4f} Hz | "
#             f"BPM: {bpm:.2f} | "
#             f"Magnitude: {magnitude:.4f}"
#         )

#     # Also report the peak selected by the existing FFT approach.
#     dominant_index = np.argmax(valid_magnitudes)
#     dominant_frequency = valid_frequencies[dominant_index]

#     print(
#         f"\nDominant FFT peak: "
#         f"{dominant_frequency * 60:.2f} BPM"
#     )


# def plot_green_diagnostics(
#     pulse: np.ndarray,
#     fs: float,
#     window_start: float,
#     reference_bpm: float,
#     window_duration: float = 15.0,
#     edge_margin: float = 2.0,
#     top_n: int = 5
# ) -> None:

#     pulse = signal_failsafe(pulse)

#     # Select the same central segment used during HR evaluation.
#     start_time = window_start + edge_margin
#     end_time = window_start + window_duration - edge_margin

#     start_index = int(round(start_time * fs))
#     end_index = int(round(end_time * fs))

#     segment = pulse[start_index:end_index]

#     if len(segment) < 2:
#         raise ValueError("Selected window contains insufficient samples")

#     # Generate the corresponding time values.
#     time = np.arange(start_index, end_index) / fs

#     # Apply the same FFT processing as estimate_bpm_fft().
#     window = np.hanning(len(segment))
#     windowed_segment = segment * window

#     n_fft = max(4096, 1 << (len(segment) - 1).bit_length() + 2)

#     frequencies = np.fft.rfftfreq(n_fft, d=1 / fs)
#     magnitudes = np.abs(
#         np.fft.rfft(windowed_segment, n=n_fft)
#     )

#     # Restrict the spectrum to the physiological frequency range.
#     valid = (frequencies >= 0.7) & (frequencies <= 3.0)

#     valid_frequencies = frequencies[valid]
#     valid_magnitudes = magnitudes[valid]

#     bpm_values = valid_frequencies * 60

#     # Find and rank local spectral peaks.
#     peak_indices, _ = signal.find_peaks(valid_magnitudes)

#     strongest_indices = peak_indices[
#         np.argsort(valid_magnitudes[peak_indices])[::-1]
#     ][:top_n]

#     dominant_index = np.argmax(valid_magnitudes)
#     dominant_bpm = bpm_values[dominant_index]

#     # Create waveform and spectrum plots.
#     fig, axes = plt.subplots(2, 1, figsize=(12, 8))

#     fig.suptitle(
#         f"Green Signal Analysis: {window_start:.0f}-{window_start + window_duration:.0f}s",
#         fontsize=14
#     )

#     # Waveform.
#     axes[0].plot(time, segment)
#     axes[0].set_title("Green Pulse Waveform")
#     axes[0].set_xlabel("Time (seconds)")
#     axes[0].set_ylabel("Amplitude")
#     axes[0].grid(True)

#     # Frequency spectrum.
#     axes[1].plot(bpm_values, valid_magnitudes)
#     axes[1].set_title("Green Pulse Frequency Spectrum")
#     axes[1].set_xlabel("Heart Rate (BPM)")
#     axes[1].set_ylabel("Magnitude")
#     axes[1].grid(True)

#     # Mark the reference heart rate.
#     axes[1].axvline(
#         reference_bpm,
#         linestyle="--",
#         label=f"Reference: {reference_bpm:.2f} BPM"
#     )

#     # Mark the dominant FFT peak.
#     axes[1].axvline(
#         dominant_bpm,
#         linestyle=":",
#         label=f"Dominant peak: {dominant_bpm:.2f} BPM"
#     )

#     # Mark the strongest local spectral peaks.
#     for index in strongest_indices:
#         bpm = bpm_values[index]
#         magnitude = valid_magnitudes[index]

#         axes[1].scatter(bpm, magnitude, zorder=3)
#         axes[1].annotate(
#             f"{bpm:.2f}",
#             (bpm, magnitude),
#             xytext=(5, 8),
#             textcoords="offset points"
#         )

#     axes[1].legend()
#     axes[1].set_xlim(40, 180)

#     plt.tight_layout()
#     plt.show()

# def compare_green_subsegments(
#     pulse: np.ndarray,
#     fs: float,
#     segments: list[tuple[float, float]],
#     top_n: int = 3
# ) -> None:

#     pulse = signal_failsafe(pulse)

#     for start_time, end_time in segments:

#         start_index = int(round(start_time * fs))
#         end_index = int(round(end_time * fs))

#         segment = pulse[start_index:end_index]

#         if len(segment) < 2:
#             print(f"Insufficient samples: {start_time}-{end_time}s")
#             continue

#         window = np.hanning(len(segment))
#         windowed_segment = segment * window

#         n_fft = max(
#             4096,
#             1 << (len(segment) - 1).bit_length() + 2
#         )

#         frequencies = np.fft.rfftfreq(n_fft, d=1 / fs)
#         magnitudes = np.abs(
#             np.fft.rfft(windowed_segment, n=n_fft)
#         )

#         valid = (frequencies >= 0.7) & (frequencies <= 3.0)

#         valid_frequencies = frequencies[valid]
#         valid_magnitudes = magnitudes[valid]

#         peak_indices, _ = signal.find_peaks(valid_magnitudes)

#         strongest_indices = peak_indices[
#             np.argsort(valid_magnitudes[peak_indices])[::-1]
#         ][:top_n]

#         print(f"\nSegment: {start_time}-{end_time}s")
#         print(f"Samples: {len(segment)}")
#         print("Strongest spectral peaks:")

#         for index in strongest_indices:

#             frequency = valid_frequencies[index]
#             magnitude = valid_magnitudes[index]

#             print(
#                 f"{frequency * 60:.2f} BPM | "
#                 f"Magnitude: {magnitude:.4f}"
#             )


# def plot_raw_vs_filtered_green(
#     rgb_traces: np.ndarray,
#     green_pulse: np.ndarray,
#     fs: float,
#     start_time: float,
#     end_time: float
# ) -> None:

#     raw_green = rgb_traces[:, 1]

#     start_index = int(round(start_time * fs))
#     end_index = int(round(end_time * fs))

#     raw_segment = raw_green[start_index:end_index]
#     filtered_segment = green_pulse[start_index:end_index]

#     time = np.arange(start_index, end_index) / fs

#     fig, axes = plt.subplots(2, 1, figsize=(12, 8))

#     fig.suptitle(
#         f"Raw vs Filtered Green Signal: {start_time}-{end_time}s"
#     )

#     # Remove the DC offset for visualization only.
#     axes[0].plot(time, raw_segment - np.mean(raw_segment))
#     axes[0].set_title("Raw Green Channel (Mean Removed)")
#     axes[0].set_xlabel("Time (seconds)")
#     axes[0].set_ylabel("Amplitude")
#     axes[0].grid(True)

#     axes[1].plot(time, filtered_segment)
#     axes[1].set_title("Filtered Green Pulse")
#     axes[1].set_xlabel("Time (seconds)")
#     axes[1].set_ylabel("Amplitude")
#     axes[1].grid(True)

#     plt.tight_layout()
#     plt.show()


# def plot_raw_rgb_channels(
#     processed_rgb_signals: np.ndarray,
#     fs: float,
#     start_time: float,
#     end_time: float
# ) -> None:

#     channel_names = ["Red", "Green", "Blue"]

#     start_index = int(round(start_time * fs))
#     end_index = int(round(end_time * fs))

#     time = np.arange(start_index, end_index) / fs

#     fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

#     fig.suptitle(
#         f"Raw RGB Channel Comparison: {start_time}-{end_time}s"
#     )

#     for channel_index, channel_name in enumerate(channel_names):

#         channel_signal = processed_rgb_signals[
#             start_index:end_index, channel_index
#         ]

#         # Remove the DC offset for visualization only.
#         channel_signal = channel_signal - np.mean(channel_signal)

#         axes[channel_index].plot(time, channel_signal)
#         axes[channel_index].set_title(
#             f"Raw {channel_name} Channel (Mean Removed)"
#         )
#         axes[channel_index].set_ylabel("Amplitude")
#         axes[channel_index].grid(True)

#     axes[2].set_xlabel("Time (seconds)")

#     plt.tight_layout()
#     plt.show()



# def plot_rgb_common_mode(
#     processed_rgb_signals: np.ndarray,
#     fs: float,
#     start_time: float,
#     end_time: float
# ) -> None:

#     channel_names = ["Red", "Green", "Blue"]

#     start_index = int(round(start_time * fs))
#     end_index = int(round(end_time * fs))

#     if end_index > len(processed_rgb_signals):
#         raise ValueError("Requested time interval exceeds signal length")

#     if start_index < 0 or start_index >= end_index:
#         raise ValueError("Invalid time interval")

#     rgb_segment = processed_rgb_signals[start_index:end_index, :]

#     time = np.arange(start_index, end_index) / fs

#     relative_rgb = np.zeros_like(rgb_segment, dtype=float)

#     for channel_index in range(3):

#         channel_mean = np.mean(rgb_segment[:, channel_index])

#         if abs(channel_mean) < 1e-12:
#             raise ValueError(
#                 f"{channel_names[channel_index]} channel has an invalid mean"
#             )

#         relative_rgb[:, channel_index] = (
#             (rgb_segment[:, channel_index] / channel_mean) - 1
#         ) * 100

#     common_mode = np.mean(relative_rgb, axis=1)

#     channel_residuals = relative_rgb - common_mode[:, np.newaxis]

#     fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

#     fig.suptitle(
#         f"RGB Common-Mode Analysis: {start_time}-{end_time}s"
#     )

#     # Relative changes in all three RGB channels.
#     for channel_index, channel_name in enumerate(channel_names):

#         axes[0].plot(
#             time,
#             relative_rgb[:, channel_index],
#             label=channel_name
#         )

#     axes[0].plot(
#         time,
#         common_mode,
#         linestyle="--",
#         label="Common-Mode Signal"
#     )

#     axes[0].set_title("Relative RGB Changes")
#     axes[0].set_ylabel("Relative Change (%)")
#     axes[0].legend()
#     axes[0].grid(True)

#     # Channel-specific behavior after removing the common component.
#     for channel_index, channel_name in enumerate(channel_names):

#         axes[1].plot(
#             time,
#             channel_residuals[:, channel_index],
#             label=channel_name
#         )

#     axes[1].set_title("Channel-Specific Residuals")
#     axes[1].set_xlabel("Time (seconds)")
#     axes[1].set_ylabel("Residual (%)")
#     axes[1].legend()
#     axes[1].grid(True)

#     plt.tight_layout()
#     plt.show()



# def inspect_normalized_rgb(
#     rgb_traces: np.ndarray,
#     video_timestamps: np.ndarray,
#     window_start: float,
#     window_sec: float = 15.0
# ):
#     rgb_traces = validate_rgb_traces(rgb_traces, fs=28.671786)

#     window_end = window_start + window_sec

#     window_mask = (
#         (video_timestamps >= window_start) &
#         (video_timestamps < window_end)
#     )

#     rgb_segment = rgb_traces[window_mask]

#     if len(rgb_segment) == 0:
#         raise ValueError("No RGB samples found in the selected window")

#     channel_means = np.mean(rgb_segment, axis=0)

#     normalized_rgb = rgb_segment / channel_means

#     print(f"\nNORMALIZED RGB ANALYSIS: {window_start:.1f}-{window_end:.1f}s")
#     print(f"Samples: {len(rgb_segment)}")

#     channel_names = ["Red", "Green", "Blue"]

#     for index, name in enumerate(channel_names):
#         channel = normalized_rgb[:, index]

#         print(f"\n{name}:")
#         print(f"Mean: {np.mean(channel):.6f}")
#         print(f"Standard deviation: {np.std(channel):.6f}")
#         print(f"Minimum: {np.min(channel):.6f}")
#         print(f"Maximum: {np.max(channel):.6f}")


# def plot_normalized_rgb_relationships(
#     rgb_traces: np.ndarray,
#     video_timestamps: np.ndarray,
#     window_start: float,
#     window_sec: float = 15.0
# ):
#     window_end = window_start + window_sec

#     window_mask = (
#         (video_timestamps >= window_start) &
#         (video_timestamps < window_end)
#     )

#     rgb_segment = rgb_traces[window_mask]
#     timestamps = video_timestamps[window_mask]

#     if len(rgb_segment) == 0:
#         raise ValueError("No RGB samples found in the selected window")

#     channel_means = np.mean(rgb_segment, axis=0)

#     if np.any(channel_means <= 0):
#         raise ValueError("RGB channel means must be positive")

#     normalized_rgb = rgb_segment / channel_means

#     red = normalized_rgb[:, 0]
#     green = normalized_rgb[:, 1]
#     blue = normalized_rgb[:, 2]

#     # Compare the relative channel variations.
#     red_green = red - green
#     blue_green = blue - green
#     red_blue = red - blue

#     correlation_matrix = np.corrcoef(normalized_rgb.T)

#     print(f"\nRGB CHANNEL CORRELATIONS: {window_start:.1f}-{window_end:.1f}s")
#     print(f"Red-Green:  {correlation_matrix[0, 1]:.6f}")
#     print(f"Red-Blue:   {correlation_matrix[0, 2]:.6f}")
#     print(f"Green-Blue: {correlation_matrix[1, 2]:.6f}")

#     # Plot normalized RGB traces.
#     plt.figure(figsize=(14, 5))

#     plt.plot(timestamps, red, label="Red", alpha=0.8)
#     plt.plot(timestamps, green, label="Green", alpha=0.8)
#     plt.plot(timestamps, blue, label="Blue", alpha=0.8)

#     plt.title(f"Normalized RGB Traces ({window_start}-{window_end}s)")
#     plt.xlabel("Time (seconds)")
#     plt.ylabel("Normalized intensity")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()

#     # Plot pairwise channel differences.
#     plt.figure(figsize=(14, 5))

#     plt.plot(timestamps, red_green, label="Red - Green")
#     plt.plot(timestamps, blue_green, label="Blue - Green")
#     plt.plot(timestamps, red_blue, label="Red - Blue")

#     plt.title(f"Normalized RGB Channel Differences ({window_start}-{window_end}s)")
#     plt.xlabel("Time (seconds)")
#     plt.ylabel("Relative intensity difference")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    video_path = r"data/ubfc_rppg/6-gt/vid.avi"
    model_path = r"models/face_landmarker.task"
    ground_truth_path = r"data/ubfc_rppg/6-gt/gtdump.xmp"

    # test_face_detection(video_path, model_path)

    run_m1(video_path, model_path, ground_truth_path)
