
"""
Milestone 1: rPPG Pulse Extraction & Validation (UBFC-rPPG).

Implements:
- 4th-order zero-phase Butterworth bandpass filtering (0.7-3.0 Hz).
- Green, CHROM, and POS pulse extraction algorithms.
- FFT spectral peak BPM estimation.
- Heart rate evaluation against ground truth.
"""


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
import mediapipe as mp
import hashlib

from pathlib import Path
import zipfile


from signal_quality_tests import (
    test_rgb_signal_shapes,
    test_rgb_signal_correlation,
    test_rgb_frame_variation,
    test_landmark_smoothing,
    test_missing_rgb_frames,
    test_missing_rgb_gaps,
    plot_reference_heart_rate,
)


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

CACHE_VERSION = 1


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

    sos = signal.butter(
        4,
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
    fs: float = 30.0
) -> np.ndarray:

    rgb_traces = validate_rgb_traces(rgb_traces, fs)

    green = rgb_traces[:, 1]
    pulse = filter_rppg(green, fs)

    return pulse


"""
Extracts a pulse signal using the CHROM algorithm.

This function:
- Validates the RGB traces and window duration.
- Divides the RGB traces into overlapping windows.
- Calculates the CHROM Xs and Ys chrominance signals.
- Estimates the alpha weighting factor for each window.
- Reconstructs the pulse using overlapping window contributions.
- Applies the rPPG bandpass filter.

Returns the filtered CHROM pulse signal.
"""
def extract_chrom(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6
) -> np.ndarray:

    rgb_traces = validate_rgb_traces(rgb_traces, fs)

    if not np.isfinite(win_sec) or win_sec <= 0:
        raise ValueError("Window duration must be positive and finite")

    win_samples = int(round(win_sec * fs))

    if len(rgb_traces) < win_samples:
        raise ValueError("Video is too short for a CHROM window")

    step = win_samples // 2

    if step <= 0:
        raise ValueError("Step must be a positive number AND greater than 0")

    pulse_sum = np.zeros(len(rgb_traces))
    weight_sum = np.zeros(len(rgb_traces))

    starts = list(range(0, len(rgb_traces) - win_samples + 1, step))

    last_start = len(rgb_traces) - win_samples

    if starts[-1] != last_start:
        starts.append(last_start)

    for start in starts:

        end = start + win_samples
        window = rgb_traces[start:end]

        R = window[:, 0]
        G = window[:, 1]
        B = window[:, 2]

        Xs = 3 * R - 2 * G
        Ys = 1.5 * R + G - 1.5 * B

        Xs = signal.detrend(Xs, type="linear")
        Ys = signal.detrend(Ys, type="linear")

        if np.std(Ys) < 1e-8:
            alpha = 0.0
        else:
            alpha = np.std(Xs) / np.std(Ys)

        window_pulse = Xs - alpha * Ys

        window_pulse -= np.mean(window_pulse)

        pulse_sum[start:end] += window_pulse
        weight_sum[start:end] += 1

    if np.any(weight_sum == 0):
        raise ValueError("Some frames were not covered by CHROM windows")

    pulse = pulse_sum / weight_sum
    pulse = filter_rppg(pulse, fs)

    return pulse


"""
Extracts a pulse signal using the POS algorithm.

This function:
- Validates the RGB traces and window duration.
- Divides the RGB traces into overlapping windows.
- Normalizes the RGB channels within each window.
- Calculates the POS S1 and S2 signals.
- Estimates the alpha weighting factor.
- Reconstructs the pulse using overlapping window contributions.
- Applies the rPPG bandpass filter.

Returns the filtered POS pulse signal.
"""
def extract_pos(
    rgb_traces: np.ndarray,
    fs: float = 30.0,
    win_sec: float = 1.6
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
        raise ValueError("Step must be a positive number AND greater than zero")

    pulse_sum = np.zeros(len(rgb_traces))
    weight_sum = np.zeros(len(rgb_traces))

    starts = list(range(0, len(rgb_traces) - win_samples + 1, step))

    last_start = len(rgb_traces) - win_samples

    if starts[-1] != last_start:
        starts.append(last_start)

    for start in starts:

        end = start + win_samples
        window = rgb_traces[start:end]

        R = window[:, 0]
        G = window[:, 1]
        B = window[:, 2]

        mean_R = np.mean(R)
        mean_G = np.mean(G)
        mean_B = np.mean(B)

        if min(abs(mean_R), abs(mean_G), abs(mean_B)) < 1e-8:
            raise ValueError("RGB channel mean is too close to zero")

        R_norm = (R / mean_R) - 1
        G_norm = (G / mean_G) - 1
        B_norm = (B / mean_B) - 1

        S1 = G_norm - B_norm
        S2 = -2 * R_norm + G_norm + B_norm

        std_S1 = np.std(S1)
        std_S2 = np.std(S2)

        if std_S2 < 1e-8:
            alpha = 0.0
        else:
            alpha = std_S1 / std_S2

        window_pulse = S1 + alpha * S2
        window_pulse -= np.mean(window_pulse)

        pulse_sum[start:end] += window_pulse
        weight_sum[start:end] += 1

    if np.any(weight_sum == 0):
        raise ValueError("Some frames were not covered by POS windows")

    pulse = pulse_sum / weight_sum

    # print("Reconstructed POS mean:", np.mean(pulse))
    # print("Reconstructed POS std:", np.std(pulse))

    filtered_pulse = filter_rppg(pulse, fs)

    return filtered_pulse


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

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive and finite")

    if fs <= 6.0:
        raise ValueError("Sampling frequency is too low for the physiological range")

    window = np.hanning(len(pulse))
    windowed_pulse = pulse * window

    n_fft = len(pulse) * 4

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


# ============================================================
# FACE LANDMARKER INITIALIZATION
# ============================================================

"""
Initializes the MediaPipe Face Landmarker.

This function:
- Configures the model asset location.
- Sets the detector to video running mode.
- Configures the detector to process one face.
- Creates and returns the Face Landmarker object.

Args:
    model_path: Path to the .task model file.

Returns:
    Initialized Face Landmarker object.
"""
def create_face_landmarker(model_path):

    # Configure the location of the face landmark model.
    base_options = mp.tasks.BaseOptions(
        model_asset_path=model_path
    )

    # Configure the detector's operating settings.
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1
    )

    # Create the Face Landmarker using the configuration.
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )

    return landmarker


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

    if not isinstance(frame_index, (int, np.integer)) or frame_index < 0:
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

    # Extract upper forehead boundary landmarks.
    upper_points = get_landmark_points(
        landmarks,
        boundaries["upper"],
        width,
        height
    )

    # Extract lower forehead boundary landmarks.
    lower_points = get_landmark_points(
        landmarks,
        boundaries["lower"],
        width,
        height
    )

    # Combine both boundaries into a closed polygon.
    forehead_polygon = np.vstack((
        upper_points,
        lower_points[::-1]
    ))

    # Create an empty mask.
    roi_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    # Fill the forehead polygon.
    cv2.fillPoly(
        roi_mask,
        [forehead_polygon],
        255
    )

    roi_mask = erode_roi_mask(roi_mask)

    return roi_mask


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
    8. Visualizes the individual and combined ROI masks.
    9. Releases the MediaPipe and video capture resources.
"""
def test_face_detection(video_path, model_path):

    # VIDEO INITIALIZATION
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    ret, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_index = 0

    if not ret:
        cap.release()
        raise RuntimeError("Could not read first frame")

    # MEDIAPIPE INITIALIZATION
    landmarker = create_face_landmarker(model_path)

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

        # Visualize the forehead ROI.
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

    # Release video capture and MediaPipe resources.
    landmarker.close()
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
def extract_video_rgb_signals(video_path, model_path):

    # VIDEO INITIALIZATION
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    # RETRIEVE VIDEO FPS
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    landmarker = None

    try:
        landmarker = create_face_landmarker(model_path)
        frame_index = 0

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

            timestamp_ms = calculate_timestamp(frame_index, fps)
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
                    # Construct cheek masks using smoothed coordinates.
                    eye_points = get_landmark_points(
                        smoothed_coordinates,
                        eye_indices,
                        width,
                        height
                    )

                    mouth_points = get_landmark_points(
                        smoothed_coordinates,
                        mouth_indices,
                        width,
                        height
                    )

                    lower_cheek_points = calculate_lower_cheek_boundary(
                        eye_points,
                        mouth_points
                    )

                    left_cheek_mask = create_left_cheek_roi_mask(
                        smoothed_coordinates,
                        lower_cheek_points[1],
                        face_oval_indices,
                        width,
                        height
                    )

                    right_cheek_mask = create_right_cheek_roi_mask(
                        smoothed_coordinates,
                        lower_cheek_points[0],
                        face_oval_indices,
                        width,
                        height
                    )

                    # Construct cheek masks using raw coordinates.
                    raw_eye_points = get_landmark_points(
                        raw_coordinates,
                        eye_indices,
                        width,
                        height
                    )

                    raw_mouth_points = get_landmark_points(
                        raw_coordinates,
                        mouth_indices,
                        width,
                        height
                    )

                    raw_lower_cheek_points = calculate_lower_cheek_boundary(
                        raw_eye_points,
                        raw_mouth_points
                    )

                    raw_first_cheek_mask = create_left_cheek_roi_mask(
                        raw_coordinates,
                        raw_lower_cheek_points[1],
                        face_oval_indices,
                        width,
                        height
                    )

                    raw_second_cheek_mask = create_right_cheek_roi_mask(
                        raw_coordinates,
                        raw_lower_cheek_points[0],
                        face_oval_indices,
                        width,
                        height
                    )

                    # Extract raw RGB measurements.
                    raw_first_cheek_mean = extract_roi_mean_rgb(
                        rgb_frame,
                        raw_first_cheek_mask
                    )

                    raw_second_cheek_mean = extract_roi_mean_rgb(
                        rgb_frame,
                        raw_second_cheek_mask
                    )

                    raw_frame_rgb_mean = np.mean(
                        [raw_first_cheek_mean, raw_second_cheek_mean],
                        axis=0
                    )

                    # Extract smoothed RGB measurements.
                    left_cheek_mean = extract_roi_mean_rgb(
                        rgb_frame,
                        left_cheek_mask
                    )

                    right_cheek_mean = extract_roi_mean_rgb(
                        rgb_frame,
                        right_cheek_mask
                    )

                    frame_rgb_mean = np.mean(
                        [left_cheek_mean, right_cheek_mean],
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
        cap.release()

        if landmarker is not None:
            landmarker.close()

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
- Generates baseline Green, CHROM, and POS pulse signals.
- Simulates two missing-frame gaps.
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

    # 1. Generate baseline pulse signals.
    baseline_green = extract_green(smoothed_rgb_signals, fs=fps)
    baseline_chrom = extract_chrom(smoothed_rgb_signals, fs=fps)
    baseline_pos = extract_pos(smoothed_rgb_signals, fs=fps)

    # 2. Simulate two missing-frame gaps.
    test_rgb = smoothed_rgb_signals.copy()

    test_rgb[100:103] = np.nan
    test_rgb[500:505] = np.nan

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

    for name, baseline, test in comparisons:

        correlation = np.corrcoef(baseline, test)[0, 1]
        mae = np.mean(np.abs(baseline - test))
        rmse = np.sqrt(np.mean((baseline - test) ** 2))

        baseline_bpm = estimate_bpm_fft(baseline, fs=fps)
        test_bpm = estimate_bpm_fft(test, fs=fps)

        print(f"\n{name}")
        print("Correlation:", correlation)
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("Baseline BPM:", baseline_bpm)
        print("Interpolated BPM:", test_bpm)
        print("BPM difference:", abs(baseline_bpm - test_bpm))


"""
Validates FFT BPM estimation using synthetic signals with known heart rates.

This test:
- Generates sinusoidal signals at predefined BPM values.
- Adds a small amount of random noise.
- Estimates BPM using the FFT implementation.
- Calculates the estimation error.
- Checks whether the error is within 1 BPM.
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


"""
Validates the rPPG Butterworth bandpass filter.

This test:
- Generates sinusoidal signals at different frequencies.
- Applies the rPPG bandpass filter.
- Measures RMS before and after filtering.
- Calculates the attenuation ratio.
- Checks whether frequencies inside and outside the passband
  meet the expected attenuation conditions.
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

    for frequency in test_frequencies:

        # Generate a sinusoidal signal.
        original = np.sin(2 * np.pi * frequency * timestamps)

        # Apply the rPPG bandpass filter.
        filtered = filter_rppg(original, fs=fs)

        # Measure RMS before and after filtering.
        original_rms = np.sqrt(np.mean(original[middle] ** 2))
        filtered_rms = np.sqrt(np.mean(filtered[middle] ** 2))

        attenuation_ratio = filtered_rms / original_rms

        expected = 0.7 <= frequency <= 3.0

        if expected:
            passed = attenuation_ratio >= 0.9
        else:
            passed = attenuation_ratio <= 0.1

        print(
            f"Frequency: {frequency:.1f} Hz | "
            f"Attenuation ratio: {attenuation_ratio:.6f} | "
            f"{'PASS' if passed else 'FAIL'}"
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
- Prints the evaluation results.

Returns are not explicitly provided by this function.
"""
def evaluate_hr_methods(
    pulse_signals,
    video_timestamps,
    ground_truth_timestamps,
    reference_hr,
    overlap_duration,
    window_sec=15.0,
    step_sec=5.0
):

    edge_margin = 2.0

    results = {
        "Green": [],
        "CHROM": [],
        "POS": []
    }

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
                fs=1.0 / (video_timestamps[1] - video_timestamps[0])
            )

            results[name].append(
                (window_start, reference_bpm, estimated_bpm)
            )

        window_start += step_sec

    print("\nGROUND-TRUTH HR EVALUATION")

    for name, measurements in results.items():

        if not measurements:
            print(f"\n{name}: No valid evaluation windows")
            continue

        reference_values = np.array([
            item[1] for item in measurements
        ])

        predicted_values = np.array([
            item[2] for item in measurements
        ])

        errors = predicted_values - reference_values

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        mean_error = np.mean(errors)

        correlation = np.nan

        if (
            np.std(reference_values) > 0 and
            np.std(predicted_values) > 0
        ):
            correlation = np.corrcoef(
                reference_values,
                predicted_values
            )[0, 1]

        print(f"\n{name}")
        print("Evaluation windows:", len(measurements))
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("Mean Error:", mean_error)

        print("\nWindow-by-window comparison:")
        print("Start (s) | Reference | Predicted | Absolute Error")

        for start, reference, predicted in measurements:

            print(
                f"{start:8.1f} | "
                f"{reference:9.2f} | "
                f"{predicted:9.2f} | "
                f"{abs(predicted - reference):14.2f}"
            )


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
    ground_truth_path: str
):

    print("Running Milestone 1...")

    # Load ground-truth data.
    ground_truth = np.loadtxt(ground_truth_path, delimiter=",")

    if ground_truth.ndim != 2 or ground_truth.shape[1] != 4:
        raise ValueError("Invalid ground-truth data format")

    timestamps = ground_truth[:, 0]
    reference_hr = ground_truth[:, 1]

    if not np.all(np.isfinite(ground_truth)):
        raise ValueError("Ground-truth data contains invalid values")

    ground_truth_timestamps = (timestamps - timestamps[0]) / 1000.0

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

    # Analyze missing RGB frames before interpolation.
    print("\nRAW RGB QUALITY")

    test_missing_rgb_frames(raw_rgb_signals)
    test_missing_rgb_gaps(raw_rgb_signals)

    print("\nSMOOTHED RGB QUALITY")

    test_missing_rgb_frames(smoothed_rgb_signals)
    test_missing_rgb_gaps(smoothed_rgb_signals)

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
    video_timestamps = np.arange(len(processed_rgb_signals)) / fps

    overlap_duration = min(
        video_timestamps[-1],
        ground_truth_timestamps[-1]
    )

    print("\nVideo FPS:", fps)
    print("Video duration:", video_timestamps[-1])
    print("Ground-truth duration:", ground_truth_timestamps[-1])

    # --------------------------------------------------------
    # PULSE SIGNAL EXTRACTION
    # --------------------------------------------------------

    green_pulse = extract_green(processed_rgb_signals, fs=fps)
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

    evaluate_hr_methods(
        pulse_signals,
        video_timestamps,
        ground_truth_timestamps,
        reference_hr,
        overlap_duration
    )


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    video_path = r"data/ubfc_rppg/6-gt/vid.avi"
    model_path = r"models/face_landmarker.task"
    ground_truth_path = r"data/ubfc_rppg/6-gt/gtdump.txt"

    # test_face_detection(video_path, model_path)

    run_m1(video_path, model_path, ground_truth_path)
