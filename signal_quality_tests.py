"""
Signal-quality diagnostics for CardioBreak Milestone 1.

These functions report properties of the RGB measurements and landmark
motion. They are diagnostics, not pass/fail proof of pulse accuracy:
strong RGB correlation or reduced frame variation does not by itself
establish better heart-rate estimation.
"""

import numpy as np


def _validate_rgb_pair(raw_rgb_signals, smoothed_rgb_signals):
    """Validate corresponding raw and smoothed RGB arrays."""

    if not isinstance(raw_rgb_signals, np.ndarray):
        raise TypeError("Raw RGB signals must be a NumPy array")

    if not isinstance(smoothed_rgb_signals, np.ndarray):
        raise TypeError("Smoothed RGB signals must be a NumPy array")

    if raw_rgb_signals.ndim != 2 or raw_rgb_signals.shape[1] != 3:
        raise ValueError("Raw RGB signals must have shape (N, 3)")

    if smoothed_rgb_signals.ndim != 2 or smoothed_rgb_signals.shape[1] != 3:
        raise ValueError("Smoothed RGB signals must have shape (N, 3)")

    if raw_rgb_signals.shape != smoothed_rgb_signals.shape:
        raise ValueError("Raw and smoothed RGB shapes must match")

    if raw_rgb_signals.shape[0] == 0:
        raise ValueError("RGB signals cannot be empty")


# ============================================================
# RGB SIGNAL VALIDATION
# ============================================================

def test_rgb_signal_shapes(raw_rgb_signals, smoothed_rgb_signals):
    """
    Verify that raw and smoothed RGB signals have matching (N, 3) shapes.

    Returns the common shape.
    """

    _validate_rgb_pair(raw_rgb_signals, smoothed_rgb_signals)

    print("RGB signal shape test passed")
    print("RGB shape:", raw_rgb_signals.shape)

    return raw_rgb_signals.shape


# ============================================================
# RGB SIGNAL QUALITY ANALYSIS
# ============================================================

def test_rgb_signal_correlation(raw_rgb_signals, smoothed_rgb_signals):
    """
    Calculate Pearson correlation independently for the R, G, and B channels.

    Frames containing a non-finite value in either array are excluded.
    A constant channel has undefined correlation and is reported as NaN.
    """

    _validate_rgb_pair(raw_rgb_signals, smoothed_rgb_signals)

    valid_frames = (
        np.all(np.isfinite(raw_rgb_signals), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals), axis=1)
    )

    raw_valid = raw_rgb_signals[valid_frames]
    smoothed_valid = smoothed_rgb_signals[valid_frames]

    if len(raw_valid) < 2:
        raise ValueError("Not enough valid frames for correlation")

    channels = ["Red", "Green", "Blue"]
    correlations = {}

    print("\nRAW VS SMOOTHED RGB CORRELATION")

    for channel_index, channel_name in enumerate(channels):
        raw_channel = raw_valid[:, channel_index]
        smoothed_channel = smoothed_valid[:, channel_index]

        if np.std(raw_channel) == 0 or np.std(smoothed_channel) == 0:
            correlation = np.nan
        else:
            correlation = float(np.corrcoef(raw_channel, smoothed_channel)[0, 1])

        correlations[channel_name] = correlation
        print(f"{channel_name} correlation:", correlation)

    return correlations


def test_rgb_frame_variation(raw_rgb_signals, smoothed_rgb_signals):
    """
    Compare average absolute frame-to-frame RGB changes.

    Only frame pairs for which both arrays are finite at both endpoints
    are included. A positive reduction means the smoothed RGB trace has
    lower frame-to-frame variation; it does not prove improved pulse accuracy.
    """

    _validate_rgb_pair(raw_rgb_signals, smoothed_rgb_signals)

    if len(raw_rgb_signals) < 2:
        raise ValueError("At least two frames are required for frame variation")

    valid_pairs = (
        np.all(np.isfinite(raw_rgb_signals[:-1]), axis=1)
        & np.all(np.isfinite(raw_rgb_signals[1:]), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals[:-1]), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals[1:]), axis=1)
    )

    if not np.any(valid_pairs):
        raise ValueError("No valid consecutive frame pairs are available")

    raw_differences = np.abs(
        raw_rgb_signals[1:][valid_pairs] - raw_rgb_signals[:-1][valid_pairs]
    )
    smoothed_differences = np.abs(
        smoothed_rgb_signals[1:][valid_pairs]
        - smoothed_rgb_signals[:-1][valid_pairs]
    )

    channels = ["Red", "Green", "Blue"]
    results = {}

    print("\nRGB FRAME-TO-FRAME VARIATION")

    for channel_index, channel_name in enumerate(channels):
        raw_variation = float(np.mean(raw_differences[:, channel_index]))
        smoothed_variation = float(np.mean(smoothed_differences[:, channel_index]))

        if raw_variation == 0:
            reduction = np.nan
        else:
            reduction = float(
                (raw_variation - smoothed_variation) / raw_variation * 100
            )

        results[channel_name] = {
            "raw_variation": raw_variation,
            "smoothed_variation": smoothed_variation,
            "reduction_percent": reduction
        }

        print(f"\n{channel_name}:")
        print("Raw variation:", raw_variation)
        print("Smoothed variation:", smoothed_variation)
        print("Reduction:", reduction, "%")

    return results


# ============================================================
# MISSING RGB FRAME ANALYSIS
# ============================================================

def _validate_rgb_trace(rgb_traces):
    if not isinstance(rgb_traces, np.ndarray):
        raise TypeError("RGB traces must be a NumPy array")

    if rgb_traces.ndim != 2 or rgb_traces.shape[1] != 3:
        raise ValueError("RGB traces must have shape (N, 3)")


def test_missing_rgb_frames(rgb_traces):
    """Count frames containing at least one NaN or infinite RGB channel."""

    _validate_rgb_trace(rgb_traces)

    missing_frames = np.any(~np.isfinite(rgb_traces), axis=1)

    total_frames = len(rgb_traces)
    missing_count = int(np.sum(missing_frames))
    valid_count = total_frames - missing_count

    missing_percentage = (
        (missing_count / total_frames) * 100
        if total_frames > 0 else np.nan
    )

    print("Total frames:", total_frames)
    print("Valid RGB frames:", valid_count)
    print("Missing RGB frames:", missing_count)
    print(f"Missing frame percentage: {missing_percentage:.2f}%")

    return {
        "total_frames": total_frames,
        "valid_frames": valid_count,
        "missing_frames": missing_count,
        "missing_percentage": missing_percentage
    }


def test_missing_rgb_gaps(rgb_traces):
    """Identify contiguous gaps of frames containing invalid RGB values."""

    _validate_rgb_trace(rgb_traces)

    missing_frames = np.any(~np.isfinite(rgb_traces), axis=1)
    missing_indices = np.where(missing_frames)[0]

    if len(missing_indices) == 0:
        print("No missing RGB gaps detected")
        return []

    gaps = []
    gap_start = int(missing_indices[0])
    gap_end = int(missing_indices[0])

    for index in missing_indices[1:]:
        index = int(index)

        if index == gap_end + 1:
            gap_end = index
        else:
            gaps.append((gap_start, gap_end))
            gap_start = index
            gap_end = index

    gaps.append((gap_start, gap_end))

    gap_lengths = [end - start + 1 for start, end in gaps]

    print("\nMISSING RGB GAP ANALYSIS")
    print("Number of missing gaps:", len(gaps))
    print("Longest missing gap:", max(gap_lengths), "frames")
    print("Average missing gap:", float(np.mean(gap_lengths)), "frames")
    print("\nGap locations:")

    for start, end in gaps:
        print(f"Frames {start} to {end} ({end - start + 1} frames)")

    return gaps


# ============================================================
# LANDMARK SMOOTHING ANALYSIS
# ============================================================

def test_landmark_smoothing(raw_motion, smoothed_motion):
    """
    Compare average raw and smoothed landmark displacement.

    Inputs are frame-to-frame displacement sequences, not coordinates.
    """

    raw_motion = np.asarray(raw_motion, dtype=np.float64)
    smoothed_motion = np.asarray(smoothed_motion, dtype=np.float64)

    if raw_motion.ndim != 1 or smoothed_motion.ndim != 1:
        raise ValueError("Landmark movement measurements must be one-dimensional")

    if len(raw_motion) == 0 or len(smoothed_motion) == 0:
        raise ValueError("Landmark movement measurements cannot be empty")

    if raw_motion.shape != smoothed_motion.shape:
        raise ValueError("Raw and smoothed movement arrays must have matching shapes")

    if not np.all(np.isfinite(raw_motion)) or not np.all(np.isfinite(smoothed_motion)):
        raise ValueError("Landmark movement measurements must be finite")

    if np.any(raw_motion < 0) or np.any(smoothed_motion < 0):
        raise ValueError("Landmark displacement values cannot be negative")

    raw_average = float(np.mean(raw_motion))
    smoothed_average = float(np.mean(smoothed_motion))

    if raw_average == 0:
        reduction = np.nan
    else:
        reduction = float((raw_average - smoothed_average) / raw_average * 100)

    print("\nLANDMARK MOVEMENT COMPARISON")
    print("Raw average landmark movement:", raw_average)
    print("Smoothed average landmark movement:", smoothed_average)
    print("Movement reduction:", reduction, "%")

    return {
        "raw_average": raw_average,
        "smoothed_average": smoothed_average,
        "reduction_percent": reduction
    }


# ============================================================
# VISUALIZATION
# ============================================================

def plot_reference_heart_rate(timestamps, reference_hr):
    """
    Plot reference HR against elapsed time.

    The input timestamps are expected in milliseconds, as stored in gtdump.xmp.
    """

    timestamps = np.asarray(timestamps, dtype=np.float64)
    reference_hr = np.asarray(reference_hr, dtype=np.float64)

    if timestamps.ndim != 1 or reference_hr.ndim != 1:
        raise ValueError("Timestamps and reference HR must be one-dimensional")

    if len(timestamps) < 2 or len(timestamps) != len(reference_hr):
        raise ValueError("Timestamps and reference HR must have matching lengths")

    if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(reference_hr)):
        raise ValueError("Timestamps and reference HR must contain finite values")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be strictly increasing")

    if np.any(reference_hr <= 0):
        raise ValueError("Reference HR values must be positive")

    import matplotlib.pyplot as plt

    timestamps_seconds = (timestamps - timestamps[0]) / 1000.0

    plt.figure(figsize=(12, 5))
    plt.plot(timestamps_seconds, reference_hr)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Heart Rate (BPM)")
    plt.title("UBFC Ground Truth Heart Rate")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
