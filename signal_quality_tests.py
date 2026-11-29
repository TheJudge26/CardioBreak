
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# RGB SIGNAL VALIDATION
# ============================================================

"""
Tests whether raw and smoothed RGB signals have valid and matching shapes.

This test ensures that:
- Both inputs are NumPy arrays.
- Both arrays have exactly two dimensions.
- Each frame contains three RGB channel values.
- Both arrays contain the same number of frames.

This is important because subsequent signal-quality comparisons
require corresponding raw and smoothed RGB measurements.
"""
def test_rgb_signal_shapes(raw_rgb_signals, smoothed_rgb_signals):

    if not isinstance(raw_rgb_signals, np.ndarray):
        raise TypeError("Raw RGB signals must be a NumPy array")

    if not isinstance(smoothed_rgb_signals, np.ndarray):
        raise TypeError("Smoothed RGB signals must be a NumPy array")

    if raw_rgb_signals.ndim != 2 or raw_rgb_signals.shape[1] != 3:
        raise ValueError("Invalid raw RGB signal shape")

    if smoothed_rgb_signals.ndim != 2 or smoothed_rgb_signals.shape[1] != 3:
        raise ValueError("Invalid smoothed RGB signal shape")

    if raw_rgb_signals.shape != smoothed_rgb_signals.shape:
        raise ValueError("Raw and smoothed RGB shapes must match")

    print("RGB signal shape test passed")
    print("RGB shape:", raw_rgb_signals.shape)


# ============================================================
# RGB SIGNAL QUALITY ANALYSIS
# ============================================================

"""
Compares raw and smoothed RGB signals using Pearson correlation.

This test evaluates whether EMA landmark smoothing preserves
the temporal behavior of the original RGB measurements.

It:
- Identifies frames containing valid measurements in both arrays.
- Extracts corresponding raw and smoothed RGB values.
- Calculates the correlation independently for each RGB channel.
- Prints the correlation results.

A correlation close to 1.0 indicates strong positive similarity
between the raw and smoothed RGB signals.
"""
def test_rgb_signal_correlation(raw_rgb_signals, smoothed_rgb_signals):

    valid_frames = (
        np.all(np.isfinite(raw_rgb_signals), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals), axis=1)
    )

    raw_valid_frames = raw_rgb_signals[valid_frames]
    smoothed_valid_frames = smoothed_rgb_signals[valid_frames]

    if len(raw_valid_frames) < 2:
        raise ValueError("Not enough valid frames for correlation")

    channels = ["Red", "Green", "Blue"]

    print("\nRAW VS SMOOTHED RGB CORRELATION")

    for channel_index, channel_name in enumerate(channels):

        correlation = np.corrcoef(
            raw_valid_frames[:, channel_index],
            smoothed_valid_frames[:, channel_index]
        )[0, 1]

        print(f"{channel_name} correlation:", correlation)


"""
Compares raw and smoothed RGB frame-to-frame variation.

This test evaluates whether EMA landmark smoothing reduces
fluctuations between consecutive RGB measurements.

It:
- Identifies consecutive frame pairs with valid RGB measurements.
- Calculates the absolute difference between consecutive frames.
- Calculates average variation for each RGB channel.
- Calculates the percentage reduction achieved by smoothing.

A positive reduction indicates lower frame-to-frame RGB variation
in the smoothed measurements.
"""
def test_rgb_frame_variation(raw_rgb_signals, smoothed_rgb_signals):

    valid_pairs = (
        np.all(np.isfinite(raw_rgb_signals[:-1]), axis=1)
        & np.all(np.isfinite(raw_rgb_signals[1:]), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals[:-1]), axis=1)
        & np.all(np.isfinite(smoothed_rgb_signals[1:]), axis=1)
    )

    raw_valid = raw_rgb_signals[:-1][valid_pairs]
    raw_next = raw_rgb_signals[1:][valid_pairs]

    smoothed_valid = smoothed_rgb_signals[:-1][valid_pairs]
    smoothed_next = smoothed_rgb_signals[1:][valid_pairs]

    if len(raw_valid) == 0:
        raise ValueError("Not enough valid consecutive frames")

    raw_differences = np.abs(raw_next - raw_valid)
    smoothed_differences = np.abs(smoothed_next - smoothed_valid)

    channels = ["Red", "Green", "Blue"]

    print("\nRGB FRAME-TO-FRAME VARIATION")

    for channel_index, channel_name in enumerate(channels):

        raw_variation = np.mean(raw_differences[:, channel_index])
        smoothed_variation = np.mean(smoothed_differences[:, channel_index])

        if raw_variation == 0:
            reduction = np.nan
        else:
            reduction = (
                (raw_variation - smoothed_variation)
                / raw_variation
            ) * 100

        print(f"\n{channel_name}:")
        print("Raw variation:", raw_variation)
        print("Smoothed variation:", smoothed_variation)
        print("Reduction:", reduction, "%")


# ============================================================
# MISSING RGB FRAME ANALYSIS
# ============================================================

"""
Analyzes the number and percentage of frames containing missing RGB values.

A frame is considered missing if at least one of its RGB channels
contains a NaN or infinite value.

This test:
- Identifies frames containing invalid RGB measurements.
- Counts valid and missing frames.
- Calculates the percentage of missing frames.
- Prints the results.
"""
def test_missing_rgb_frames(rgb_traces):

    missing_frames = np.any(~np.isfinite(rgb_traces), axis=1)

    total_frames = len(rgb_traces)
    missing_count = np.sum(missing_frames)
    valid_count = total_frames - missing_count

    print("Total frames:", total_frames)
    print("Valid RGB frames:", valid_count)
    print("Missing RGB frames:", missing_count)

    if total_frames > 0:
        missing_percentage = (missing_count / total_frames) * 100
        print(f"Missing frame percentage: {missing_percentage:.2f}%")


"""
Identifies and analyzes consecutive gaps of missing RGB measurements.

This test:
- Identifies frames containing invalid RGB measurements.
- Groups consecutive missing frames into individual gaps.
- Calculates the number of missing gaps.
- Calculates the longest and average gap lengths.
- Prints the frame locations of each gap.

This helps evaluate how missing RGB measurements are distributed
throughout the video.
"""
def test_missing_rgb_gaps(rgb_traces):

    missing_frames = np.any(~np.isfinite(rgb_traces), axis=1)
    missing_indices = np.where(missing_frames)[0]

    if len(missing_indices) == 0:
        print("No missing RGB gaps detected")
        return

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

    gap_lengths = [
        end - start + 1
        for start, end in gaps
    ]

    print("\nMISSING RGB GAP ANALYSIS")
    print("Number of missing gaps:", len(gaps))
    print("Longest missing gap:", max(gap_lengths), "frames")
    print("Average missing gap:", np.mean(gap_lengths), "frames")

    print("\nGap locations:")

    for start, end in gaps:
        print(f"Frames {start} to {end} ({end - start + 1} frames)")


# ============================================================
# LANDMARK SMOOTHING ANALYSIS
# ============================================================

"""
Compares raw and smoothed landmark movement.

This test evaluates whether EMA smoothing reduces landmark
movement between consecutive video frames.

It:
- Receives the average raw landmark displacement.
- Receives the average smoothed landmark displacement.
- Calculates the percentage reduction in movement.
- Prints the comparison results.

A positive reduction indicates that EMA smoothing reduces
frame-to-frame landmark movement.
"""
def test_landmark_smoothing(raw_motion, smoothed_motion):

    if len(raw_motion) == 0 or len(smoothed_motion) == 0:
        raise ValueError("Landmark movement measurements cannot be empty")

    raw_average = np.mean(raw_motion)
    smoothed_average = np.mean(smoothed_motion)

    if not np.isfinite(raw_average) or not np.isfinite(smoothed_average):
        raise ValueError("Landmark movement measurements must be finite")

    if raw_average == 0:
        reduction = np.nan
    else:
        reduction = (
            (raw_average - smoothed_average)
            / raw_average
        ) * 100

    print("\nLANDMARK MOVEMENT COMPARISON")
    print("Raw average landmark movement:", raw_average)
    print("Smoothed average landmark movement:", smoothed_average)
    print("Movement reduction:", reduction, "%")


# ============================================================
# VISUALIZATION
# ============================================================

"""
Plots the ground-truth heart rate over time.

This visualization:
- Converts the provided timestamps from milliseconds to seconds.
- Plots the reference heart rate against elapsed time.
- Adds axis labels, a title, and a grid.

This helps visualize how the reference heart rate changes
throughout the video.
"""
def plot_reference_heart_rate(timestamps, reference_hr):

    timestamps_seconds = (
        timestamps - timestamps[0]
    ) / 1000.0

    plt.figure(figsize=(12, 5))

    plt.plot(timestamps_seconds, reference_hr)

    plt.xlabel("Time (seconds)")
    plt.ylabel("Heart Rate (BPM)")
    plt.title("UBFC Ground Truth Heart Rate")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ============================================================
# MILESTONE 1 TESTING
# ============================================================

"""
Example calls for testing RGB signal quality and landmark smoothing.

Uncomment the required calls when testing the corresponding functions.
"""

# raw_rgb_signals, smoothed_rgb_signals, raw_motion, smoothed_motion, fps = extract_video_rgb_signals(
#     video_path,
#     model_path
# )

# RGB signal validation
# test_rgb_signal_shapes(raw_rgb_signals, smoothed_rgb_signals)

# RGB signal quality
# test_rgb_signal_correlation(raw_rgb_signals, smoothed_rgb_signals)
# test_rgb_frame_variation(raw_rgb_signals, smoothed_rgb_signals)

# Missing RGB frame analysis
# test_missing_rgb_frames(raw_rgb_signals)
# test_missing_rgb_frames(smoothed_rgb_signals)

# test_missing_rgb_gaps(raw_rgb_signals)
# test_missing_rgb_gaps(smoothed_rgb_signals)

# Landmark smoothing analysis
# test_landmark_smoothing(raw_motion, smoothed_motion)
