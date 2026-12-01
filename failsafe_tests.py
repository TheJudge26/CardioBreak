"""
Fail-Safe and Signal Processing Tests for CardioBreak Milestone 1 (rPPG).

Run from this directory:
    python failsafe_tests.py

The suite uses unittest assertions so a failed check produces a non-zero
exit status. Synthetic tests validate code behavior; they do not replace
evaluation on real UBFC-rPPG videos.
"""

import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import tempfile
import numpy as np

from signal_quality_tests import (
    test_rgb_signal_shapes,
    test_rgb_signal_correlation,
    test_rgb_frame_variation,
    test_missing_rgb_frames,
    test_missing_rgb_gaps,
    test_landmark_smoothing,
)

from m1_rppg import (
    validate_rgb_traces,
    filter_rppg,
    extract_green,
    extract_chrom,
    extract_pos,
    estimate_bpm_fft,
    interpolate_missing_rgb,
    load_ubfc_ground_truth,
    test_fft_known_heart_rates,
    test_bandpass_filter,
    test_interpolation_signal_effect,
    evaluate_hr_methods,
    run_m1,
    create_face_landmarker,
    calculate_timestamp,
)

FS = 30.0
RNG = np.random.default_rng(42)


def make_rgb_trace(duration=20.0, bpm=72.0, noise=0.0):
    """Create three positive RGB channels with a shared pulse modulation."""

    t = np.arange(int(FS * duration), dtype=np.float64) / FS
    phase = 2 * np.pi * (bpm / 60.0) * t

    # Give the three channels slightly different pulsatile mixtures.
    # This avoids the degenerate case where perfectly proportional RGB
    # channels cause the CHROM projection to cancel the pulse completely.
    red_pulse = np.sin(phase) + 0.20 * np.cos(phase)
    green_pulse = np.sin(phase) - 0.10 * np.cos(phase)
    blue_pulse = np.sin(phase) + 0.15 * np.cos(phase)

    red_pulse += RNG.normal(0.0, noise, len(t))
    green_pulse += RNG.normal(0.0, noise, len(t))
    blue_pulse += RNG.normal(0.0, noise, len(t))

    red = 120.0 + 1.0 * red_pulse
    green = 140.0 + 1.5 * green_pulse
    blue = 100.0 + 0.8 * blue_pulse

    return np.column_stack((red, green, blue))


class TestInputValidation(unittest.TestCase):

    def test_valid_rgb_trace_is_accepted(self):
        validated = validate_rgb_traces(
            np.ones((10, 3), dtype=np.float64),
            FS
        )
        self.assertEqual(validated.shape, (10, 3))

    def test_invalid_rgb_shapes_are_rejected(self):
        invalid = [
            np.array([]),
            np.ones((4, 2)),
            np.ones((4, 3, 1))
        ]

        for rgb in invalid:
            with self.subTest(shape=rgb.shape):
                with self.assertRaises(ValueError):
                    validate_rgb_traces(rgb, FS)

    def test_non_finite_rgb_values_are_rejected(self):
        for invalid_value in (np.nan, np.inf, -np.inf):
            rgb = np.ones((10, 3))
            rgb[3, 1] = invalid_value

            with self.subTest(value=invalid_value):
                with self.assertRaises(ValueError):
                    validate_rgb_traces(rgb, FS)

    def test_invalid_sampling_frequencies_are_rejected(self):
        rgb = np.ones((10, 3))

        for invalid_fs in (0, -30, np.nan, np.inf, -np.inf):
            with self.subTest(fs=invalid_fs):
                with self.assertRaises(ValueError):
                    validate_rgb_traces(rgb, invalid_fs)

    def test_filter_rejects_invalid_signals(self):
        invalid_signals = [
            np.array([]),
            np.ones((3, 3)),
            np.array([1.0, np.nan, 2.0]),
            np.array([1.0, np.inf, 2.0])
        ]

        for sig in invalid_signals:
            with self.subTest(shape=sig.shape):
                with self.assertRaises(ValueError):
                    filter_rppg(sig, FS)

    def test_filter_rejects_invalid_sampling_frequency(self):
        sig = np.sin(np.arange(300) / 10)

        for invalid_fs in (0, -1, np.nan, np.inf):
            with self.subTest(fs=invalid_fs):
                with self.assertRaises(ValueError):
                    filter_rppg(sig, invalid_fs)

    def test_filter_rejects_invalid_frequency_range(self):
        sig = np.sin(np.arange(300) / 10)

        with self.assertRaises(ValueError):
            filter_rppg(sig, FS, low_hz=3.0, high_hz=0.7)

        with self.assertRaises(ValueError):
            filter_rppg(sig, FS, low_hz=0.7, high_hz=FS / 2)

    def test_filter_rejects_signal_shorter_than_sos_pad_length(self):
        with self.assertRaises(ValueError):
            filter_rppg(np.ones(5), FS)

    def test_fft_rejects_flat_signal(self):
        with self.assertRaises(ValueError):
            estimate_bpm_fft(np.ones(300), FS)

    def test_fft_rejects_non_finite_signal(self):
        pulse = np.ones(300)
        pulse[100] = np.nan

        with self.assertRaises(ValueError):
            estimate_bpm_fft(pulse, FS)


class TestAlgorithmValidation(unittest.TestCase):

    def setUp(self):
        self.valid_rgb = make_rgb_trace(duration=20.0, bpm=72.0)

    def test_green_rejects_invalid_rgb(self):
        with self.assertRaises(ValueError):
            extract_green(np.ones((10, 2)), FS)

    def test_chrom_rejects_invalid_rgb(self):
        with self.assertRaises(ValueError):
            extract_chrom(np.ones((10, 2)), FS)

    def test_pos_rejects_invalid_rgb(self):
        with self.assertRaises(ValueError):
            extract_pos(np.ones((10, 2)), FS)

    def test_chrom_rejects_invalid_window_durations(self):
        for win_sec in (0, -1, np.nan, np.inf):
            with self.subTest(win_sec=win_sec):
                with self.assertRaises(ValueError):
                    extract_chrom(self.valid_rgb, FS, win_sec)

    def test_pos_rejects_invalid_window_durations(self):
        for win_sec in (0, -1, np.nan, np.inf):
            with self.subTest(win_sec=win_sec):
                with self.assertRaises(ValueError):
                    extract_pos(self.valid_rgb, FS, win_sec)

    def test_chrom_rejects_windows_that_round_to_zero_or_one_sample(self):
        for win_sec in (0.01, 0.02):
            with self.subTest(win_sec=win_sec):
                with self.assertRaises(ValueError):
                    extract_chrom(self.valid_rgb, FS, win_sec)

    def test_pos_rejects_windows_that_round_to_zero_or_one_sample(self):
        for win_sec in (0.01, 0.02):
            with self.subTest(win_sec=win_sec):
                with self.assertRaises(ValueError):
                    extract_pos(self.valid_rgb, FS, win_sec)

    def test_chrom_rejects_video_shorter_than_window(self):
        with self.assertRaises(ValueError):
            extract_chrom(np.full((20, 3), 120.0), FS, 1.6)

    def test_pos_rejects_video_shorter_than_window(self):
        with self.assertRaises(ValueError):
            extract_pos(np.full((20, 3), 120.0), FS, 1.6)

    def test_chrom_rejects_zero_mean_rgb_channel(self):
        rgb = self.valid_rgb.copy()
        rgb[:, 0] = 0.0

        with self.assertRaises(ValueError):
            extract_chrom(rgb, FS)

    def test_pos_rejects_zero_mean_rgb_channel(self):
        rgb = self.valid_rgb.copy()
        rgb[:, 0] = 0.0

        with self.assertRaises(ValueError):
            extract_pos(rgb, FS)

    def test_green_chrom_pos_return_finite_equal_length_signals(self):
        green = extract_green(self.valid_rgb, FS)
        chrom = extract_chrom(self.valid_rgb, FS)
        pos = extract_pos(self.valid_rgb, FS)

        for pulse in (green, chrom, pos):
            self.assertEqual(pulse.ndim, 1)
            self.assertEqual(len(pulse), len(self.valid_rgb))
            self.assertTrue(np.all(np.isfinite(pulse)))




class TestVideoSetupValidation(unittest.TestCase):

    def test_frame_timestamp_conversion(self):
        self.assertEqual(calculate_timestamp(0, FS), 0)
        self.assertEqual(calculate_timestamp(30, FS), 1000)

    def test_boolean_and_invalid_frame_indices_are_rejected(self):
        for frame_index in (True, np.bool_(True), -1, 1.5):
            with self.subTest(frame_index=frame_index):
                with self.assertRaises(ValueError):
                    calculate_timestamp(frame_index, FS)

    def test_invalid_video_fps_is_rejected_for_timestamp(self):
        for invalid_fs in (0, -1, np.nan, np.inf):
            with self.subTest(fs=invalid_fs):
                with self.assertRaises(ValueError):
                    calculate_timestamp(10, invalid_fs)

    def test_missing_mediapipe_model_file_is_rejected_before_import(self):
        with self.assertRaises(FileNotFoundError):
            create_face_landmarker("this_model_file_does_not_exist.task")

    def test_empty_model_path_is_rejected(self):
        with self.assertRaises(ValueError):
            create_face_landmarker("")


class TestInterpolation(unittest.TestCase):

    def test_short_internal_gap_is_interpolated_without_mutating_input(self):
        rgb = np.arange(90, dtype=np.float64).reshape(30, 3)
        rgb_with_gap = rgb.copy()
        rgb_with_gap[10:13] = np.nan

        interpolated = interpolate_missing_rgb(rgb_with_gap, max_gap=5)

        self.assertTrue(np.all(np.isfinite(interpolated)))
        self.assertTrue(np.all(np.isnan(rgb_with_gap[10:13])))
        self.assertEqual(interpolated.shape, rgb.shape)

    def test_gap_longer_than_limit_is_rejected(self):
        rgb = np.ones((30, 3))
        rgb[10:17] = np.nan

        with self.assertRaises(ValueError):
            interpolate_missing_rgb(rgb, max_gap=5)

    def test_boundary_gap_is_rejected(self):
        rgb = np.ones((30, 3))
        rgb[:2] = np.nan

        with self.assertRaises(ValueError):
            interpolate_missing_rgb(rgb, max_gap=5)

    def test_boolean_max_gap_is_rejected(self):
        with self.assertRaises(TypeError):
            interpolate_missing_rgb(np.ones((10, 3)), max_gap=True)


class TestSyntheticSignalAccuracy(unittest.TestCase):

    def test_fft_known_heart_rates(self):
        # The production helper includes explicit assertions for all 8 BPMs.
        test_fft_known_heart_rates()

    def test_filter_frequency_response(self):
        # The production helper compares measured response to theoretical
        # forward-backward Butterworth response at four test frequencies.
        test_bandpass_filter()

    def test_synthetic_rgb_pipeline_preserves_signal_length(self):
        rgb = make_rgb_trace(duration=20.0, bpm=72.0, noise=0.01)

        pulses = {
            "Green": extract_green(rgb, FS),
            "CHROM": extract_chrom(rgb, FS),
            "POS": extract_pos(rgb, FS)
        }

        for name, pulse in pulses.items():
            with self.subTest(method=name):
                self.assertEqual(len(pulse), len(rgb))
                self.assertTrue(np.all(np.isfinite(pulse)))



    def test_interpolation_effect_preserves_synthetic_pulse_estimate(self):
        rgb = make_rgb_trace(duration=20.0, bpm=72.0, noise=0.01)
        metrics = test_interpolation_signal_effect(rgb, FS)

        self.assertEqual(set(metrics), {"Green", "CHROM", "POS"})
        for method_metrics in metrics.values():
            self.assertLessEqual(method_metrics["bpm_difference"], 5.0)
            self.assertTrue(np.isfinite(method_metrics["correlation"]))

    def test_hr_evaluation_returns_metrics_for_all_methods(self):
        duration = 60.0
        video_times = np.arange(int(FS * duration), dtype=np.float64) / FS
        ground_truth_times = np.arange(0.0, duration, 0.1)
        reference_hr = np.full(len(ground_truth_times), 72.0)

        pulse = np.sin(2 * np.pi * 1.2 * video_times)
        metrics = evaluate_hr_methods(
            {
                "Green": pulse.copy(),
                "CHROM": pulse.copy(),
                "POS": pulse.copy()
            },
            video_times,
            ground_truth_times,
            reference_hr,
            overlap_duration=duration
        )

        self.assertEqual(set(metrics), {"Green", "CHROM", "POS"})
        for method_metrics in metrics.values():
            self.assertGreater(method_metrics["windows"], 0)
            self.assertLessEqual(method_metrics["mae"], 5.0)

    def test_fft_accuracy_across_signal_durations(self):
        target_bpm = 83.0
        duration_tolerances = {
            3: 2.5,
            5: 1.5,
            10: 1.0,
            20: 1.0
        }

        for duration, tolerance in duration_tolerances.items():
            t = np.arange(int(FS * duration)) / FS
            pulse = np.sin(2 * np.pi * (target_bpm / 60.0) * t)
            pulse += np.random.default_rng(42).normal(0.0, 0.1, len(t))

            estimated = estimate_bpm_fft(pulse, FS)

            with self.subTest(duration=duration):
                self.assertLessEqual(abs(estimated - target_bpm), tolerance)

    def test_fft_accuracy_under_noise(self):
        test_bpms = [67, 83, 97, 113, 137]
        noise_levels = [0.0, 0.05, 0.1, 0.2, 0.5]

        for noise_level in noise_levels:
            for actual_bpm in test_bpms:
                t = np.arange(int(FS * 10.0)) / FS
                pulse = np.sin(2 * np.pi * (actual_bpm / 60.0) * t)
                pulse += np.random.default_rng(42).normal(
                    0.0, noise_level, len(t)
                )

                estimated = estimate_bpm_fft(pulse, FS)

                with self.subTest(noise=noise_level, bpm=actual_bpm):
                    self.assertLessEqual(abs(estimated - actual_bpm), 3.0)

    def test_fft_competing_frequency_components(self):
        t = np.arange(int(FS * 10.0)) / FS
        target_bpm = 83.0
        competing_bpm = 120.0

        pulse = np.sin(2 * np.pi * (target_bpm / 60.0) * t)
        pulse += 0.3 * np.sin(2 * np.pi * (competing_bpm / 60.0) * t)

        estimated = estimate_bpm_fft(pulse, FS)

        self.assertLessEqual(abs(estimated - target_bpm), 2.0)

    def test_signal_extractors_reject_invalid_sampling_frequencies(self):
        rgb = make_rgb_trace(duration=20.0, bpm=72.0)

        for extractor in (extract_green, extract_chrom, extract_pos):
            for invalid_fs in (0, -30, np.nan, np.inf):
                with self.subTest(
                    extractor=extractor.__name__,
                    fs=invalid_fs
                ):
                    with self.assertRaises(ValueError):
                        extractor(rgb, invalid_fs)

    def test_synthetic_rgb_methods_estimate_heart_rate(self):
        rgb = make_rgb_trace(duration=30.0, bpm=72.0, noise=0.01)

        for name, extractor in (
            ("Green", extract_green),
            ("CHROM", extract_chrom),
            ("POS", extract_pos)
        ):
            pulse = extractor(rgb, FS)
            estimated_bpm = estimate_bpm_fft(pulse, FS)

            with self.subTest(method=name):
                self.assertLessEqual(abs(estimated_bpm - 72.0), 5.0)




class TestSignalQualityDiagnostics(unittest.TestCase):

    def setUp(self):
        t = np.arange(20, dtype=np.float64)
        self.raw = np.column_stack((
            100 + t,
            120 + 2 * t,
            90 + 0.5 * t
        ))
        self.smoothed = self.raw * 0.98 + 1.0

    def test_rgb_shape_diagnostic(self):
        self.assertEqual(
            test_rgb_signal_shapes(self.raw, self.smoothed),
            self.raw.shape
        )

    def test_rgb_correlation_diagnostic(self):
        result = test_rgb_signal_correlation(self.raw, self.smoothed)
        self.assertEqual(set(result), {"Red", "Green", "Blue"})
        self.assertTrue(all(value > 0.99 for value in result.values()))

    def test_rgb_variation_diagnostic(self):
        result = test_rgb_frame_variation(self.raw, self.smoothed)
        self.assertEqual(set(result), {"Red", "Green", "Blue"})
        self.assertTrue(all(
            np.isfinite(value["reduction_percent"])
            for value in result.values()
        ))

    def test_missing_frame_and_gap_diagnostics(self):
        rgb = self.raw.copy()
        rgb[5:7] = np.nan
        frame_result = test_missing_rgb_frames(rgb)
        gap_result = test_missing_rgb_gaps(rgb)

        self.assertEqual(frame_result["missing_frames"], 2)
        self.assertEqual(gap_result, [(5, 6)])

    def test_landmark_smoothing_diagnostic(self):
        result = test_landmark_smoothing(
            [1.0, 2.0, 3.0],
            [0.5, 1.0, 1.5]
        )
        self.assertAlmostEqual(result["reduction_percent"], 50.0)




class TestPipelineIntegration(unittest.TestCase):

    def test_run_m1_orchestration_with_synthetic_video_signals(self):
        rgb = make_rgb_trace(duration=84.0, bpm=72.0, noise=0.01)
        raw_rgb = rgb.copy()
        smoothed_rgb = rgb.copy()

        raw_motion = np.linspace(0.2, 1.0, 100)
        smoothed_motion = raw_motion * 0.7

        ground_truth_times = np.arange(0.0, 84.0, 0.1) * 1000.0
        ground_truth_hr = np.full(len(ground_truth_times), 72.0)
        ground_truth_spo2 = np.full(len(ground_truth_times), 97.0)
        ground_truth_ppg = np.sin(
            2 * np.pi * 1.2 * (ground_truth_times / 1000.0)
        )
        ground_truth = np.column_stack((
            ground_truth_times,
            ground_truth_hr,
            ground_truth_spo2,
            ground_truth_ppg
        ))

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".xmp",
            delete=False
        ) as ground_truth_file:
            np.savetxt(ground_truth_file, ground_truth, delimiter=",")
            ground_truth_path = ground_truth_file.name

        try:
            with patch(
                "m1_rppg.get_video_rgb_signals",
                return_value=(
                    raw_rgb,
                    smoothed_rgb,
                    raw_motion,
                    smoothed_motion,
                    FS
                )
            ):
                with redirect_stdout(io.StringIO()):
                    metrics = run_m1(
                        "synthetic_video.avi",
                        "synthetic_model.task",
                        ground_truth_path,
                        run_quality_diagnostics=True,
                        show_ground_truth_plot=False
                    )
        finally:
            Path(ground_truth_path).unlink(missing_ok=True)

        self.assertEqual(set(metrics), {"Green", "CHROM", "POS"})
        for method_metrics in metrics.values():
            self.assertGreater(method_metrics["windows"], 0)
            self.assertTrue(np.isfinite(method_metrics["mae"]))


class TestGroundTruthLoader(unittest.TestCase):

    def test_ground_truth_loader_parses_four_column_millisecond_data(self):
        rows = np.array([
            [7.0, 78.0, 96.0, 56.0],
            [23.0, 79.0, 97.0, 54.0],
            [39.0, 80.0, 97.0, 52.0],
            [55.0, 81.0, 98.0, 50.0]
        ])

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".xmp",
            delete=False
        ) as ground_truth_file:
            np.savetxt(ground_truth_file, rows, delimiter=",")
            ground_truth_path = ground_truth_file.name

        try:
            timestamps, reference_hr, raw = load_ubfc_ground_truth(
                ground_truth_path
            )
        finally:
            Path(ground_truth_path).unlink(missing_ok=True)

        self.assertEqual(raw.shape, (4, 4))
        np.testing.assert_allclose(timestamps, [0.0, 0.016, 0.032, 0.048])
        np.testing.assert_allclose(reference_hr, [78.0, 79.0, 80.0, 81.0])



def run_all_failsafe_tests():
    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)

    print(
        f"\nAll {result.testsRun} fail-safe tests passed."
    )


if __name__ == "__main__":
    from pathlib import Path
    run_all_failsafe_tests()
