"""Unit and signal-processing tests for core rPPG extraction (rppg_core.py)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rppg_core import (
    CACHE_VERSION,
    _index_rppg_rgb_cache,
    calculate_timestamp,
    create_face_landmarker,
    ensure_face_landmarker_model,
    estimate_bpm_fft,
    evaluate_hr_methods,
    evaluate_ubfc_clip,
    extract_chrom,
    extract_green,
    extract_pos,
    extract_video_rgb_signals,
    filter_rppg,
    get_video_rgb_signals,
    interpolate_missing_rgb,
    load_ubfc_ground_truth,
    save_cached_rgb_signals,
    validate_rgb_traces,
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

    def test_auto_download_writes_model_atomically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "models" / "face_landmarker.task"

            def fake_urlretrieve(url, filename):
                Path(filename).write_bytes(b"mock-task-bytes")

            with (
                patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
                redirect_stdout(io.StringIO()),
            ):
                resolved = ensure_face_landmarker_model(target, auto_download=True)

            self.assertEqual(resolved, target)
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_bytes(), b"mock-task-bytes")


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
        t = np.arange(int(FS * 15.0), dtype=np.float64) / FS
        for expected_bpm in (48, 60, 72, 84, 96, 114, 138, 165):
            pulse = np.sin(2.0 * np.pi * (expected_bpm / 60.0) * t)
            estimated = estimate_bpm_fft(pulse, FS)
            with self.subTest(expected_bpm=expected_bpm):
                self.assertLessEqual(abs(estimated - expected_bpm), 1.0)

    def test_filter_frequency_response(self):
        t = np.arange(int(FS * 30.0), dtype=np.float64) / FS
        sos = signal.butter(2, [0.7, 3.0], btype="bandpass", fs=FS, output="sos")
        trim = int(FS * 3)
        for freq_hz in (0.25, 1.0, 2.0, 5.0):
            sine = np.sin(2.0 * np.pi * freq_hz * t)
            filtered = filter_rppg(sine, FS, low_hz=0.7, high_hz=3.0)
            measured_gain = np.sqrt(np.mean(filtered[trim:-trim] ** 2)) / np.sqrt(
                np.mean(sine[trim:-trim] ** 2)
            )
            _, h = signal.sosfreqz(sos, worN=[freq_hz], fs=FS)
            theoretical_gain = float(np.abs(h[0]) ** 2)
            with self.subTest(freq_hz=freq_hz):
                self.assertAlmostEqual(measured_gain, theoretical_gain, delta=0.05)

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
        rgb_clean = make_rgb_trace(duration=20.0, bpm=72.0, noise=0.01)
        rgb_gapped = rgb_clean.copy()
        rgb_gapped[150:153] = np.nan
        rgb_interp = interpolate_missing_rgb(rgb_gapped, max_gap=5)

        for name, extractor in (
            ("Green", extract_green),
            ("CHROM", extract_chrom),
            ("POS", extract_pos),
        ):
            pulse_clean = extractor(rgb_clean, FS)
            pulse_interp = extractor(rgb_interp, FS)
            bpm_diff = abs(estimate_bpm_fft(pulse_interp, FS) - estimate_bpm_fft(pulse_clean, FS))
            corr = float(np.corrcoef(pulse_clean, pulse_interp)[0, 1])
            with self.subTest(method=name):
                self.assertLessEqual(bpm_diff, 1.5)
                self.assertGreaterEqual(corr, 0.99)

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




class TestPipelineIntegration(unittest.TestCase):

    def test_evaluate_ubfc_clip_with_synthetic_video_signals(self):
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
                "rppg_core.get_video_rgb_signals",
                return_value=(
                    raw_rgb,
                    smoothed_rgb,
                    raw_motion,
                    smoothed_motion,
                    FS
                )
            ):
                metrics = evaluate_ubfc_clip(
                    "synthetic_video.avi",
                    "synthetic_model.task",
                    ground_truth_path,
                )
        finally:
            Path(ground_truth_path).unlink(missing_ok=True)

        self.assertEqual(set(metrics), {"Green", "CHROM", "POS"})
        for method_metrics in metrics.values():
            self.assertGreater(method_metrics["windows"], 0)
            self.assertTrue(np.isfinite(method_metrics["mae"]))


class TestRgbCacheAndLandmarkerLifecycle(unittest.TestCase):
    """Portable M1 caches and bounded native tracker lifetimes for long UBFC clips."""

    @staticmethod
    def _cache_payload(video_size):
        rgb = make_rgb_trace(duration=40.0, bpm=72.0)
        motion = np.linspace(0.0, 0.01, len(rgb) - 1)
        return {
            "cache_version": CACHE_VERSION,
            "video_size": video_size,
            # Deliberately foreign fingerprints: these caches can come from Colab.
            "video_mtime": 123,
            "model_size": 456,
            "model_mtime": 789,
            "raw_rgb_signals": rgb.copy(),
            "smoothed_rgb_signals": rgb.copy(),
            "raw_motion": motion,
            "smoothed_motion": motion * 0.7,
            "fps": FS,
        }

    @staticmethod
    def _capture(frame_count):
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.get.return_value = FS
        frame = np.full((2, 2, 3), 120, dtype=np.uint8)
        capture.read.side_effect = [(True, frame)] * frame_count + [(False, None)]
        return capture

    @staticmethod
    def _mediapipe():
        return SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB=1),
        )

    def test_shared_index_skips_corruption_partial_writes_and_ambiguous_sizes(self):
        import forensics_benchmark

        self.assertIs(forensics_benchmark._index_rppg_rgb_cache, _index_rppg_rgb_cache)
        self.assertEqual(CACHE_VERSION, 3)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            minimal = {"smoothed_rgb_signals": np.ones((5, 3)), "fps": FS}
            np.savez(root / "legacy.npz", video_size=10, **minimal)
            np.savez(root / "v3.npz", cache_version=3, video_size=20, **minimal)
            np.savez(root / "duplicate_a.npz", video_size=30, **minimal)
            np.savez(root / "duplicate_b.npz", video_size=30, **minimal)
            np.savez(root / "duplicate_c.npz", video_size=30, **minimal)
            np.savez(root / "unfinished.tmp.npz", video_size=40, **minimal)
            np.savez(root / "wrong_version.npz", cache_version=2, video_size=50, **minimal)
            np.savez(root / "missing_fields.npz", video_size=60, fps=FS)
            (root / "broken.npz").write_bytes(b"truncated archive")

            self.assertEqual(_index_rppg_rgb_cache(root), {10: root / "legacy.npz", 20: root / "v3.npz"})
            self.assertEqual(_index_rppg_rgb_cache(None), {})
            self.assertEqual(_index_rppg_rgb_cache(root / "missing"), {})

    def test_portable_v3_cache_evaluates_hr_without_video_decode_or_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = root / "vid.avi"
            video.write_bytes(b"mounted UBFC source video placeholder")
            model = root / "not-installed.task"
            cache_dir = root / "Drive RGB caches"
            cache_dir.mkdir()
            payload = self._cache_payload(video.stat().st_size)
            payload["smoothed_rgb_signals"][200:202] = np.nan
            cache_path = cache_dir / "colab-path-hash.npz"
            np.savez(cache_path, **payload)
            original_bytes = cache_path.read_bytes()
            original_mtime = cache_path.stat().st_mtime_ns
            t = np.arange(0.0, 40.0, 0.1)
            gt = root / "gtdump.xmp"
            np.savetxt(gt, np.column_stack((t * 1000, t * 0 + 72, t * 0 + 98, np.sin(2 * np.pi * 1.2 * t))), delimiter=",")

            with (
                patch("rppg_core.get_cache_path", return_value=root / "no-local-cache.npz"),
                patch("rppg_core.cv2.VideoCapture", side_effect=AssertionError("Cached evaluation must not open the AVI")),
                patch("rppg_core.create_face_landmarker", side_effect=AssertionError("Cached evaluation needs no model")),
                patch("rppg_core.extract_video_rgb_signals", side_effect=AssertionError("Unexpected extraction")),
                patch("rppg_core.save_cached_rgb_signals") as save,
            ):
                loaded = get_video_rgb_signals(video, model, rgb_cache_dir=cache_dir)
                metrics = evaluate_ubfc_clip(video, model, gt, rgb_cache_dir=cache_dir)

            for values, key in zip(loaded[:4], ("raw_rgb_signals", "smoothed_rgb_signals", "raw_motion", "smoothed_motion")):
                np.testing.assert_allclose(values, payload[key], equal_nan=True)
            self.assertEqual(loaded[4], FS)
            self.assertEqual(set(metrics), {"Green", "CHROM", "POS"})
            for result in metrics.values():
                self.assertGreater(result["windows"], 0)
                self.assertLess(result["mae"], 1.0)
            save.assert_not_called()
            self.assertFalse(model.exists())
            self.assertEqual(cache_path.read_bytes(), original_bytes)
            self.assertEqual(cache_path.stat().st_mtime_ns, original_mtime)

    def test_valid_local_fingerprint_cache_takes_precedence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = root / "vid.avi"
            model = root / "model.task"
            video.write_bytes(b"local source")
            model.write_bytes(b"local model")
            payload = self._cache_payload(video.stat().st_size)
            expected = tuple(payload[key] for key in ("raw_rgb_signals", "smoothed_rgb_signals", "raw_motion", "smoothed_motion", "fps"))
            with patch("rppg_core.get_cache_path", return_value=root / "local.npz"):
                save_cached_rgb_signals(video, model, *expected)
                with (
                    patch("rppg_core._index_rppg_rgb_cache", side_effect=AssertionError("Local cache should win")),
                    patch("rppg_core.extract_video_rgb_signals", side_effect=AssertionError("Unexpected extraction")),
                ):
                    loaded = get_video_rgb_signals(video, model, rgb_cache_dir=root / "Drive")
            for actual, values in zip(loaded, expected):
                np.testing.assert_allclose(actual, values)

    def test_unusable_portable_caches_fall_back_to_extraction_and_local_v3_save(self):
        cases = (
            "none", "missing_dir", "size_mismatch", "old_version", "missing_version", "missing_raw",
            "shape", "infinity", "motion", "fps", "corrupt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            for case in cases:
                with self.subTest(case=case):
                    root = Path(tmpdir) / case
                    root.mkdir()
                    video = root / "vid.avi"
                    model = root / "model.task"
                    video.write_bytes(b"uncached source video")
                    model.write_bytes(b"model")
                    payload = self._cache_payload(video.stat().st_size)
                    extracted = tuple(payload[key] for key in ("raw_rgb_signals", "smoothed_rgb_signals", "raw_motion", "smoothed_motion", "fps"))
                    cache_dir = root / "Drive"
                    cache_path = cache_dir / "source.npz"
                    if case not in ("none", "missing_dir"):
                        cache_dir.mkdir()
                        if case == "size_mismatch":
                            payload["video_size"] += 1
                        elif case == "old_version":
                            payload["cache_version"] = 2
                        elif case == "missing_version":
                            del payload["cache_version"]
                        elif case == "missing_raw":
                            del payload["raw_rgb_signals"]
                        elif case == "shape":
                            payload["smoothed_rgb_signals"] = np.ones((5, 2))
                        elif case == "infinity":
                            payload["smoothed_rgb_signals"] = np.full((1200, 3), np.inf)
                        elif case == "motion":
                            payload["raw_motion"] = np.array([np.nan])
                        elif case == "fps":
                            payload["fps"] = 0.0
                        np.savez(cache_path, **payload)
                        if case == "corrupt":
                            cache_path.write_bytes(b"broken cache")
                    before = cache_path.read_bytes() if cache_path.is_file() else None
                    local_path = root / "local" / "source.npz"

                    with (
                        patch("rppg_core.get_cache_path", return_value=local_path),
                        patch("rppg_core.extract_video_rgb_signals", return_value=extracted) as extract,
                    ):
                        loaded = get_video_rgb_signals(video, model, rgb_cache_dir=None if case == "none" else cache_dir)
                        again = get_video_rgb_signals(video, model, rgb_cache_dir=cache_dir)
                        extract.assert_called_once_with(video, model)
                    for result in (loaded, again):
                        for actual, values in zip(result, extracted):
                            np.testing.assert_allclose(actual, values)
                    with np.load(local_path, allow_pickle=False) as saved:
                        self.assertEqual(int(saved["cache_version"]), 3)
                        self.assertEqual(set(saved.files), {
                            "cache_version", "video_size", "video_mtime", "model_size", "model_mtime",
                            "raw_rgb_signals", "smoothed_rgb_signals", "raw_motion", "smoothed_motion", "fps",
                        })
                    self.assertEqual(cache_path.read_bytes() if cache_path.is_file() else None, before)

    def test_periodic_landmarker_refresh_preserves_ema_motion_and_timestamps(self):
        capture = self._capture(1005)
        instances = []
        timestamps = []
        case = self

        class Landmarker:
            def __init__(self):
                self.calls = 0
                self.closed = False

            def detect_for_video(self, image, timestamp):
                case.assertFalse(self.closed)
                idx = len(timestamps)
                timestamps.append(timestamp)
                self.calls += 1
                return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=0.2 + idx * 0.0001, y=0.3)]])

            def close(self):
                case.assertFalse(self.closed, "Landmarker closed twice")
                self.closed = True

        def create(*args, **kwargs):
            if instances:
                self.assertTrue(instances[-1].closed, "Old native tracker must close before replacement")
            instance = Landmarker()
            instances.append(instance)
            return instance

        def rois(rgb, coords, *args):
            value = np.array([coords[0, 0], coords[0, 1], 100.0])
            return {"left_cheek": value, "right_cheek": value}

        with (
            patch.dict(sys.modules, {"mediapipe": self._mediapipe()}),
            patch("rppg_core.cv2.VideoCapture", return_value=capture),
            patch("rppg_core.create_face_landmarker", side_effect=create),
            patch("rppg_core._extract_roi_rgb_means", side_effect=rois),
        ):
            raw, smoothed, raw_motion, smooth_motion, fps = extract_video_rgb_signals("vid.avi", "model.task")

        expected_raw = 0.2 + np.arange(1005) * 0.0001
        expected_ema = expected_raw.copy()
        for i in range(1, len(expected_ema)):
            expected_ema[i] = 0.7 * expected_raw[i] + 0.3 * expected_ema[i - 1]
        np.testing.assert_allclose(raw[:, 0], expected_raw)
        np.testing.assert_allclose(smoothed[:, 0], expected_ema)
        np.testing.assert_allclose(raw_motion, np.diff(expected_raw))
        np.testing.assert_allclose(smooth_motion, np.diff(expected_ema))
        self.assertEqual([instance.calls for instance in instances], [500, 500, 5])
        self.assertTrue(all(instance.closed for instance in instances))
        self.assertEqual(timestamps, [calculate_timestamp(i, FS) for i in range(1005)])
        self.assertEqual(fps, FS)
        capture.release.assert_called_once()

    def test_landmarker_refresh_can_be_disabled_and_does_not_reopen_at_eof(self):
        for frame_count, interval, expected_instances in ((500, 500, 1), (1001, None, 1), (5, 2, 3)):
            with self.subTest(frames=frame_count, interval=interval):
                capture = self._capture(frame_count)
                instances = []

                def create(*args, **kwargs):
                    instance = MagicMock()
                    instance.detect_for_video.return_value = SimpleNamespace(face_landmarks=[])
                    instances.append(instance)
                    return instance

                with (
                    patch.dict(sys.modules, {"mediapipe": self._mediapipe()}),
                    patch("rppg_core.cv2.VideoCapture", return_value=capture),
                    patch("rppg_core.create_face_landmarker", side_effect=create),
                ):
                    raw, smoothed, *rest = extract_video_rgb_signals(
                        "vid.avi", "model.task", landmarker_reset_interval=interval
                    )
                self.assertEqual(len(instances), expected_instances)
                self.assertEqual(raw.shape, (frame_count, 3))
                self.assertTrue(np.all(np.isnan(smoothed)))
                for instance in instances:
                    instance.close.assert_called_once()
                capture.release.assert_called_once()

    def test_video_and_landmarkers_close_on_initialization_refresh_and_detection_errors(self):
        for failure in ("initialization", "refresh", "detection", "refreshed_detection", "refresh_close", "final_close", "empty"):
            with self.subTest(failure=failure):
                capture = self._capture(0 if failure == "empty" else 501)
                first, second = MagicMock(), MagicMock()
                for instance in (first, second):
                    instance.detect_for_video.return_value = SimpleNamespace(face_landmarks=[])
                error = RuntimeError("native tracker failed")
                creation = [first, second]
                if failure == "initialization":
                    creation = [error]
                elif failure == "refresh":
                    creation = [first, error]
                elif failure == "detection":
                    first.detect_for_video.side_effect = error
                elif failure == "refreshed_detection":
                    second.detect_for_video.side_effect = error
                elif failure == "refresh_close":
                    first.close.side_effect = error
                elif failure == "final_close":
                    second.close.side_effect = error

                with (
                    patch.dict(sys.modules, {"mediapipe": self._mediapipe()}),
                    patch("rppg_core.cv2.VideoCapture", return_value=capture),
                    patch("rppg_core.create_face_landmarker", side_effect=creation),
                    self.assertRaises(RuntimeError),
                ):
                    extract_video_rgb_signals("vid.avi", "model.task")
                capture.release.assert_called_once()
                if failure != "initialization":
                    first.close.assert_called_once()
                if failure in ("refreshed_detection", "final_close"):
                    second.close.assert_called_once()

    def test_invalid_reset_intervals_are_rejected_before_opening_video(self):
        for interval in (0, -1, True, np.bool_(True), 2.5, np.nan, "500"):
            with self.subTest(interval=interval), patch("rppg_core.cv2.VideoCapture") as capture:
                with self.assertRaisesRegex(ValueError, "landmarker_reset_interval"):
                    extract_video_rgb_signals("vid.avi", "model.task", landmarker_reset_interval=interval)
                capture.assert_not_called()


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
    run_all_failsafe_tests()
