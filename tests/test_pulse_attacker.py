"""Unit and integration tests for adversarial pulse attacker (pulse_attacker.py)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rppg_core import (
    estimate_bpm_fft,
    extract_chrom,
    extract_multi_roi_rgb_signals,
    filter_rppg,
)
from tests.test_deepfake_detector import _synthesize_roi_pulse_video, build_mock_face_landmarks
from pulse_attacker import (
    SKIN_ROI_PATCHES,
    _extract_rois_from_video_with_coords,
    _generate_variant_waveforms,
    apply_tpdf_dithering,
    build_feathered_skin_alpha_maps,
    benchmark_modulation_modes,
    evaluate_attack_under_compression,
    generate_variant_a,
    generate_variant_b,
    generate_variant_c,
    generate_variant_d,
    inject_pulse_into_video,
    inject_variants_into_video,
    run_pulse_attack,
    scale_pulse_delta,
)


class TestTpdfDitheringAndVariants(unittest.TestCase):

    def test_tpdf_dithering_preserves_sub_lsb_pulse(self):
        fs = 30.0
        n_frames = 300
        n_pixels = 2500
        t = np.arange(n_frames, dtype=np.float64) / fs
        sub_lsb = 0.35 * np.sin(2.0 * np.pi * 1.25 * t)  # 75 BPM, amplitude < 0.5 LSB

        frames = np.full((n_frames, n_pixels), 128.0, dtype=np.float64) + sub_lsb[:, None]

        # Naive deterministic rounding completely erases amplitude < 0.5 LSB around 128.0
        naive_mean = np.mean(np.round(frames), axis=1)
        self.assertEqual(np.std(naive_mean), 0.0)

        rng = np.random.default_rng(7)
        dithered = apply_tpdf_dithering(frames, rng=rng)
        self.assertEqual(dithered.dtype, np.uint8)
        roi_mean = np.mean(dithered, axis=1)
        corr = float(np.corrcoef(roi_mean, sub_lsb)[0, 1])
        self.assertGreater(corr, 0.90)

        est_bpm = estimate_bpm_fft(filter_rppg(roi_mean, fs=fs), fs=fs)
        self.assertLess(abs(est_bpm - 75.0), 3.0)

    def test_tpdf_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            apply_tpdf_dithering(np.array([]))
        with self.assertRaises(ValueError):
            apply_tpdf_dithering(np.array([1.0, np.nan]))

    def test_variant_a_b_c_d_properties_and_validation(self):
        fs = 30.0
        dur = 15.0

        sig_a = generate_variant_a(dur, fs=fs, bpm=72.0, amplitude=1.2)
        sig_b = generate_variant_b(dur, fs=fs, bpm=72.0, amplitude=1.2, seed=42)
        sigs_c = generate_variant_c(dur, roi_names=SKIN_ROI_PATCHES, fs=fs, bpm=72.0, amplitude=1.2, seed=42)
        sig_d = generate_variant_d(dur, fs=fs, bpm=72.0, amplitude=1.2, seed=42)

        self.assertEqual(len(sig_a), int(round(dur * fs)))
        self.assertEqual(len(sig_b), len(sig_a))
        self.assertEqual(len(sig_d), len(sig_a))
        self.assertTrue(np.all(np.isfinite(sig_d)))
        self.assertLessEqual(float(np.max(np.abs(sig_d))), 1.2 + 1e-12)
        self.assertEqual(set(sigs_c), set(SKIN_ROI_PATCHES))

        bpm_a = estimate_bpm_fft(filter_rppg(sig_a, fs=fs), fs=fs)
        bpm_b = estimate_bpm_fft(filter_rppg(sig_b, fs=fs), fs=fs)
        self.assertLess(abs(bpm_a - 72.0), 2.5)
        self.assertLess(abs(bpm_b - 72.0), 8.0)
        bpm_d = estimate_bpm_fft(filter_rppg(sig_d, fs=fs), fs=fs)
        self.assertLess(abs(bpm_d - 72.0), 8.0)

        # Variant C must produce distinct per-patch amplitude/phase signals
        self.assertFalse(np.allclose(sigs_c["forehead"], sigs_c["left_cheek"]))

        with self.assertRaises(ValueError):
            generate_variant_a(10.0, fs=30.0, bpm=20.0)
        with self.assertRaises(ValueError):
            generate_variant_b(-1.0, fs=30.0, bpm=72.0)

    def test_variant_d_has_dicrotic_second_harmonic_and_respiratory_sidebands(self):
        fs = 60.0
        bpm = 72.0
        duration = 40.0
        signal_d = generate_variant_d(
            duration, fs=fs, bpm=bpm, amplitude=1.0, hrv_std_hz=0.0, seed=17
        )
        signal_a = generate_variant_a(duration, fs=fs, bpm=bpm, amplitude=1.0)
        power_d = np.abs(np.fft.rfft(signal_d - np.mean(signal_d))) ** 2
        power_a = np.abs(np.fft.rfft(signal_a - np.mean(signal_a))) ** 2

        def at(freq, power):
            return float(power[int(round(freq * duration))])

        fundamental = at(bpm / 60.0, power_d)
        harmonic = at(2.0 * bpm / 60.0, power_d)
        lower_sideband = at(bpm / 60.0 - 0.25, power_d)
        upper_sideband = at(bpm / 60.0 + 0.25, power_d)
        self.assertAlmostEqual(harmonic / fundamental, 0.25 ** 2, places=10)
        self.assertAlmostEqual(lower_sideband / fundamental, (0.12 / 2) ** 2, places=10)
        self.assertAlmostEqual(upper_sideband / fundamental, (0.12 / 2) ** 2, places=10)
        self.assertLess(at(2.0 * bpm / 60.0, power_a), 1e-8 * at(bpm / 60.0, power_a))

    def test_variant_d_is_wired_into_offline_waveform_dispatch(self):
        waveforms = _generate_variant_waveforms(
            "variant_d", duration_sec=4.0, fps=30.0, bpm=75.0, amplitude=0.8, seed=9
        )
        self.assertEqual(set(waveforms), {"scalar"})
        self.assertEqual(waveforms["scalar"].shape, (120,))
        self.assertTrue(np.all(np.isfinite(waveforms["scalar"])))
        self.assertAlmostEqual(float(np.max(np.abs(waveforms["scalar"]))), 0.8)
        np.testing.assert_array_equal(
            waveforms["scalar"],
            _generate_variant_waveforms("d", 4.0, 30.0, 75.0, 0.8, 9)["scalar"],
        )
        self.assertFalse(np.allclose(waveforms["scalar"], generate_variant_d(4.0, seed=10)))
        np.testing.assert_array_equal(generate_variant_d(4.0, amplitude=0.0), np.zeros(120))
        self.assertEqual(generate_variant_d(0.01).shape, (1,))
        for option, value in (
            ("duration_sec", 0), ("fs", 0), ("bpm", 20), ("amplitude", -1),
            ("phase", np.nan), ("hrv_std_hz", -0.1), ("hrv_std_hz", np.nan),
        ):
            with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                generate_variant_d(**{"duration_sec": 4.0, option: value})

    def test_variant_d_hrv_is_seeded_and_preserves_fundamental_and_harmonic_bands(self):
        fs = 60.0
        wave = generate_variant_d(40.0, fs=fs, bpm=72.0, amplitude=1.2, seed=7)
        np.testing.assert_array_equal(
            wave, generate_variant_d(40.0, fs=fs, bpm=72.0, amplitude=1.2, seed=7)
        )
        other = generate_variant_d(40.0, fs=fs, bpm=72.0, amplitude=1.2, seed=8)
        rigid = generate_variant_d(40.0, fs=fs, bpm=72.0, amplitude=1.2, hrv_std_hz=0.0, seed=7)
        self.assertLess(float(np.corrcoef(wave, other)[0, 1]), 0.95)
        self.assertLess(float(np.corrcoef(wave, rigid)[0, 1]), 0.95)
        self.assertAlmostEqual(float(np.max(np.abs(wave))), 1.2)
        self.assertAlmostEqual(estimate_bpm_fft(filter_rppg(wave, fs=fs), fs=fs), 72.0, delta=8.0)
        freq = np.fft.rfftfreq(len(wave), d=1.0 / fs)
        power = np.abs(np.fft.rfft(wave - np.mean(wave))) ** 2
        fundamental = float(power[(freq > 0.9) & (freq < 1.5)].sum())
        harmonic = float(power[(freq > 2.0) & (freq < 2.8)].sum())
        self.assertGreater(harmonic / fundamental, 0.02)
        self.assertLess(harmonic / fundamental, 0.15)


class TestPulseModulation(unittest.TestCase):

    def test_relative_contrast_is_constant_between_clamps_and_additive_stays_unchanged(self):
        pixels = np.array([[0., 32., 64.], [96., 128., 192.], [230.4, 250., 255.]])
        delta = np.broadcast_to([0.3, 1.0, 0.3], pixels.shape).copy()
        original = pixels.copy()
        np.testing.assert_array_equal(scale_pulse_delta(delta, pixels), delta)
        relative = scale_pulse_delta(delta, pixels, "multiplicative")
        interior = (pixels >= 51.2) & (pixels <= 230.4)
        np.testing.assert_allclose((relative / np.maximum(pixels, 1))[interior], (delta / 128)[interior])
        self.assertAlmostEqual(relative[0, 0] / delta[0, 0], 0.4)
        self.assertAlmostEqual(relative[2, 2] / delta[2, 2], 1.8)
        np.testing.assert_array_equal(pixels, original)
        with self.assertRaisesRegex(ValueError, "modulation_mode"):
            scale_pulse_delta(delta, pixels, "unknown")
        with patch("pulse_attacker.cv2.VideoCapture") as opening:
            with self.assertRaisesRegex(ValueError, "modulation_mode"):
                inject_variants_into_video("absent.avi", {"variant_a": "absent.mkv"}, modulation_mode="unknown")
            opening.assert_not_called()

    def test_multiplicative_ffv1_recovers_pulse_and_scales_shaded_skin(self):
        landmarks = build_mock_face_landmarks()
        fake_mp = SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
        landmarker = SimpleNamespace(
            detect_for_video=lambda *args: SimpleNamespace(face_landmarks=[landmarks]), close=lambda: None
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "shaded.avi"
            frame = np.full((120, 160, 3), (80, 100, 120), dtype=np.uint8)
            frame[:, 80:] = (150, 180, 200)
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(240):
                    writer.write(frame)
            finally:
                writer.release()
            signals = {}
            for mode in ("additive", "multiplicative"):
                output = root / f"{mode}.mkv"
                with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
                    "pulse_attacker.create_face_landmarker", return_value=landmarker
                ):
                    info = inject_pulse_into_video(
                        str(source), str(output), variant="variant_a", bpm=75.0, amplitude=1.2,
                        max_seconds=8.0, target_height=120, feather_sigma=1.5, modulation_mode=mode,
                    )
                self.assertEqual(info["modulation_mode"], mode)
                self.assertGreater(info["mean_psnr_db"], 44.0)
                cap = cv2.VideoCapture(str(output))
                samples = []
                try:
                    while True:
                        ok, decoded = cap.read()
                        if not ok:
                            break
                        rgb = decoded[:, :, ::-1]
                        samples.append([rgb[25:32, 65:78].mean(axis=(0, 1)), rgb[25:32, 82:95].mean(axis=(0, 1))])
                finally:
                    cap.release()
                signals[mode] = np.asarray(samples)
                self.assertEqual(len(samples), 240)
                for side in (0, 1):
                    pulse = extract_chrom(signals[mode][:, side], fs=30.)
                    self.assertAlmostEqual(estimate_bpm_fft(pulse, fs=30.), 75., delta=4.)
            wave = np.sin(2 * np.pi * 1.25 * np.arange(240) / 30.)
            for side, intensity in ((0, 100.), (1, 180.)):
                gains = {mode: np.dot(values[:, side, 1] - values[:, side, 1].mean(), wave) for mode, values in signals.items()}
                self.assertAlmostEqual(gains["multiplicative"] / gains["additive"], intensity / 128., delta=0.15)


class TestSkinAlphaMatteAndLosslessExport(unittest.TestCase):

    def test_alpha_matte_excludes_eyes_mouth_and_partitions_patches(self):
        landmarks = build_mock_face_landmarks()
        coords = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)
        h, w = 240, 320
        maps = build_feathered_skin_alpha_maps(coords, w, h, feather_sigma=3.0)

        skin = maps["skin_alpha"]
        self.assertEqual(skin.shape, (h, w))
        self.assertGreaterEqual(float(skin.min()), 0.0)
        self.assertLessEqual(float(skin.max()), 1.0)

        # Center forehead (0.50, 0.24) and left cheek (0.65, 0.52) have high skin weight
        self.assertGreater(skin[int(0.24 * h), int(0.50 * w)], 0.7)
        self.assertGreater(skin[int(0.52 * h), int(0.65 * w)], 0.7)

        # Background corner, eye center (0.385, 0.42), and mouth center (0.50, 0.73) excluded
        self.assertEqual(skin[5, 5], 0.0)
        self.assertLess(skin[int(0.42 * h), int(0.385 * w)], 0.01)
        self.assertLess(skin[int(0.73 * h), int(0.50 * w)], 0.01)

        patch_sum = sum(maps[p] for p in SKIN_ROI_PATCHES)
        np.testing.assert_allclose(patch_sum, skin, atol=1e-4)

    def test_variant_d_survives_ffv1_in_both_modulation_modes(self):
        landmarks = build_mock_face_landmarks()
        fake_mp = SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
        landmarker = SimpleNamespace(
            detect_for_video=lambda *args: SimpleNamespace(face_landmarks=[landmarks]), close=lambda: None
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "face.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(240):
                    writer.write(np.full((120, 160, 3), (112, 128, 155), dtype=np.uint8))
            finally:
                writer.release()
            waveform = generate_variant_d(8.0, fs=30.0, bpm=75.0, amplitude=1.2, seed=12)
            for mode in ("additive", "multiplicative"):
                with self.subTest(mode=mode):
                    output = root / f"variant_d_{mode}.mkv"
                    with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
                        "pulse_attacker.create_face_landmarker", return_value=landmarker
                    ):
                        info = inject_pulse_into_video(
                            str(source), str(output), variant="variant_d", bpm=75.0,
                            amplitude=1.2, max_seconds=8.0, target_height=120,
                            feather_sigma=1.5, seed=12, modulation_mode=mode,
                        )
                    self.assertEqual(info["variant"], "variant_d")
                    self.assertEqual(info["modulation_mode"], mode)
                    self.assertGreater(info["mean_psnr_db"], 44.0)
                    cap = cv2.VideoCapture(str(output))
                    samples = []
                    try:
                        self.assertTrue(cap.isOpened())
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            samples.append(frame[25:32, 65:95, ::-1].mean(axis=(0, 1)))
                    finally:
                        cap.release()
                    self.assertEqual(len(samples), 240)
                    means = np.asarray(samples)
                    self.assertGreater(float(np.corrcoef(means[:, 1], waveform)[0, 1]), 0.98)
                    self.assertAlmostEqual(
                        estimate_bpm_fft(extract_chrom(means, fs=30.0), fs=30.0), 75.0, delta=8.0
                    )

    def test_ffv1_and_png_lossless_injection_on_synthetic_video(self):
        landmarks_frame = build_mock_face_landmarks()

        class FakeLandmarker:
            def detect_for_video(self, mp_image, timestamp_ms):
                return SimpleNamespace(face_landmarks=[landmarks_frame])

            def close(self):
                pass

        fake_mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB=1),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_avi = root / "fake_input.avi"
            out_mkv = root / "attacked_b.mkv"
            out_png_dir = root / "attacked_png"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")

            fps = 30.0
            n_frames = 360  # 12 seconds -> full cardiac window + FFT resolution
            fourcc = cv2.VideoWriter_fourcc(*"HFYU") if False else cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(in_avi), fourcc, fps, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                bgr = np.full((240, 320, 3), (125, 145, 180), dtype=np.uint8)
                for _ in range(n_frames):
                    writer.write(bgr)
            finally:
                writer.release()

            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("pulse_attacker.create_face_landmarker", return_value=FakeLandmarker()),
            ):
                info = inject_pulse_into_video(
                    str(in_avi),
                    str(out_mkv),
                    variant="variant_b",
                    model_path=str(model_path),
                    bpm=78.0,
                    amplitude=1.8,
                    max_seconds=12.0,
                    target_height=240,
                    feather_sigma=3.0,
                    export_format="ffv1",
                    seed=12,
                )

                png_info = inject_pulse_into_video(
                    str(in_avi),
                    str(out_png_dir),
                    variant="variant_c",
                    model_path=str(model_path),
                    bpm=78.0,
                    amplitude=1.8,
                    max_seconds=1.0,
                    target_height=240,
                    feather_sigma=3.0,
                    export_format="png_sequence",
                    seed=12,
                )

            self.assertTrue(out_mkv.is_file())
            self.assertGreater(info["mean_psnr_db"], 42.0)
            self.assertEqual(png_info["num_frames"], 30)
            self.assertEqual(len(list(out_png_dir.glob("*.png"))), 30)

            # Decode lossless FFV1 MKV and verify planted 78 BPM pulse in forehead skin patch
            cap = cv2.VideoCapture(str(out_mkv))
            self.assertTrue(cap.isOpened())
            dec_fps = float(cap.get(cv2.CAP_PROP_FPS))
            forehead_rgb = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                # Forehead box safely inside skin matte around (x=130..190, y=50..65)
                forehead_patch = frame_bgr[50:65, 130:190, ::-1]
                forehead_rgb.append(np.mean(forehead_patch, axis=(0, 1)))
            cap.release()

            self.assertAlmostEqual(dec_fps, 30.0, delta=0.5)
            self.assertEqual(len(forehead_rgb), n_frames)
            chrom = extract_chrom(np.asarray(forehead_rgb), fs=dec_fps, low_hz=0.7, high_hz=3.0)
            recovered_bpm = estimate_bpm_fft(chrom, fs=dec_fps)
            self.assertLess(abs(recovered_bpm - 78.0), 8.0)

    def test_tracked_coords_extraction_matches_full_pipeline_and_caches(self):
        landmarks_frame = build_mock_face_landmarks()

        class FakeLandmarkerWithDropout:
            def __init__(self, drop_idx: int = 10):
                self.calls = 0
                self.drop_idx = drop_idx

            def detect_for_video(self, mp_image, timestamp_ms):
                idx = self.calls
                self.calls += 1
                if idx == self.drop_idx:
                    return SimpleNamespace(face_landmarks=[])
                return SimpleNamespace(face_landmarks=[landmarks_frame])

            def close(self):
                pass

        fake_mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB=1),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_avi = root / "in.avi"
            out_mkv = root / "out_a.mkv"
            cache_dir = root / "m3_cache"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")

            fps = 30.0
            n_frames = 60
            writer = cv2.VideoWriter(str(in_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                bgr = np.full((240, 320, 3), (120, 142, 178), dtype=np.uint8)
                for _ in range(n_frames):
                    writer.write(bgr)
            finally:
                writer.release()

            tracked_coords = [np.zeros((1, 2))]  # Pre-populated to verify clear() behavior
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("pulse_attacker.create_face_landmarker", return_value=FakeLandmarkerWithDropout()),
            ):
                inject_variants_into_video(
                    str(in_avi),
                    {"variant_a": str(out_mkv)},
                    model_path=str(model_path),
                    bpm=75.0,
                    amplitude=0.8,
                    max_seconds=2.0,
                    target_height=240,
                    feather_sigma=3.0,
                    export_format="ffv1",
                    seed=7,
                    coords_out=tracked_coords,
                )

            self.assertEqual(len(tracked_coords), n_frames)
            self.assertIsNone(tracked_coords[10])
            self.assertEqual(tracked_coords[0].shape, (478, 2))

            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("rppg_core.create_face_landmarker", return_value=FakeLandmarkerWithDropout()),
            ):
                base_rois = extract_multi_roi_rgb_signals(
                    str(out_mkv),
                    str(model_path),
                    max_frames=n_frames,
                    target_height=240,
                    auto_download=False,
                )

            # Fast path decodes FFV1 MKV with zero MediaPipe calls and populates cache
            fast_rois = _extract_rois_from_video_with_coords(
                str(out_mkv),
                str(model_path),
                cache_dir=str(cache_dir),
                tracked_coords=tracked_coords,
                max_seconds=2.0,
                target_height=240,
            )
            self.assertFalse(fast_rois["from_cache"])
            self.assertEqual(fast_rois["num_frames"], base_rois["num_frames"])
            self.assertAlmostEqual(fast_rois["fps"], base_rois["fps"], places=6)
            for roi_name in ("forehead", "left_cheek", "right_cheek"):
                np.testing.assert_allclose(
                    fast_rois[roi_name],
                    base_rois[roi_name],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

            # Second call hits cached .npz entry
            cached_rois = _extract_rois_from_video_with_coords(
                str(out_mkv),
                str(model_path),
                cache_dir=str(cache_dir),
                tracked_coords=tracked_coords,
                max_seconds=2.0,
                target_height=240,
            )
            self.assertTrue(cached_rois["from_cache"])
            for roi_name in ("forehead", "left_cheek", "right_cheek"):
                np.testing.assert_allclose(
                    cached_rois[roi_name],
                    base_rois[roi_name],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

    def test_resumed_variant_d_matches_fresh_multivariant_pixels(self):
        landmarks = build_mock_face_landmarks()
        fake_mp = SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
        landmarker = SimpleNamespace(
            detect_for_video=lambda *args: SimpleNamespace(face_landmarks=[landmarks]), close=lambda: None
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "face.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(30):
                    writer.write(np.full((120, 160, 3), (112, 128, 155), dtype=np.uint8))
            finally:
                writer.release()
            options = dict(max_seconds=1.0, target_height=120, export_format="png_sequence", seed=142)
            with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
                "pulse_attacker.create_face_landmarker", return_value=landmarker
            ):
                inject_variants_into_video(
                    str(source), {"variant_a": str(root / "a"), "variant_d": str(root / "fresh")},
                    **options,
                )
                inject_variants_into_video(
                    str(source), {"variant_d": str(root / "resumed")},
                    variant_seeds={"variant_d": 143}, **options,
                )
            fresh = sorted((root / "fresh").glob("*.png"))
            resumed = sorted((root / "resumed").glob("*.png"))
            self.assertEqual(len(fresh), 30)
            self.assertEqual(len(resumed), len(fresh))
            for first, second in zip(fresh, resumed):
                np.testing.assert_array_equal(cv2.imread(str(first)), cv2.imread(str(second)))


class TestPulseAttackEvaluationPipeline(unittest.TestCase):

    @staticmethod
    def _bundle():
        clean = [
            {"video_id": "real1", "true_label": 0, "mean_prob": 0.1},
            {"video_id": "real2", "true_label": 0, "mean_prob": 0.2},
            {"video_id": "fake1", "true_label": 1, "mean_prob": 0.9},
            {"video_id": "fake2", "true_label": 1, "mean_prob": 0.8},
        ]
        return {
            "clean_video_predictions": clean, "clean_tp_fakes": clean[2:],
            "fold_models": [object()], "video_to_fold": {"fake1": 0, "fake2": 0},
            "video_meta": {vid: {"video_path": vid + ".mp4"} for vid in ("fake1", "fake2")},
        }

    @staticmethod
    def _inject_stub(video, outputs, **kwargs):
        result = {}
        for variant, name in outputs.items():
            output = Path(name)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"ffv1-mock")
            result[variant] = {"mean_psnr_db": 51. if kwargs["modulation_mode"] == "multiplicative" else 50.}
        return result

    def test_resume_does_not_mix_modulation_modes_and_preserves_legacy_additive_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            results = root / "results.json"
            options = dict(
                results_path=str(results), injected_output_dir=str(root / "outputs"),
                attack_cache_dir=str(root / "cache"), variants=("variant_a",), max_clips=1,
            )
            score = {"mean_prob": .3, "bypassed": True}
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=self._bundle()), patch(
                "pulse_attacker.inject_variants_into_video", side_effect=self._inject_stub
            ) as injecting, patch("pulse_attacker._score_attacked_video_oof", return_value=score) as scoring, redirect_stdout(io.StringIO()):
                run_pulse_attack(**options)
                legacy = json.loads(results.read_text())
                legacy.pop("modulation_mode")
                results.write_text(json.dumps(legacy))
                run_pulse_attack(**options)
                self.assertEqual(injecting.call_count, 1)
                summary = run_pulse_attack(**options, modulation_mode="multiplicative")
                self.assertEqual(injecting.call_count, 2)
                self.assertEqual(summary["modulation_mode"], "multiplicative")
                self.assertIn("multiplicative", Path(next(iter(injecting.call_args.args[1].values()))).parts)
                self.assertEqual(Path(scoring.call_args.kwargs["cache_dir"]), root / "cache" / "multiplicative")
                json.dumps(summary, allow_nan=False)

    def test_modulation_benchmark_freezes_once_and_uses_paired_successful_clips(self):
        bundle = self._bundle()
        def score(path, **kwargs):
            self.assertIs(kwargs["fold_model"], bundle["fold_models"][0])
            relative = "multiplicative" in Path(path).parts
            if relative and "fake2" in Path(path).name:
                raise RuntimeError("synthetic extraction failure")
            prob = .15 if relative else (.6 if "fake1" in Path(path).name else .1)
            return {"mean_prob": prob, "bypassed": prob < .5}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=bundle) as fitting, patch(
                "pulse_attacker.inject_variants_into_video", side_effect=self._inject_stub
            ) as injecting, patch("pulse_attacker._score_attacked_video_oof", side_effect=score), redirect_stdout(io.StringIO()):
                result = benchmark_modulation_modes(
                    "dfd", output_dir=str(root / "outputs"), attack_cache_dir=str(root / "cache"),
                    results_path=str(root / "comparison.json"), variants=("variant_a",), max_clips=2,
                )
            fitting.assert_called_once()
            seeds = [call.kwargs["seed"] for call in injecting.call_args_list]
            self.assertEqual(seeds[:2], seeds[2:])
            paired = result["comparison"]["variant_a"]
            self.assertEqual(paired["num_paired"], 1)
            self.assertEqual(paired["video_ids"], ["fake1"])
            self.assertEqual(paired["multiplicative_minus_additive"]["bypass_rate"], 1.)
            self.assertAlmostEqual(paired["multiplicative_minus_additive"]["auc_drop"], .25)
            self.assertEqual(paired["multiplicative_minus_additive"]["mean_psnr_db"], 1.)
            self.assertEqual(result["runs"]["multiplicative"]["variants"]["variant_a"]["num_skipped"], 1)
            self.assertEqual(len(list(root.glob("comparison*.json"))), 3)
            self.assertEqual(list((root / "outputs").rglob("*.mkv")), [])
            json.dumps(result, allow_nan=False)

    def test_default_attack_adds_variant_d_to_legacy_results_with_original_seed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            options = dict(
                results_path=str(root / "results.json"), injected_output_dir=str(root / "outputs"),
                attack_cache_dir=str(root / "cache"), max_clips=1,
            )
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=self._bundle()), patch(
                "pulse_attacker.inject_variants_into_video", side_effect=self._inject_stub
            ) as injecting, patch(
                "pulse_attacker._score_attacked_video_oof", return_value={"mean_prob": .3, "bypassed": True}
            ), redirect_stdout(io.StringIO()):
                run_pulse_attack(**options, variants=("variant_a", "variant_b", "variant_c"))
                resumed = run_pulse_attack(**options)
                self.assertEqual(set(injecting.call_args.args[1]), {"variant_d"})
                resumed_seed = injecting.call_args.kwargs["variant_seeds"]["variant_d"]
                fresh = run_pulse_attack(**options, resume=False)
                fresh_seed = injecting.call_args.kwargs["variant_seeds"]["variant_d"]
            self.assertEqual(injecting.call_count, 3)
            self.assertEqual(resumed_seed, fresh_seed)
            self.assertEqual(fresh_seed, 145)
            self.assertEqual(resumed, fresh)
            self.assertEqual(set(fresh["variants"]), {"variant_a", "variant_b", "variant_c", "variant_d"})
            self.assertEqual(fresh["variants"]["variant_d"]["num_attacked"], 1)
            json.dumps(fresh, allow_nan=False)

    def test_compression_survival_sweep_records_psnr_bitrate_and_cleans_mp4s(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            attacks = {}
            for amplitude in (0.8, 1.2, 1.6, 2.2):
                path = root / f"amplitude_{str(amplitude).replace('.', 'p')}.mkv"
                path.write_bytes(b"ffv1")
                attacks[amplitude] = {
                    "path": str(path),
                    "mean_psnr_db": 54.0 - amplitude,
                    "video_id": "fake1",
                }

            def fake_encode(source, output, *, bitrate_kbps, **kwargs):
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_bytes(b"mp4" + bytes([bitrate_kbps % 251]))
                return {"output_path": str(output), "size_bytes": Path(output).stat().st_size}

            def fake_score(path, **kwargs):
                bitrate = int(Path(path).stem.rsplit("_", 1)[-1].removesuffix("k"))
                return {
                    "mean_prob": 0.4 if bitrate >= 1000 else 0.7,
                    "pred_label": 0 if bitrate >= 1000 else 1,
                    "bypassed": bitrate >= 1000,
                    "num_windows": 2,
                }

            with patch("forensics_benchmark.reencode_h264_bitrate", side_effect=fake_encode) as encoding, patch(
                "pulse_attacker._score_attacked_video_oof", side_effect=fake_score
            ) as scoring, patch("pulse_attacker._video_pair_psnr", return_value=41.5), patch(
                "pulse_attacker._video_duration_seconds", return_value=2.0
            ):
                result_path = root / "compression.json"
                result = evaluate_attack_under_compression(
                    attacks,
                    bitrates_kbps=(2000, 1000, 500),
                    amplitudes=(0.8, 1.2, 1.6, 2.2),
                    fold_model=object(),
                    model_path=str(root / "model.task"),
                    cache_dir=root / "roi_cache",
                    results_path=result_path,
                )

            self.assertEqual(encoding.call_count, 12)
            self.assertEqual(scoring.call_count, 12)
            self.assertEqual(len(result["results"]), 12)
            self.assertAlmostEqual(result["survival_curve"]["0.8"]["2000"]["detector_survival_rate"], 1.0)
            self.assertIsNone(result["survival_curve"]["0.8"]["2000"]["pulse_survival_rate"])
            self.assertAlmostEqual(result["survival_curve"]["0.8"]["500"]["detector_survival_rate"], 0.0)
            self.assertEqual(result["evaluation_mode"], "frozen_oof")
            for amplitude in (0.8, 1.2, 1.6, 2.2):
                curve = result["curves"][str(amplitude)]
                self.assertAlmostEqual(curve["attack_psnr_db"], 54.0 - amplitude)
                self.assertEqual(set(curve["bitrates"]), {"2000", "1000", "500"})
                for row in curve["bitrates"].values():
                    self.assertEqual(row["compression_psnr_db"], 41.5)
                    self.assertEqual(row["file_bitrate_kbps"], 0.016)
                    self.assertTrue(row["h264_survives"] == row["bypass_survives"])
                    self.assertEqual(row["pixel_format"], "yuv420p")
            self.assertEqual(list(root.rglob("*.mp4")), [])
            self.assertTrue(result_path.is_file())
            json.dumps(result, allow_nan=False)

    def test_compression_sweep_rejects_ambiguous_single_clip_and_kept_output_without_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "attack.mkv"
            path.write_bytes(b"ffv1")
            with self.assertRaisesRegex(ValueError, "multiple amplitudes"):
                evaluate_attack_under_compression(
                    path,
                    fold_model=object(),
                    amplitudes=(0.8, 1.2),
                )
            with self.assertRaisesRegex(ValueError, "output_dir"):
                evaluate_attack_under_compression(
                    path,
                    fold_model=object(),
                    amplitudes=(0.8,),
                    keep_encoded=True,
                )

    def test_compression_sweep_uses_real_h264_and_reports_pulse_survival(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            writer_path = root / "attacked_source.mkv"
            writer = cv2.VideoWriter(
                str(writer_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            try:
                rng = np.random.default_rng(19)
                for _ in range(30):
                    writer.write(rng.integers(40, 220, size=(120, 160, 3), dtype=np.uint8))
            finally:
                writer.release()

            attacks = {
                amplitude: {
                    "path": str(writer_path),
                    "mean_psnr_db": 54.0,
                    "video_id": "fake1",
                    "target_bpm": 75.0,
                }
                for amplitude in (0.8, 1.2)
            }
            with patch(
                "pulse_attacker._score_attacked_video_oof",
                return_value={"mean_prob": 0.3, "pred_label": 0, "bypassed": True, "num_windows": 1},
            ), patch("pulse_attacker._recover_compressed_pulse_bpm", return_value=74.0):
                result = evaluate_attack_under_compression(
                    attacks,
                    bitrates_kbps=(200, 100),
                    amplitudes=(0.8, 1.2),
                    fold_model=object(),
                    model_path=str(root / "model.task"),
                    max_seconds=1.0,
                    target_height=120,
                    pulse_tolerance_bpm=3.0,
                )

            self.assertEqual(len(result["results"]), 4)
            for row in result["results"]:
                self.assertEqual(row["codec"], "h264")
                self.assertEqual(row["pixel_format"], "yuv420p")
                self.assertGreater(row["encoded_size_bytes"], 0)
                self.assertGreater(row["file_bitrate_kbps"], 0)
                self.assertEqual(row["recovered_bpm"], 74.0)
                self.assertEqual(row["pulse_survives"], True)
                self.assertEqual(row["bypass_survives"], True)
                self.assertIsNotNone(row["compression_psnr_db"])
            self.assertEqual(list(root.glob("*.mp4")), [])

    def test_run_pulse_attack_quantifies_bypass_and_auc_drop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd_dir = root / "dfd_dataset"
            orig_dir = dfd_dir / "DFD_original sequences"
            fake_dir = dfd_dir / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            orig_dir.mkdir(parents=True)
            fake_dir.mkdir(parents=True)

            actors = [f"{i:02d}" for i in range(1, 13)]
            for idx, actor in enumerate(actors):
                (orig_dir / f"{actor}__talking_angry_couch.mp4").write_bytes(b"orig")
                other = actors[idx ^ 1]
                (fake_dir / f"{actor}_{other}__talking_angry_couch__HASH.mp4").write_bytes(b"fake")

            def fake_get_rois(video_path, model_path, cache_dir=None, max_seconds=20.0, target_height=720):
                p = Path(video_path)
                stem = p.stem
                if p.suffix == ".mkv":
                    # Attacked clip inherits synchronized coherent pulse (plus small Variant C offset)
                    import re
                    actor_num = int(re.search(r"(\d+)_", stem).group(1))
                    is_c = "variant_c" in stem
                    rois = _synthesize_roi_pulse_video(
                        duration_sec=15.0, fs=30.0, hr_bpm=72.0, is_fake=False, seed=actor_num + 999
                    )
                    if is_c:
                        rng = np.random.default_rng(actor_num)
                        rois["left_cheek"] += 0.05 * rng.normal(size=rois["left_cheek"].shape)
                    return rois

                is_fake = "DFD_manipulated_sequences" in p.parts
                actor_num = int(stem.split("_")[0])
                return _synthesize_roi_pulse_video(
                    duration_sec=20.0,
                    fs=30.0,
                    hr_bpm=64.0 + 3.0 * actor_num,
                    is_fake=is_fake,
                    seed=actor_num * 10 + int(is_fake),
                )

            inject_calls = []

            def fake_inject_variants(video_path, variant_outputs, **kwargs):
                inject_calls.append(video_path)
                out = {}
                for v, p_str in variant_outputs.items():
                    p = Path(p_str)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"ffv1_mock")
                    out[v] = {"output_path": str(p), "mean_psnr_db": 46.5}
                return out

            results_file = root / "attack_results.json"
            with (
                patch("pulse_attacker.get_multi_roi_video_signals", side_effect=fake_get_rois),
                patch("pulse_attacker.inject_variants_into_video", side_effect=fake_inject_variants),
                redirect_stdout(io.StringIO()),
            ):
                run_pulse_attack(
                    dataset_root=str(dfd_dir),
                    model_path=str(root / "dummy.task"),
                    detector_cache_dir=str(root / "roi_cache"),
                    injected_output_dir=str(root / "injected"),
                    attack_cache_dir=str(root / "attack_cache"),
                    results_path=str(results_file),
                    variants=("variant_a", "variant_b", "variant_c"),
                    max_clips=2,
                    detector_max_pairs=12,
                    n_splits=5,
                    keep_sample_videos=1,
                    purge_after_eval=True,
                    resume=True,
                    seed=42,
                )
                summary = run_pulse_attack(
                    dataset_root=str(dfd_dir),
                    model_path=str(root / "dummy.task"),
                    detector_cache_dir=str(root / "roi_cache"),
                    injected_output_dir=str(root / "injected"),
                    attack_cache_dir=str(root / "attack_cache"),
                    results_path=str(results_file),
                    variants=("variant_a", "variant_b", "variant_c"),
                    max_clips=4,
                    detector_max_pairs=12,
                    n_splits=5,
                    keep_sample_videos=1,
                    purge_after_eval=True,
                    resume=True,
                    seed=42,
                )

            self.assertEqual(len(inject_calls), 4)
            self.assertEqual(len(list((root / "injected" / "variant_a").glob("*.mkv"))), 1)
            self.assertGreaterEqual(summary["clean_video_roc_auc"], 0.85)
            for v in ("variant_a", "variant_b", "variant_c"):
                vs = summary["variants"][v]
                self.assertEqual(vs["num_attacked"], 4)
                self.assertGreater(vs["bypass_rate"], 0.5)
                self.assertGreater(vs["auc_drop"], 0.0)
                self.assertAlmostEqual(vs["mean_psnr_db"], 46.5)

            self.assertTrue(results_file.is_file())
            saved = json.loads(results_file.read_text(encoding="utf-8"))
            self.assertEqual(set(saved["variants"]), {"variant_a", "variant_b", "variant_c"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
