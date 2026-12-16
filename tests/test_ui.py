"""Unit and integration tests for the real-time laptop-camera web UI."""

from __future__ import annotations

from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_deepfake_detector import build_mock_face_landmarks
from rppg_core import _extract_roi_rgb_means, smooth_landmark_coordinates
from webcam_demo import RealtimeRPPGTracker


def _encode_bgr_jpeg(frame_bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode test JPEG frame")
    return encoded.tobytes()


def _make_synthetic_face_frame(
    width: int = 320,
    height: int = 240,
    base_rgb: tuple[float, float, float] = (155.0, 128.0, 112.0),
) -> np.ndarray:
    """Create a synthetic BGR frame with realistic skin tone across the face region."""
    frame_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    frame_rgb[:, :, 0] = int(round(base_rgb[0]))
    frame_rgb[:, :, 1] = int(round(base_rgb[1]))
    frame_rgb[:, :, 2] = int(round(base_rgb[2]))
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)


class _MockLandmarker:
    def __init__(self, landmarks=None) -> None:
        self._landmarks = build_mock_face_landmarks() if landmarks is None else landmarks
        self.closed = False
        self.calls = 0

    def detect_for_video(self, image, timestamp_ms: int):
        self.calls += 1
        return SimpleNamespace(face_landmarks=[self._landmarks])

    def close(self) -> None:
        self.closed = True


class TestLiveDetectorAnalyzer(unittest.TestCase):
    """Tests for uniform-resampled multi-ROI real-time M2 feature scoring."""

    def test_buffering_reports_progress_until_min_seconds(self):
        from ui.live_analysis import LiveDetectorAnalyzer

        analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        base = np.array([150.0, 125.0, 110.0], dtype=np.float64)
        state = None
        for i in range(60):  # 3 seconds at 20 fps
            t = i * 0.05
            state = analyzer.update(t, {"forehead": base, "left_cheek": base, "right_cheek": base})
        assert state is not None
        self.assertEqual(state["status"], "buffering")
        self.assertGreater(state["progress"], 0.35)
        self.assertLess(state["progress"], 0.75)
        self.assertIsNone(state["score"])
        self.assertIsNone(state["verdict"])

    def test_coherent_pulse_scores_real_and_beats_incoherent_noise_under_jittered_fps(self):
        from ui.live_analysis import LiveDetectorAnalyzer

        rng = np.random.default_rng(123)
        # Simulate variable laptop webcam intervals (~18-28 fps) over 9 seconds.
        timestamps = [0.0]
        while timestamps[-1] < 9.0:
            timestamps.append(timestamps[-1] + float(rng.uniform(0.032, 0.055)))

        # Coherent 78 BPM hemoglobin pulse across forehead, left cheek, right cheek
        f0 = 78.0 / 60.0
        coh_analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.25)
        coh_result = None
        for t in timestamps:
            pulse = 1.6 * np.sin(2.0 * np.pi * f0 * t)
            roi_means = {}
            for roi, dc in (
                ("forehead", np.array([162.0, 134.0, 118.0])),
                ("left_cheek", np.array([156.0, 129.0, 113.0])),
                ("right_cheek", np.array([158.0, 131.0, 115.0])),
            ):
                # Hemoglobin weighting: strongest modulation in green channel
                delta = np.array([0.3 * pulse, 1.0 * pulse, 0.3 * pulse]) + rng.normal(0, 0.05, size=3)
                roi_means[roi] = dc + delta
            coh_result = coh_analyzer.update(t, roi_means)

        assert coh_result is not None
        self.assertEqual(coh_result["status"], "ready")
        self.assertEqual(coh_result["verdict"], "REAL")
        self.assertLess(coh_result["score"], coh_result["gate"])
        self.assertGreater(coh_result["coherence"], 0.7)
        self.assertGreater(coh_result["plv"], 0.7)
        self.assertEqual(coh_result["num_rois"], 3)
        for roi in ("forehead", "left_cheek", "right_cheek"):
            self.assertIn(roi, coh_result["roi_bpms"])
            self.assertAlmostEqual(coh_result["roi_bpms"][roi], 78.0, delta=4.0)

        # Compare against spatially incoherent random RGB noise across the 3 ROIs
        noise_analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.25)
        noise_result = None
        for t in timestamps:
            roi_means = {
                roi: np.array([155.0, 130.0, 115.0]) + rng.normal(0, 2.5, size=3)
                for roi in ("forehead", "left_cheek", "right_cheek")
            }
            noise_result = noise_analyzer.update(t, roi_means)

        assert noise_result is not None
        self.assertEqual(noise_result["status"], "ready")
        self.assertGreater(noise_result["score"], coh_result["score"])
        self.assertGreaterEqual(noise_result["score"], noise_result["gate"])
        self.assertEqual(noise_result["verdict"], "FAKE")

    def test_reset_clears_accumulated_buffers(self):
        from ui.live_analysis import LiveDetectorAnalyzer

        analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        base = np.array([150.0, 125.0, 110.0], dtype=np.float64)
        for i in range(40):
            analyzer.update(i * 0.05, {"forehead": base, "left_cheek": base, "right_cheek": base})
        analyzer.reset()
        state = analyzer.update(0.0, None)
        self.assertEqual(state["status"], "buffering")
        self.assertEqual(state["progress"], 0.0)

    def test_compute_cardiac_spectrum_locates_peak_bpm_and_normalizes_power(self):
        from ui.live_analysis import compute_cardiac_spectrum

        fs = 30.0
        t = np.arange(int(10 * fs), dtype=np.float64) / fs
        rng = np.random.default_rng(7)
        pulse = np.sin(2.0 * np.pi * (84.0 / 60.0) * t) + rng.normal(0, 0.25, size=len(t))
        spec = compute_cardiac_spectrum(pulse, fs=fs, n_bins=64)

        self.assertEqual(len(spec["bpm_axis"]), 64)
        self.assertEqual(len(spec["power"]), 64)
        self.assertGreaterEqual(spec["bpm_axis"][0], 42.0)
        self.assertLessEqual(spec["bpm_axis"][-1], 180.0)
        self.assertAlmostEqual(max(spec["power"]), 1.0, places=3)
        self.assertIsNotNone(spec["peak_bpm"])
        self.assertAlmostEqual(spec["peak_bpm"], 84.0, delta=3.0)
        self.assertIsNotNone(spec["snr_db"])
        self.assertGreater(spec["snr_db"], 3.0)

    def test_evaluate_signal_quality_flags_motion_dark_exposure_and_missing_face(self):
        from ui.live_analysis import evaluate_signal_quality

        lm = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        good_rois = {
            "forehead": np.array([160.0, 132.0, 116.0]),
            "left_cheek": np.array([155.0, 128.0, 112.0]),
            "right_cheek": np.array([157.0, 130.0, 114.0]),
        }
        q_good = evaluate_signal_quality(lm, lm, good_rois)
        self.assertEqual(q_good["level"], "good")
        self.assertTrue(all(q_good["rois"].values()))

        # Rapid head motion (>0.035 normalized shift) -> low quality
        shifted = lm + np.array([0.05, 0.03], dtype=np.float64)
        q_motion = evaluate_signal_quality(shifted, lm, good_rois)
        self.assertEqual(q_motion["level"], "low")

        # Very dark underexposed skin -> low quality
        dark_rois = {k: np.array([15.0, 14.0, 13.0]) for k in good_rois}
        q_dark = evaluate_signal_quality(lm, lm, dark_rois)
        self.assertEqual(q_dark["level"], "low")

        # Missing face -> low quality
        q_none = evaluate_signal_quality(None, lm, {})
        self.assertEqual(q_none["level"], "low")

    def test_realistic_noisy_webcam_pulse_scores_real_while_incoherent_scores_fake(self):
        from ui.live_analysis import LiveDetectorAnalyzer

        rng = np.random.default_rng(2026)
        timestamps = [0.0]
        while timestamps[-1] < 9.5:
            timestamps.append(timestamps[-1] + float(rng.uniform(0.042, 0.062)))  # ~16-24 fps

        f0 = 74.0 / 60.0
        real_analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        real_res = None
        for t in timestamps:
            pulse = 1.0 * np.sin(2.0 * np.pi * f0 * t)
            resp = 0.6 * np.sin(2.0 * np.pi * 0.25 * t)
            drift = 1.2 * np.sin(2.0 * np.pi * 0.07 * t)
            roi_means = {}
            for roi, dc in (
                ("forehead", np.array([158.0, 131.0, 114.0])),
                ("left_cheek", np.array([152.0, 126.0, 109.0])),
                ("right_cheek", np.array([154.0, 128.0, 111.0])),
            ):
                # Realistic indoor webcam: subtle hemoglobin pulse + global illumination drift
                # + respiratory sway + moderate sensor noise + 8-bit quantization.
                hb = np.array([0.3, 1.0, 0.3]) * pulse
                global_light = np.array([1.0, 1.0, 1.0]) * (drift + resp)
                sensor = rng.normal(0.0, 0.35, size=3)
                roi_means[roi] = np.round(dc + hb + global_light + sensor)
            real_res = real_analyzer.update(t, roi_means, signal_quality="good")

        assert real_res is not None
        self.assertEqual(real_res["status"], "ready")
        self.assertEqual(real_res["verdict"], "REAL")
        self.assertLess(real_res["score"], 0.45)

        # Stationary pulse-less / decorrelated face (signal_quality="good") must score FAKE
        fake_analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        fake_res = None
        for t in timestamps:
            roi_means = {}
            for idx, roi in enumerate(("forehead", "left_cheek", "right_cheek")):
                f_mis = [0.95, 1.85, 2.55][idx]
                jitter = 0.4 * np.sin(2.0 * np.pi * f_mis * t + idx * 1.9)
                hf = 1.1 * np.sin(2.0 * np.pi * (4.2 + idx * 0.9) * t)
                roi_means[roi] = np.array([155.0, 128.0, 112.0]) + np.array([0.3, 1.0, 0.3]) * (jitter + hf) + rng.normal(0, 0.45, size=3)
            fake_res = fake_analyzer.update(t, roi_means, signal_quality="good")

        assert fake_res is not None
        self.assertEqual(fake_res["status"], "ready")
        self.assertEqual(fake_res["verdict"], "FAKE")
        self.assertGreaterEqual(fake_res["score"], 0.55)

    def test_low_signal_quality_holds_verdict_instead_of_false_fake(self):
        from ui.live_analysis import LiveDetectorAnalyzer

        rng = np.random.default_rng(11)
        analyzer = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        f0 = 76.0 / 60.0
        t = 0.0
        res = None
        for _ in range(160):
            t += 0.05
            pulse = 1.2 * np.sin(2.0 * np.pi * f0 * t)
            rois = {
                roi: np.array([155.0, 128.0, 112.0]) + np.array([0.3, 1.0, 0.3]) * pulse + rng.normal(0, 0.15, size=3)
                for roi in ("forehead", "left_cheek", "right_cheek")
            }
            res = analyzer.update(t, rois, signal_quality="good")

        assert res is not None and res["verdict"] == "REAL"
        held = analyzer.update(t + 0.6, None, signal_quality="low")
        self.assertEqual(held["status"], "low_signal")
        self.assertEqual(held["verdict"], "REAL")


class TestTrainedDfdScoring(unittest.TestCase):

    @staticmethod
    def _write_weights(path: Path):
        from deepfake_detector import _build_classifier_pipeline, save_detector_weights

        rng = np.random.default_rng(23)
        X = rng.normal(size=(40, 51))
        pipeline = _build_classifier_pipeline("logreg", 42).fit(X, np.tile([0, 1], 20))
        return save_detector_weights(pipeline, path)

    def test_trained_analyzer_uses_offline_features_and_raw_probability(self):
        from deepfake_detector import extract_video_window_features, score_detector_weights
        from tests.test_deepfake_detector import _synthesize_roi_pulse_video
        from ui.live_analysis import LiveDetectorAnalyzer

        with tempfile.TemporaryDirectory() as tmpdir:
            weights = self._write_weights(Path(tmpdir) / "dfd_detector.json")
            analyzer = LiveDetectorAnalyzer(
                scoring_mode="trained_dfd", detector_weights=weights, update_interval_sec=0.5
            )
            rois = _synthesize_roi_pulse_video(duration_sec=8.0, fs=30.0, seed=16)
            with patch("ui.live_analysis.extract_video_window_features", wraps=extract_video_window_features) as extracting:
                for i in range(240):
                    result = analyzer.update(i / 30.0, {roi: rois[roi][i] for roi in ("forehead", "left_cheek", "right_cheek")})
                inputs = extracting.call_args.args[0]
                coh, pivot = extract_video_window_features(inputs, **extracting.call_args.kwargs)
            expected = float(np.mean(score_detector_weights(np.hstack([coh, pivot]), weights)))
            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["scoring_mode"], "trained_dfd")
            self.assertAlmostEqual(result["score"], expected, delta=0.00005)
            self.assertEqual(result["gate"], 0.65)
            self.assertEqual(result["verdict"], "FAKE" if expected >= 0.65 else "REAL")
            held = analyzer.update(8.0, None, signal_quality="low")
            self.assertEqual(held["score"], result["score"])
            analyzer.set_scoring_mode("proxy")
            self.assertEqual(analyzer.update(8.1, None)["status"], "buffering")
            self.assertEqual(analyzer.gate, 0.50)

            incomplete = LiveDetectorAnalyzer(scoring_mode="trained_dfd", detector_weights=weights)
            for i in range(240):
                partial = incomplete.update(i / 30.0, {"forehead": rois["forehead"][i], "left_cheek": rois["left_cheek"][i]})
            self.assertEqual(partial["status"], "buffering")
            self.assertIsNone(partial["score"])

    def test_detector_api_selects_models_atomically_and_resets_both_sides(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker
        from ui.manifest import DemoManifest

        with tempfile.TemporaryDirectory() as tmpdir:
            assets = Path(tmpdir) / "assets"
            self._write_weights(assets / "models" / "dfd_detector.json")
            manifest = DemoManifest.load(assets_dir=assets)
            worker = PreviewWorker(manifest)
            with TestClient(create_app(manifest, worker)) as client:
                self.assertEqual(client.get("/api/state").json()["detector_config"]["scoring_mode"], "proxy")
                response = client.post("/api/detector-config", json={"scoring_mode": "trained_dfd"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["detector_config"]["gate"], 0.65)
                for name in ("_live_detector", "_live_detector_attacked", "_clip_detector_left", "_clip_detector_right"):
                    self.assertEqual(getattr(worker, name).scoring_mode, "trained_dfd")
                self.assertEqual(client.post("/api/detector-config", json={"scoring_mode": "unknown"}).status_code, 422)
                # Existing callers can still toggle the simulator without specifying an engine.
                self.assertTrue(client.post("/api/detector-config", json={"simulate_deepfake": True}).json()["simulate_deepfake"])
                reset = client.post("/api/restart").json()["state"]
                self.assertEqual(reset["detector_config"]["scoring_mode"], "proxy")

            for corrupt in (False, True):
                isolated_assets = Path(tmpdir) / f"unavailable-{corrupt}"
                if corrupt:
                    target = isolated_assets / "models" / "dfd_detector.json"
                    target.parent.mkdir(parents=True)
                    target.write_text('{"schema_version": 99}', encoding="utf-8")
                with patch("ui.config.DETECTOR_WEIGHTS_PATH", Path(tmpdir) / "missing.json"):
                    empty_manifest = DemoManifest.load(assets_dir=isolated_assets)
                    missing_worker = PreviewWorker(empty_manifest)
                    with TestClient(create_app(empty_manifest, missing_worker)) as client:
                        response = client.post("/api/detector-config", json={"scoring_mode": "trained_dfd", "simulate_deepfake": True})
                        self.assertEqual(response.status_code, 409)
                        state = client.get("/api/state").json()
                        self.assertEqual(state["detector_config"]["scoring_mode"], "proxy")
                        self.assertFalse(state["simulate_deepfake"])

    def test_uploaded_and_prepared_clips_use_trained_scores_on_both_sides(self):
        from ui.capture import PreviewWorker
        from ui.manifest import DemoManifest

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            assets = root / "assets"
            self._write_weights(assets / "models" / "dfd_detector.json")
            video = root / "pulse.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(145):
                    frame = _make_synthetic_face_frame(160, 120).astype(np.float64)
                    frame[:, :, 1] += 2.5 * np.sin(2 * np.pi * 1.2 * i / 20.0)
                    writer.write(np.clip(frame, 0, 255).astype(np.uint8))
            finally:
                writer.release()
            with patch("ui.capture.create_face_landmarker", return_value=_MockLandmarker()), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(DemoManifest.load(assets_dir=assets), width=160, height=120)
                try:
                    worker.set_detector_config(scoring_mode="trained_dfd")
                    worker.save_and_activate_upload(video.read_bytes(), "pulse.avi", act=2)
                    worker._apply_pending()
                    for _ in range(140):
                        self.assertTrue(worker._process_single())
                    state = worker.state()
                    self.assertEqual(state["detector_features"]["status"], "ready")
                    self.assertEqual(state["session_log"]["act2_uploaded"]["scoring_mode"], "trained_dfd")

                    worker.set_act(3)
                    worker._apply_pending()
                    for _ in range(140):
                        self.assertTrue(worker._process_uploaded_attack())
                    state = worker.state()
                    for side in ("clean_detector", "attacked_detector"):
                        self.assertEqual(state["live_attack"][side]["status"], "ready")
                        self.assertEqual(state["live_attack"][side]["scoring_mode"], "trained_dfd")

                    worker.set_source({"mode": "clip", "path": str(video)})
                    worker._apply_pending()
                    for _ in range(140):
                        self.assertTrue(worker._process_single())
                    self.assertEqual(worker.state()["detector_features"]["scoring_mode"], "trained_dfd")

                    worker.set_source({"mode": "compare", "left_path": str(video), "right_path": str(video)})
                    worker._apply_pending()
                    for _ in range(140):
                        self.assertTrue(worker._process_compare())
                    attack = worker.state()["live_attack"]
                    self.assertEqual(attack["clean_detector"]["status"], "ready")
                    self.assertEqual(attack["clean_detector"]["score"], attack["attacked_detector"]["score"])
                finally:
                    worker.stop()

    def test_prepare_copies_valid_weights_and_explicit_export_uses_roi_cache(self):
        from contextlib import redirect_stdout
        import io
        from ui.prepare_demo import _prepare_detector_weights

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "drive" / "models" / "dfd_detector.json"
            weights = self._write_weights(source)
            assets = root / "assets"
            with redirect_stdout(io.StringIO()):
                target = _prepare_detector_weights(root / "drive", assets)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), weights)
            with patch("deepfake_detector.export_detector_from_roi_cache") as exporting, redirect_stdout(io.StringIO()):
                exporting.return_value = {"num_videos": 6, "num_windows": 12, "video_roc_auc": 0.8}
                _prepare_detector_weights(root / "drive", assets, export=True)
                self.assertEqual(exporting.call_args.args[0], root / "drive" / "cache" / "m2_roi_signals")
            with self.assertRaises(ValueError):
                _prepare_detector_weights(root / "drive", assets, export=True, no_copy=True)


class TestLivePulseInjector(unittest.TestCase):
    """Tests for real-time feathered-skin synthetic pulse injection (Variants A/B/C/D)."""

    def test_additive_default_parity_and_multiplicative_display_boost_keeps_measurement(self):
        from ui.live_analysis import LivePulseInjector
        frame = _make_synthetic_face_frame(160, 120)
        frame[:, :80] //= 2
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        for variant in ("a", "b", "c", "d"):
            options = dict(variant=variant, target_bpm=90., amplitude=1.2, seed=7)
            default = LivePulseInjector(**options)
            explicit = LivePulseInjector(**options, modulation_mode="additive")
            first, psnr = default.inject_frame(frame, landmarks, .2)
            second, other_psnr = explicit.inject_frame(frame, landmarks, .2)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(psnr, other_psnr)
            relative = LivePulseInjector(**options, modulation_mode="multiplicative")
            boosted = LivePulseInjector(**options, modulation_mode="multiplicative")
            measured, _, psnr = relative.inject_frame_with_preview(frame, landmarks, .2)
            other, display, boosted_psnr = boosted.inject_frame_with_preview(frame, landmarks, .2, display_boost=8.)
            np.testing.assert_array_equal(measured, other)
            self.assertEqual(psnr, boosted_psnr)
            self.assertGreater(psnr, 44.)
            self.assertGreater(float(np.mean(np.abs(display.astype(float) - frame))), float(np.mean(np.abs(other.astype(float) - frame))))
            np.testing.assert_array_equal(measured[5, 5], frame[5, 5])
            np.testing.assert_array_equal(measured[int(.42 * 120), int(.385 * 160)], frame[int(.42 * 120), int(.385 * 160)])
            config = relative.config_dict()
            with self.assertRaisesRegex(ValueError, "modulation_mode"):
                relative.configure(modulation_mode="invalid", amplitude=5.)
            self.assertEqual(relative.config_dict(), config)

    def test_multiplicative_pulse_is_recoverable_from_shaded_skin(self):
        from ui.live_analysis import LivePulseInjector
        frame = _make_synthetic_face_frame(160, 120)
        frame[:, :80] //= 2
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        injector = LivePulseInjector(variant="a", target_bpm=90., amplitude=1.2, modulation_mode="multiplicative")
        tracker = RealtimeRPPGTracker(window_sec=10., min_seconds=6., method="pos")
        for i in range(180):
            injected, _ = injector.inject_frame(frame, landmarks, i / 20.)
            rois = _extract_roi_rgb_means(injected[:, :, ::-1].copy(), landmarks, 160, 120, include_forehead=True, allow_partial=True)
            mean_rgb = np.mean([values for values in rois.values() if np.all(np.isfinite(values))], axis=0)
            state = tracker.update(i / 20., mean_rgb)
        self.assertEqual(state["status"], "ready")
        self.assertAlmostEqual(state["bpm"], 90., delta=5.)

    def test_variant_d_live_pulse_retains_fundamental_and_second_harmonic_in_both_modes(self):
        from rppg_core import estimate_bpm_fft, filter_rppg
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(64, 48)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        # Use a fully interior skin patch to isolate temporal synthesis from mask geometry.
        alpha_maps = {"skin_alpha": np.ones(frame.shape[:2], dtype=np.float32)}
        fs = 30.0
        timestamps = np.arange(int(40 * fs)) / fs
        freq = np.fft.rfftfreq(len(timestamps), d=1.0 / fs)
        for mode in ("additive", "multiplicative"):
            with self.subTest(mode=mode):
                injector = LivePulseInjector(
                    variant="d", target_bpm=72.0, amplitude=1.2, seed=7, modulation_mode=mode
                )
                means = []
                for timestamp in timestamps:
                    measured, _, psnr = injector.inject_frame_with_preview(
                        frame, landmarks, timestamp, alpha_maps=alpha_maps
                    )
                    self.assertGreater(psnr, 44.0)
                    means.append(float(measured[:, :, 1].mean()))
                pulse = np.asarray(means)
                self.assertAlmostEqual(estimate_bpm_fft(filter_rppg(pulse, fs=fs), fs=fs), 72.0, delta=4.0)
                power = np.abs(np.fft.rfft(pulse - pulse.mean())) ** 2
                fundamental = float(power[(freq > 0.9) & (freq < 1.5)].sum())
                harmonic = float(power[(freq > 2.0) & (freq < 2.8)].sum())
                self.assertGreater(harmonic / fundamental, 0.04)
                self.assertLess(harmonic / fundamental, 0.09)

    def test_inject_frame_preserves_high_psnr_and_excludes_eyes_and_mouth(self):
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(320, 240)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        for variant in ("a", "b", "c", "d"):
            injector = LivePulseInjector(variant=variant, target_bpm=102.0, amplitude=0.8, seed=7)
            injected, psnr = injector.inject_frame(frame, landmarks, timestamp_sec=0.25)
            self.assertEqual(injected.shape, frame.shape)
            self.assertEqual(injected.dtype, np.uint8)
            self.assertIsNotNone(psnr)
            self.assertGreater(psnr, 44.0, f"Variant {variant} PSNR too low: {psnr}")

            # Verify interior of left eye and mouth are untouched (mask excludes them).
            left_eye_px = (
                int(round(0.5 * (landmarks[386, 0] + landmarks[374, 0]) * 320)),
                int(round(0.5 * (landmarks[386, 1] + landmarks[374, 1]) * 240)),
            )
            mouth_px = (
                int(round(0.5 * (landmarks[13, 0] + landmarks[14, 0]) * 320)),
                int(round(0.5 * (landmarks[13, 1] + landmarks[14, 1]) * 240)),
            )
            np.testing.assert_array_equal(injected[left_eye_px[1], left_eye_px[0]], frame[left_eye_px[1], left_eye_px[0]])
            np.testing.assert_array_equal(injected[mouth_px[1], mouth_px[0]], frame[mouth_px[1], mouth_px[0]])

    def test_injected_pulse_is_recoverable_at_target_bpm(self):
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(320, 240)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        injector = LivePulseInjector(variant="b", target_bpm=108.0, amplitude=1.2, seed=42)
        tracker = RealtimeRPPGTracker(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5, method="pos")

        state = None
        for i in range(180):  # 9.0 seconds at 20 fps
            t = i / 20.0
            injected_bgr, _ = injector.inject_frame(frame, landmarks, timestamp_sec=t)
            rgb = cv2.cvtColor(injected_bgr, cv2.COLOR_BGR2RGB)
            roi_means = _extract_roi_rgb_means(rgb, landmarks, 320, 240, include_forehead=True, allow_partial=True)
            valid = [v for v in roi_means.values() if np.all(np.isfinite(v))]
            mean_rgb = np.mean(np.asarray(valid, dtype=np.float64), axis=0)
            state = tracker.update(t, mean_rgb)

        assert state is not None
        self.assertEqual(state["status"], "ready")
        self.assertIsNotNone(state["bpm"])
        self.assertAlmostEqual(state["bpm"], 108.0, delta=5.0)

    def test_visual_boost_increases_pixel_delta_and_rejects_bad_config(self):
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(320, 240)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        subtle = LivePulseInjector(variant="a", target_bpm=90.0, amplitude=0.8, visual_boost=1.0, seed=1)
        boosted = LivePulseInjector(variant="a", target_bpm=90.0, amplitude=0.8, visual_boost=8.0, seed=1)

        # At t = 1/(4*f0) = 1/6 s, sin(2*pi*1.5*t) == 1.0 (peak modulation)
        t_peak = 1.0 / (4.0 * (90.0 / 60.0))
        sub_frame, sub_psnr = subtle.inject_frame(frame, landmarks, timestamp_sec=t_peak)
        boost_frame, boost_psnr = boosted.inject_frame(frame, landmarks, timestamp_sec=t_peak)
        assert sub_psnr is not None and boost_psnr is not None
        self.assertGreater(sub_psnr, boost_psnr)
        self.assertGreater(
            float(np.mean(np.abs(boost_frame.astype(np.float64) - frame.astype(np.float64)))),
            float(np.mean(np.abs(sub_frame.astype(np.float64) - frame.astype(np.float64)))),
        )

        with self.assertRaises(ValueError):
            subtle.configure(variant="z")
        with self.assertRaises(ValueError):
            subtle.configure(target_bpm=250.0)

    def test_deepfake_simulator_flips_coherent_real_frames_to_fake_and_preserves_eyes_mouth(self):
        from ui.live_analysis import LiveDeepfakeSimulator, LiveDetectorAnalyzer

        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        sim = LiveDeepfakeSimulator(seed=101)
        real_det = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
        fake_det = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)

        f0 = 75.0 / 60.0
        real_state = None
        fake_state = None
        left_eye_px = (
            int(round(0.5 * (landmarks[386, 0] + landmarks[374, 0]) * 320)),
            int(round(0.5 * (landmarks[386, 1] + landmarks[374, 1]) * 240)),
        )
        mouth_px = (
            int(round(0.5 * (landmarks[13, 0] + landmarks[14, 0]) * 320)),
            int(round(0.5 * (landmarks[13, 1] + landmarks[14, 1]) * 240)),
        )

        for i in range(160):  # 8.0 s at 20 fps
            t = i / 20.0
            pulse = 1.6 * np.sin(2.0 * np.pi * f0 * t)
            base_rgb = (155.0 + 0.3 * pulse, 128.0 + 1.0 * pulse, 112.0 + 0.3 * pulse)
            frame_bgr = _make_synthetic_face_frame(320, 240, base_rgb=base_rgb)
            corrupted_bgr = sim.corrupt_frame(frame_bgr, landmarks, timestamp_sec=t)

            if i == 20:
                np.testing.assert_array_equal(
                    corrupted_bgr[left_eye_px[1], left_eye_px[0]],
                    frame_bgr[left_eye_px[1], left_eye_px[0]],
                )
                np.testing.assert_array_equal(
                    corrupted_bgr[mouth_px[1], mouth_px[0]],
                    frame_bgr[mouth_px[1], mouth_px[0]],
                )

            real_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            fake_rgb = cv2.cvtColor(corrupted_bgr, cv2.COLOR_BGR2RGB)
            real_rois = _extract_roi_rgb_means(real_rgb, landmarks, 320, 240, include_forehead=True, allow_partial=True)
            fake_rois = _extract_roi_rgb_means(fake_rgb, landmarks, 320, 240, include_forehead=True, allow_partial=True)
            real_state = real_det.update(t, real_rois, signal_quality="good")
            fake_state = fake_det.update(t, fake_rois, signal_quality="good")

        assert real_state is not None and fake_state is not None
        self.assertEqual(real_state["verdict"], "REAL")
        self.assertLess(real_state["score"], 0.45)
        self.assertEqual(fake_state["verdict"], "FAKE")
        self.assertGreaterEqual(fake_state["score"], 0.50)

    def test_pulse_injector_bypasses_simulated_deepfake_at_both_paper_and_live_amplitudes(self):
        from ui.live_analysis import LiveDeepfakeSimulator, LiveDetectorAnalyzer, LivePulseInjector

        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        f_real = 72.0 / 60.0

        for amp in (0.8, 1.8):
            sim = LiveDeepfakeSimulator(seed=101)
            injector = LivePulseInjector(variant="b", target_bpm=108.0, amplitude=amp, seed=42)
            left_det = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
            right_det = LiveDetectorAnalyzer(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5)
            right_tracker = RealtimeRPPGTracker(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5, method="pos")

            left_state = None
            right_state = None
            tracker_state = None
            for i in range(170):  # 8.5 s at 20 fps
                t = i / 20.0
                pulse = 1.4 * np.sin(2.0 * np.pi * f_real * t)
                frame_bgr = _make_synthetic_face_frame(
                    320, 240, base_rgb=(155.0 + 0.3 * pulse, 128.0 + 1.0 * pulse, 112.0 + 0.3 * pulse)
                )
                fake_bgr = sim.corrupt_frame(frame_bgr, landmarks, timestamp_sec=t)
                attacked_bgr, _, _ = injector.inject_frame_with_preview(fake_bgr, landmarks, timestamp_sec=t)

                fake_rgb = cv2.cvtColor(fake_bgr, cv2.COLOR_BGR2RGB)
                atk_rgb = cv2.cvtColor(attacked_bgr, cv2.COLOR_BGR2RGB)
                fake_rois = _extract_roi_rgb_means(fake_rgb, landmarks, 320, 240, include_forehead=True, allow_partial=True)
                atk_rois = _extract_roi_rgb_means(atk_rgb, landmarks, 320, 240, include_forehead=True, allow_partial=True)

                left_state = left_det.update(t, fake_rois, signal_quality="good")
                right_state = right_det.update(t, atk_rois, signal_quality="good")
                valid = [v for v in atk_rois.values() if np.all(np.isfinite(v))]
                tracker_state = right_tracker.update(t, np.mean(np.asarray(valid), axis=0))

            assert left_state is not None and right_state is not None and tracker_state is not None
            self.assertEqual(left_state["verdict"], "FAKE", f"Left did not read FAKE at amp={amp}: {left_state}")
            self.assertEqual(right_state["verdict"], "REAL", f"Right did not bypass to REAL at amp={amp}: {right_state}")
            self.assertLess(right_state["score"], 0.45)
            self.assertIsNotNone(tracker_state["bpm"])
            self.assertAlmostEqual(tracker_state["bpm"], 108.0, delta=5.0)

    def test_inject_frame_with_preview_display_boost_leaves_measured_frame_and_psnr_unchanged(self):
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(320, 240)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        t_peak = 1.0 / (4.0 * (96.0 / 60.0))

        inj_plain = LivePulseInjector(variant="a", target_bpm=96.0, amplitude=1.8, seed=9)
        inj_boost = LivePulseInjector(variant="a", target_bpm=96.0, amplitude=1.8, seed=9)

        meas_a, disp_a, psnr_a = inj_plain.inject_frame_with_preview(frame, landmarks, t_peak, display_boost=1.0)
        meas_b, disp_b, psnr_b = inj_boost.inject_frame_with_preview(frame, landmarks, t_peak, display_boost=8.0)

        np.testing.assert_array_equal(meas_a, meas_b)
        self.assertEqual(psnr_a, psnr_b)
        self.assertGreater(
            float(np.mean(np.abs(disp_b.astype(np.float64) - frame.astype(np.float64)))),
            float(np.mean(np.abs(disp_a.astype(np.float64) - frame.astype(np.float64)))),
        )

    def test_render_delta_heatmap_highlights_skin_and_keeps_eyes_and_mouth_dark(self):
        from ui.annotate import compose_delta_comparison, render_delta_heatmap
        from ui.live_analysis import LivePulseInjector

        frame = _make_synthetic_face_frame(320, 240)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        t_peak = 1.0 / (4.0 * (96.0 / 60.0))
        injector = LivePulseInjector(variant="a", target_bpm=96.0, amplitude=1.8, seed=3)
        injected, _ = injector.inject_frame(frame, landmarks, t_peak)

        heatmap = render_delta_heatmap(frame, injected, gain=25.0)
        self.assertEqual(heatmap.shape, frame.shape)
        self.assertEqual(heatmap.dtype, np.uint8)

        # Forehead skin center should glow brighter than untouched eye interior
        forehead_px = (int(0.50 * 320), int(0.24 * 240))
        left_eye_px = (
            int(round(0.5 * (landmarks[386, 0] + landmarks[374, 0]) * 320)),
            int(round(0.5 * (landmarks[386, 1] + landmarks[374, 1]) * 240)),
        )
        self.assertGreater(
            float(np.mean(heatmap[forehead_px[1], forehead_px[0]])),
            float(np.mean(heatmap[left_eye_px[1], left_eye_px[0]])) + 20.0,
        )

        composed = compose_delta_comparison(frame, injected, landmarks, 640, 360, gain=25.0)
        self.assertEqual(composed.shape, (360, 640, 3))
        self.assertEqual(composed.dtype, np.uint8)


class TestH264Stress(unittest.TestCase):
    """Actual codec checks plus cancellation/cleanup around static Act 4 sources."""

    @staticmethod
    def _make_video(root: Path, frame_count: int = 150) -> Path:
        path = root / "moving-pulse.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
        if not writer.isOpened():
            raise RuntimeError("Could not create the compression test video")
        yy, xx = np.mgrid[:120, :160]
        base = _make_synthetic_face_frame(160, 120).astype(np.float64)
        try:
            for i in range(frame_count):
                frame = base.copy()
                frame[:, :, 1] += 2.5 * np.sin(2 * np.pi * 1.3 * i / 20)
                frame[:, :, 0] += 12 * np.sin((xx + i) / 9.0)
                frame[:, :, 2] += 8 * np.cos((yy - i) / 8.0)
                writer.write(np.clip(frame, 0, 255).astype(np.uint8))
        finally:
            writer.release()
        return path

    @staticmethod
    def _make_worker(root: Path):
        from ui.capture import PreviewWorker
        from ui.manifest import DemoManifest

        return PreviewWorker(DemoManifest.load(assets_dir=root / "assets"), width=160, height=120, target_fps=24)

    def test_real_h264_aligned_playback_bitrate_telemetry_and_clean_reference(self):
        import imageio_ffmpeg

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = self._make_video(root)
            with patch("ui.capture.create_face_landmarker", return_value=_MockLandmarker()), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = self._make_worker(root)
                try:
                    worker.save_and_activate_upload(video.read_bytes(), video.name, act=4)
                    worker._apply_pending()
                    initial = worker.set_stress_config(codec="h264", preset="250k")
                    self.assertEqual(initial["stress_config"]["codec"], "h264")
                    job = worker._h264_encoder._job
                    self.assertTrue(job.done.wait(20), "H.264 encoding timed out")
                    job.thread.join(timeout=5)
                    encoded = worker._h264_encoder.snapshot()
                    self.assertEqual(encoded["encode_status"], "ready", encoded)
                    output_path = Path(encoded["output_path"])
                    directory = output_path.parent
                    self.assertTrue(output_path.is_file())
                    # Verify the codec and chroma format in the actual MP4 bitstream.
                    probe = subprocess.run(
                        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(output_path), "-f", "null", "-"],
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(probe.returncode, 0, probe.stderr)
                    self.assertIn("Video: h264", probe.stderr)
                    self.assertIn("yuv420p", probe.stderr)
                    with patch("ui.capture.apply_compression_stress", side_effect=AssertionError("H.264 must bypass JPEG simulation")):
                        for _ in range(145):
                            self.assertTrue(worker._process_uploaded_stress())
                    state = worker.state()
                    config = state["stress_config"]
                    self.assertEqual(config["pixel_format"], "yuv420p")
                    self.assertEqual(config["target_bitrate_kbps"], 250)
                    self.assertGreater(config["file_bitrate_kbps"], 0)
                    self.assertEqual(config["encoded_size_bytes"], output_path.stat().st_size)
                    self.assertNotIn("output_path", json.dumps(state))
                    self.assertAlmostEqual(
                        config["file_bitrate_kbps"], config["encoded_size_bytes"] * 8 / 7.5 / 1000, delta=0.01
                    )
                    self.assertIsNotNone(state["live_stress"]["psnr_db"])
                    self.assertIsNotNone(state["live_stress"]["stressed_bpm"])
                    self.assertEqual(worker._cap_left.get(cv2.CAP_PROP_POS_FRAMES), worker._h264_capture.get(cv2.CAP_PROP_POS_FRAMES))
                    row = state["session_log"]["act4_sweep"]["250k"]
                    self.assertEqual(row["codec"], "h264")
                    self.assertEqual(row["target_bitrate_kbps"], 250)
                    self.assertEqual(row["file_bitrate_kbps"], config["file_bitrate_kbps"])

                    worker.set_stress_config(window_sec=6)
                    self.assertIs(worker._h264_encoder._job, job)
                    worker._loop_clip()
                    self.assertTrue(worker._process_uploaded_stress())
                    self.assertEqual(worker._cap_left.get(cv2.CAP_PROP_POS_FRAMES), 1)
                    self.assertEqual(worker._h264_capture.get(cv2.CAP_PROP_POS_FRAMES), 1)

                    clean = worker.set_stress_config(preset="clean")
                    self.assertFalse(directory.exists())
                    self.assertIsNone(worker._h264_capture)
                    self.assertEqual(clean["stress_config"]["encode_status"], "not_required")
                    self.assertIsNone(clean["stress_config"]["target_bitrate_kbps"])
                    worker._process_uploaded_stress()
                    self.assertIsNone(worker.state()["live_stress"]["psnr_db"])
                finally:
                    worker.stop()

    def test_cancels_encoding_on_source_replacement_codec_bitrate_clear_reset_and_stop(self):
        import threading

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = self._make_video(root, frame_count=90)
            data = video.read_bytes()
            for action in ("source", "replacement", "codec", "bitrate", "clear", "restart", "stop"):
                with self.subTest(action=action):
                    started = threading.Event()
                    outputs = []

                    def held_encode(source, output, *, bitrate_kbps, cancel_event, **kwargs):
                        output = Path(output)
                        outputs.append(output)
                        output.write_bytes(b"partial")
                        started.set()
                        if not cancel_event.wait(10):
                            raise RuntimeError("Test cancellation did not arrive")
                        # Even a late completed result must be discarded after source change.
                        output.write_bytes(b"late result")
                        return {"size_bytes": output.stat().st_size}

                    with patch("forensics_benchmark.reencode_h264_bitrate", side_effect=held_encode):
                        worker = self._make_worker(root)
                        try:
                            worker.save_and_activate_upload(data, video.name, act=4)
                            worker.set_stress_config(codec="h264")
                            self.assertTrue(started.wait(10))
                            old_job = worker._h264_encoder._job
                            old_upload = Path(worker._uploads.active_clip["path"])
                            output_dir = old_job.output_path.parent
                            # Configuration returns while the background encoder is blocked.
                            self.assertEqual(worker.state()["stress_config"]["encode_status"], "encoding")
                            if action == "source":
                                state = worker.set_source({"mode": "live_stress", "camera_source": "browser"})
                                self.assertEqual(state["stress_config"]["codec"], "jpeg")
                            elif action == "replacement":
                                worker.save_and_activate_upload(data, "replacement.avi", act=4)
                                self.assertFalse(old_upload.exists())
                            elif action == "codec":
                                worker.set_stress_config(codec="jpeg")
                            elif action == "bitrate":
                                worker.set_stress_config(preset="250k")
                                self.assertEqual(worker._h264_encoder._job.bitrate_kbps, 250)
                            elif action == "clear":
                                worker.clear_uploaded_video()
                                self.assertFalse(old_upload.exists())
                            elif action == "restart":
                                self.assertEqual(worker.restart()["stress_config"]["codec"], "jpeg")
                            else:
                                worker.stop()
                            self.assertTrue(old_job.cancel.is_set())
                            self.assertFalse(old_job.thread.is_alive())
                            self.assertFalse(output_dir.exists())
                        finally:
                            worker.stop()
                        self.assertTrue(all(not output.parent.exists() for output in outputs))

    def test_partial_encode_failure_is_reported_and_jpeg_recovers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = self._make_video(root, frame_count=90)
            output_dirs = []

            def failing_encode(source, output, **kwargs):
                output = Path(output)
                output_dirs.append(output.parent)
                output.write_bytes(b"partial MP4")
                raise RuntimeError("Encoder unavailable for this test")

            with patch("forensics_benchmark.reencode_h264_bitrate", side_effect=failing_encode), patch(
                "ui.capture.create_face_landmarker", return_value=_MockLandmarker()
            ), patch("ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))):
                worker = self._make_worker(root)
                try:
                    worker.save_and_activate_upload(video.read_bytes(), video.name, act=4)
                    worker._apply_pending()
                    worker.set_stress_config(codec="h264")
                    job = worker._h264_encoder._job
                    self.assertTrue(job.done.wait(10))
                    job.thread.join(timeout=5)
                    self.assertTrue(worker._process_uploaded_stress())
                    state = worker.state()
                    self.assertEqual(state["stress_config"]["encode_status"], "error")
                    self.assertIn("Encoder unavailable", state["stress_config"]["encode_error"])
                    self.assertIsNone(state["live_stress"]["stressed_bpm"])
                    self.assertEqual(state["session_log"]["act4_sweep"], {})
                    self.assertTrue(all(not path.exists() for path in output_dirs))
                    worker.set_stress_config(codec="jpeg")
                    self.assertTrue(worker._process_uploaded_stress())
                    self.assertIsNotNone(worker.state()["live_stress"]["psnr_db"])
                finally:
                    worker.stop()

    def test_stress_api_codec_validation_keeps_camera_jpeg_and_reports_encode_status(self):
        from ui.app import create_app
        import threading

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = self._make_video(root, frame_count=90)
            started = threading.Event()

            def held_encode(source, output, *, cancel_event, **kwargs):
                started.set()
                if not cancel_event.wait(10):
                    raise RuntimeError("Missing cancellation")
                raise InterruptedError("cancelled")

            worker = self._make_worker(root)
            with patch("forensics_benchmark.reencode_h264_bitrate", side_effect=held_encode), patch(
                "ui.capture.create_face_landmarker", return_value=_MockLandmarker()
            ), patch("ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))):
                with TestClient(create_app(worker.manifest, worker)) as client:
                    self.assertEqual(client.post("/api/stress-config", json={"codec": "invalid"}).status_code, 422)
                    self.assertEqual(client.post("/api/stress-config", json={"codec": "h264"}).status_code, 422)
                    self.assertEqual(worker.state()["stress_config"]["codec"], "jpeg")
                    uploaded = client.post("/api/upload", params={"filename": video.name, "act": 4}, content=video.read_bytes())
                    self.assertEqual(uploaded.status_code, 200)
                    response = client.post("/api/stress-config", json={"codec": "h264", "preset": "1000k"})
                    self.assertEqual(response.status_code, 200)
                    config = response.json()["stress_config"]
                    self.assertEqual(config["target_bitrate_kbps"], 1000)
                    self.assertEqual(config["encode_status"], "encoding")
                    self.assertIsNone(config["file_bitrate_kbps"])
                    self.assertTrue(started.wait(10))
                    invalid = client.post("/api/stress-config", json={"input_mode": "injected", "preset": "250k"})
                    self.assertEqual(invalid.status_code, 422)
                    self.assertEqual(worker.state()["stress_config"]["preset"], "1000k")
                    report = client.get("/api/session-report").json()
                    self.assertEqual(report["stress_config"]["codec"], "h264")
                    client.post("/api/source", json={"mode": "live_stress", "camera_source": "browser"})
                    self.assertEqual(worker.state()["stress_config"]["codec"], "jpeg")
                    self.assertEqual(worker.target_fps, 24)

    def test_ffmpeg_cancellation_kills_process_and_removes_partial_output(self):
        from forensics_benchmark import reencode_h264_bitrate
        import imageio_ffmpeg
        import threading

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video = self._make_video(root, frame_count=5)
            output = root / "cancelled.mp4"
            cancelled = threading.Event()

            class BlockedProcess:
                killed = False

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def communicate(self, timeout=None):
                    if timeout is not None:
                        output.write_bytes(b"partial H.264")
                        cancelled.set()
                        raise subprocess.TimeoutExpired("ffmpeg", timeout)
                    return "", "cancelled"

                def kill(self):
                    self.killed = True

            process = BlockedProcess()
            with patch("forensics_benchmark.imageio_ffmpeg.get_ffmpeg_exe", return_value=ffmpeg_exe), patch(
                "forensics_benchmark.subprocess.Popen", return_value=process
            ):
                with self.assertRaises(InterruptedError):
                    reencode_h264_bitrate(video, output, 500, cancel_event=cancelled)
            self.assertTrue(process.killed)
            self.assertFalse(output.exists())


class TestPreviewWorkerAndFastAPIWebSocket(unittest.TestCase):
    """Tests for PreviewWorker browser ingestion, live attack mode, and FastAPI WebSocket API."""

    def _make_manifest(self, tmpdir: str):
        from ui.manifest import DemoManifest

        return DemoManifest.load(
            assets_dir=Path(tmpdir) / "demo_assets",
            model_path=Path(tmpdir) / "face_landmarker.task",
        )

    def test_browser_frame_ingestion_initializes_landmarker_and_publishes_state(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=320, height=180, target_fps=20)
                worker.set_source({"mode": "camera", "camera_source": "browser", "title": "Laptop camera"})
                jpeg_bytes = _encode_bgr_jpeg(_make_synthetic_face_frame(320, 240))
                state = worker.ingest_browser_frame(jpeg_bytes, timestamp_sec=0.1)

                self.assertEqual(mock_lm.calls, 1)
                self.assertEqual(state["mode"], "camera")
                self.assertEqual(state["camera_source"], "browser")
                self.assertTrue(state["camera_started"])
                self.assertTrue(state["face"])
                self.assertIsNotNone(state["detector_features"])

                jpeg_out, snap_state, seq = worker.snapshot()
                self.assertIsNotNone(jpeg_out)
                self.assertGreater(seq, 0)
                self.assertEqual(snap_state["camera_source"], "browser")
                worker.stop()
                self.assertTrue(mock_lm.closed)

    def test_live_attack_mode_produces_side_by_side_frame_and_psnr(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=640, height=360, target_fps=20)
                worker.set_attack_config(variant="c", target_bpm=112.0, amplitude=0.8, visual_boost=1.0)
                worker.set_source({"mode": "live_attack", "camera_source": "browser", "variant": "c"})
                jpeg_bytes = _encode_bgr_jpeg(_make_synthetic_face_frame(320, 240))
                state = worker.ingest_browser_frame(jpeg_bytes, timestamp_sec=0.25)

                self.assertEqual(state["mode"], "live_attack")
                self.assertEqual(state["attack_config"]["variant"], "c")
                self.assertAlmostEqual(state["attack_config"]["target_bpm"], 112.0)
                self.assertIsNotNone(state["live_attack"]["psnr_db"])
                self.assertGreater(state["live_attack"]["psnr_db"], 42.0)

                jpeg_out, _, _ = worker.snapshot()
                assert jpeg_out is not None
                decoded = cv2.imdecode(np.frombuffer(jpeg_out, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(decoded.shape[:2], (360, 640))
                worker.stop()

    def test_fastapi_endpoints_and_websocket_camera_stream(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=320, height=180, target_fps=20)
                app = create_app(manifest=manifest, worker=worker)
                with TestClient(app) as client:
                    health = client.get("/api/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertTrue(health.json()["ok"])

                    # Act 3 live_attack works even with zero prepared clips
                    src_resp = client.post("/api/source", json={"mode": "live_attack", "variant": "b"})
                    self.assertEqual(src_resp.status_code, 200)
                    self.assertEqual(src_resp.json()["mode"], "live_attack")

                    cfg_resp = client.post(
                        "/api/attack-config",
                        json={"variant": "a", "target_bpm": 104.0, "amplitude": 0.8, "visual_boost": 1.0},
                    )
                    self.assertEqual(cfg_resp.status_code, 200)
                    self.assertEqual(cfg_resp.json()["attack_config"]["variant"], "a")
                    self.assertAlmostEqual(cfg_resp.json()["attack_config"]["target_bpm"], 104.0)

                    # WebSocket binary JPEG frame ingestion returns immediate JSON telemetry
                    jpeg_bytes = _encode_bgr_jpeg(_make_synthetic_face_frame(320, 240))
                    with client.websocket_connect("/ws/camera") as ws:
                        ws.send_bytes(jpeg_bytes)
                        payload = ws.receive_json()
                        self.assertEqual(payload["camera_source"], "browser")
                        self.assertTrue(payload["camera_started"])
                        self.assertTrue(payload["face"])
                        self.assertIn("live_attack", payload)
                        self.assertIsNotNone(payload["live_attack"]["psnr_db"])

                    stop_resp = client.post("/api/camera/stop")
                    self.assertEqual(stop_resp.status_code, 200)
                    self.assertFalse(stop_resp.json()["camera_started"])

    def test_modulation_api_resets_measurements_validates_and_restores_default(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            with patch("ui.capture.create_face_landmarker", return_value=_MockLandmarker()), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                with TestClient(create_app(manifest=manifest, worker=worker)) as client:
                    client.post("/api/source", json={"mode": "live_attack", "camera_source": "browser"})
                    self.assertEqual(worker.state()["attack_config"]["modulation_mode"], "additive")
                    jpeg = _encode_bgr_jpeg(_make_synthetic_face_frame(160, 120))
                    worker.ingest_browser_frame(jpeg, .1)
                    self.assertGreater(len(worker._tracker_attacked._buffer), 0)
                    previous_gen = worker._source_gen
                    response = client.post("/api/attack-config", json={"modulation_mode": "multiplicative"})
                    self.assertEqual(response.status_code, 200)
                    self.assertGreater(worker._source_gen, previous_gen)
                    self.assertEqual(response.json()["attack_config"]["modulation_mode"], "multiplicative")
                    self.assertIsNone(response.json()["live_attack"]["psnr_db"])
                    self.assertIsNone(response.json()["session_log"]["act3"])
                    for analyzer in (worker._tracker_camera, worker._tracker_attacked, worker._live_detector, worker._live_detector_attacked):
                        self.assertEqual(len(analyzer._buffer), 0)
                    with client.websocket_connect("/ws/camera") as ws:
                        ws.send_bytes(jpeg)
                        state = ws.receive_json()
                        self.assertEqual(state["live_attack"]["modulation_mode"], "multiplicative")
                        self.assertIsNotNone(state["live_attack"]["psnr_db"])
                    legacy = client.post("/api/attack-config", json={"variant": "c"})
                    self.assertEqual(legacy.json()["attack_config"]["modulation_mode"], "multiplicative")
                    self.assertEqual(client.post("/api/attack-config", json={"modulation_mode": "invalid"}).status_code, 422)
                    client.post("/api/source", json={"mode": "live_stress", "camera_source": "browser"})
                    client.post("/api/stress-config", json={"input_mode": "injected"})
                    worker.ingest_browser_frame(jpeg, .2)
                    self.assertGreater(len(worker._tracker_camera._buffer), 0)
                    client.post("/api/attack-config", json={"modulation_mode": "additive"})
                    self.assertEqual(len(worker._tracker_camera._buffer), 0)
                    self.assertEqual(len(worker._tracker_attacked._buffer), 0)
                    client.post("/api/attack-config", json={"modulation_mode": "multiplicative"})
                    reset = client.post("/api/restart").json()["state"]
                    self.assertEqual(reset["attack_config"]["modulation_mode"], "additive")

    def test_detector_config_and_view_mode_invariance_over_websocket(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=320, height=180, target_fps=20)
                app = create_app(manifest=manifest, worker=worker)
                with TestClient(app) as client:
                    # Act 2 Simulate Deepfake toggle
                    det_resp = client.post("/api/detector-config", json={"simulate_deepfake": True})
                    self.assertEqual(det_resp.status_code, 200)
                    self.assertTrue(det_resp.json()["simulate_deepfake"])

                    # Act 3 defaults to simulated_fake + split + amplitude 1.8
                    src_resp = client.post("/api/source", json={"mode": "live_attack", "variant": "b"})
                    self.assertEqual(src_resp.status_code, 200)
                    self.assertEqual(src_resp.json()["attack_config"]["left_mode"], "simulated_fake")
                    self.assertEqual(src_resp.json()["attack_config"]["view_mode"], "split")

                    # Ingest frames across split -> delta -> boost without resetting PSNR or buffers
                    frame_jpg = _encode_bgr_jpeg(_make_synthetic_face_frame(320, 240))
                    with client.websocket_connect("/ws/camera") as ws:
                        ws.send_bytes(frame_jpg)
                        st_split = ws.receive_json()
                        self.assertIn("signal_quality", st_split)
                        self.assertIn("spectrum", st_split)
                        self.assertIn("left_spectrum", st_split)
                        self.assertIn("right_spectrum", st_split)
                        psnr_split = st_split["live_attack"]["psnr_db"]
                        self.assertIsNotNone(psnr_split)

                        cfg_delta = client.post("/api/attack-config", json={"view_mode": "delta"})
                        self.assertEqual(cfg_delta.status_code, 200)
                        ws.send_bytes(frame_jpg)
                        st_delta = ws.receive_json()
                        self.assertEqual(st_delta["attack_config"]["view_mode"], "delta")

                        cfg_boost = client.post("/api/attack-config", json={"view_mode": "boost"})
                        self.assertEqual(cfg_boost.status_code, 200)
                        ws.send_bytes(frame_jpg)
                        st_boost = ws.receive_json()
                        self.assertEqual(st_boost["attack_config"]["view_mode"], "boost")
                        # Display-only boost must NOT crash PSNR by ~18 dB
                        self.assertGreater(st_boost["live_attack"]["psnr_db"], 38.0)

    def test_upload_endpoint_validates_rejects_bad_files_and_runs_live_clip_and_attack(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            # Write a valid 4.5s synthetic MJPG .avi video clip
            clip_path = Path(tmpdir) / "short_sample.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(clip_path), fourcc, 15.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                base_frame = _make_synthetic_face_frame(160, 120)
                for _ in range(68):  # ~4.53 s at 15 fps
                    writer.write(base_frame)
            finally:
                writer.release()
            clip_bytes = clip_path.read_bytes()

            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=320, height=180, target_fps=30)
                app = create_app(manifest=manifest, worker=worker)
                with TestClient(app) as client:
                    # Reject unsupported extension
                    bad_ext = client.post(
                        "/api/upload?filename=notes.txt",
                        content=b"hello",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(bad_ext.status_code, 415)

                    # Reject corrupt video bytes
                    bad_vid = client.post(
                        "/api/upload?filename=corrupt.mp4",
                        content=b"not a real video file",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(bad_vid.status_code, 422)

                    # Accept valid short clip in Act 2
                    ok_resp = client.post(
                        "/api/upload?filename=short_sample.avi&act=2",
                        content=clip_bytes,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(ok_resp.status_code, 200)
                    body = ok_resp.json()
                    self.assertEqual(body["mode"], "uploaded_clip")
                    self.assertEqual(body["uploaded_clip"]["name"], "short_sample.avi")

                    # Sticky persistence across Act 3 switch -> uploaded_attack
                    act3_resp = client.post("/api/act", json={"act": 3})
                    self.assertEqual(act3_resp.status_code, 200)
                    self.assertEqual(act3_resp.json()["state"]["mode"], "uploaded_attack")

                    # Clear uploaded clip cleanly
                    clr_resp = client.post("/api/upload/clear")
                    self.assertEqual(clr_resp.status_code, 200)
                    self.assertIsNone(clr_resp.json()["uploaded_clip"])

    def test_render_delta_heatmap_validates_shape_and_boosts_subtle_amplitude(self):
        from ui.annotate import DARK, render_delta_heatmap

        left = np.full((64, 64, 3), 120, dtype=np.uint8)
        right = left.copy()
        # Single-LSB (+1 green) mirrors Paper 0.8 amplitude modulation
        right[16:48, 16:48, 1] = 121

        heatmap = render_delta_heatmap(left, right, gain=25.0)
        untouched = heatmap[4, 4]
        self.assertTrue(np.array_equal(untouched, np.asarray(DARK, dtype=np.uint8)))
        self.assertGreaterEqual(int(heatmap[32, 32, 1]), 50)

        with self.assertRaises(ValueError):
            render_delta_heatmap(left, np.zeros((32, 32, 3), dtype=np.uint8))

    def test_signal_quality_overexposure_fair_tier_and_partial_rois(self):
        from ui.live_analysis import evaluate_signal_quality

        lm = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        overexposed = {
            "forehead": np.array([248.0, 246.0, 245.0]),
            "left_cheek": np.array([245.0, 245.0, 244.0]),
            "right_cheek": np.array([247.0, 244.0, 243.0]),
        }
        q_over = evaluate_signal_quality(lm, lm, overexposed)
        self.assertEqual(q_over["level"], "low")
        self.assertIn("overexposed", (q_over["reason"] or "").lower())

        partial = {
            "forehead": np.array([150.0, 122.0, 108.0]),
            "left_cheek": np.array([np.nan, np.nan, np.nan]),
            "right_cheek": np.array([np.nan, np.nan, np.nan]),
        }
        q_partial = evaluate_signal_quality(lm, lm, partial)
        self.assertEqual(q_partial["level"], "low")

        # Moderate motion (between 0.014 and 0.028) produces fair tier
        lm_moved = lm.copy()
        lm_moved[:, 0] += 0.020
        well_lit = {
            "forehead": np.array([150.0, 122.0, 108.0]),
            "left_cheek": np.array([151.0, 121.0, 107.0]),
            "right_cheek": np.array([149.0, 123.0, 109.0]),
        }
        q_fair = evaluate_signal_quality(lm_moved, lm, well_lit)
        self.assertEqual(q_fair["level"], "fair")

    def test_concurrent_config_updates_during_frame_processing_never_raise(self):
        import threading
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                worker.set_source({"mode": "live_attack", "camera_source": "browser", "variant": "b"})
                frame_jpg = _encode_bgr_jpeg(_make_synthetic_face_frame(160, 120))
                errors: list[BaseException] = []
                stop = threading.Event()

                def hammer_configs():
                    i = 0
                    try:
                        while not stop.is_set():
                            worker.set_detector_config(simulate_deepfake=(i % 2 == 0))
                            worker.set_attack_config(
                                variant=("a", "b", "c")[i % 3],
                                target_bpm=95.0 + (i % 20),
                                amplitude=(0.8, 1.8, 3.5)[i % 3],
                                left_mode=("simulated_fake", "original")[i % 2],
                                view_mode=("split", "delta", "boost")[i % 3],
                            )
                            worker.set_method("chrom" if i % 2 else "pos")
                            i += 1
                    except BaseException as exc:  # pragma: no cover
                        errors.append(exc)

                t = threading.Thread(target=hammer_configs, daemon=True)
                t.start()
                try:
                    for idx in range(40):
                        worker.ingest_browser_frame(frame_jpg, timestamp_sec=idx / 20.0)
                finally:
                    stop.set()
                    t.join(timeout=2.0)
                    worker.stop()

                self.assertEqual(errors, [])

    def test_camera_frame_finishing_after_stop_cannot_repopulate_state_or_buffers(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            frame_jpg = _encode_bgr_jpeg(_make_synthetic_face_frame(160, 120))
            for mode in ("camera", "live_attack", "live_stress"):
                with self.subTest(mode=mode), patch(
                    "ui.capture.create_face_landmarker", return_value=_MockLandmarker()
                ), patch("ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))):
                    worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                    try:
                        worker.set_source({"mode": mode, "camera_source": "browser"})
                        detect = worker._detect
                        old_gen = worker._source_gen

                        def stop_after_detection(frame, previous):
                            result = detect(frame, previous)
                            # Model a stop arriving while detection runs outside the analysis lock.
                            worker.stop_camera()
                            return result

                        with patch.object(worker, "_detect", side_effect=stop_after_detection):
                            state = worker.ingest_browser_frame(frame_jpg, timestamp_sec=0.1)

                        self.assertGreater(worker._source_gen, old_gen)
                        self.assertEqual(state["mode"], "idle")
                        self.assertFalse(state["camera_started"])
                        self.assertIsNone(worker._prev_camera)
                        for analyzer in (worker._tracker_camera, worker._tracker_attacked,
                                         worker._live_detector, worker._live_detector_attacked):
                            self.assertEqual(len(analyzer._buffer), 0)
                        jpeg, _, sequence = worker.snapshot()
                        self.assertIsNone(jpeg)
                        self.assertEqual(sequence, 0)
                    finally:
                        worker.stop()

    def test_clip_frame_finishing_after_source_switch_cannot_publish_or_update_buffers(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            clip_path = Path(tmpdir) / "pipeline_switch.avi"
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
            try:
                frame = _make_synthetic_face_frame(160, 120)
                for _ in range(30):
                    writer.write(frame)
            finally:
                writer.release()

            modes = {
                "uploaded_clip": "_process_single",
                "uploaded_attack": "_process_uploaded_attack",
                "uploaded_stress": "_process_uploaded_stress",
                "compare": "_process_compare",
            }
            for mode, method in modes.items():
                with self.subTest(mode=mode), patch(
                    "ui.capture.create_face_landmarker", return_value=_MockLandmarker()
                ), patch("ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))):
                    worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                    try:
                        worker.set_source({
                            "mode": mode, "path": str(clip_path), "duration_sec": 2.0,
                            "left_path": str(clip_path), "right_path": str(clip_path),
                        })
                        worker._apply_pending()
                        captures = (worker._cap_left, worker._cap_right)
                        trackers = (worker._tracker_left, worker._tracker_right,
                                    worker._clip_detector_left, worker._clip_detector_right)
                        detect = worker._detect
                        old_gen = worker._source_gen

                        def switch_after_detection(frame, previous):
                            result = detect(frame, previous)
                            worker.set_source({"mode": "camera", "camera_source": "browser"})
                            return result

                        with patch.object(worker, "_detect", side_effect=switch_after_detection):
                            self.assertTrue(getattr(worker, method)())

                        self.assertGreater(worker._source_gen, old_gen)
                        self.assertEqual(worker.state()["mode"], "camera")
                        self.assertIsNone(worker._cap_left)
                        self.assertIsNone(worker._cap_right)
                        for capture in captures:
                            if capture is not None:
                                self.assertFalse(capture.isOpened())
                        for analyzer in trackers:
                            if analyzer is not None:
                                self.assertEqual(len(analyzer._buffer), 0)
                        self.assertEqual(worker._clip_held, {})
                        jpeg, _, sequence = worker.snapshot()
                        self.assertIsNone(jpeg)
                        self.assertEqual(sequence, 0)
                    finally:
                        worker.stop()

    def test_switching_from_uploaded_clip_to_browser_camera_closes_capture_and_skips_contention(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            clip_path = Path(tmpdir) / "switch_test.avi"
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
            try:
                base_frame = _make_synthetic_face_frame(160, 120)
                for _ in range(30):
                    writer.write(base_frame)
            finally:
                writer.release()

            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                try:
                    worker.save_and_activate_upload(clip_path.read_bytes(), "switch_test.avi", act=1)
                    worker._apply_pending()
                    self.assertIsNotNone(worker._cap_left)

                    # While uploaded_clip is active, stray browser camera frames must NOT call _detect()
                    with patch.object(worker, "_detect", wraps=worker._detect) as spy_detect:
                        st = worker.ingest_browser_frame(_encode_bgr_jpeg(base_frame), timestamp_sec=0.1)
                        self.assertEqual(spy_detect.call_count, 0)
                        self.assertEqual(st["mode"], "uploaded_clip")

                    # Switching to browser camera must release the open VideoCapture immediately
                    old_gen = worker._source_gen
                    worker.set_source({"mode": "camera", "camera_source": "browser"})
                    self.assertIsNone(worker._cap_left)
                    self.assertIsNone(worker._cap_right)

                    # Stale-generation publish must NOT overwrite the newer camera state
                    worker._publish(base_frame, {"mode": "uploaded_clip", "status": "ready"}, expected_gen=old_gen)
                    self.assertEqual(worker.state()["mode"], "camera")
                finally:
                    worker.stop()

    def test_upload_exact_4s_clip_reaches_ready_holds_eof_and_cleans_tempdir_on_stop(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            # Exact 4.0s clip: 100 frames @ 25 fps with 78 BPM pulsing skin face
            clip_path = Path(tmpdir) / "exact4s.avi"
            fps = 25.0
            n_frames = 100
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
            try:
                base = _make_synthetic_face_frame(160, 120).astype(np.float32)
                for idx in range(n_frames):
                    pulse = 2.5 * np.sin(2.0 * np.pi * (78.0 / 60.0) * (idx / fps))
                    frame = base.copy()
                    frame[:, :, 1] = np.clip(frame[:, :, 1] + pulse, 0, 255)
                    writer.write(frame.astype(np.uint8))
            finally:
                writer.release()
            clip_bytes = clip_path.read_bytes()

            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=25)
                app = create_app(manifest=manifest, worker=worker)
                with TestClient(app) as client:
                    # Empty body rejected (400)
                    empty_resp = client.post(
                        "/api/upload?filename=empty.mp4",
                        content=b"",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    self.assertEqual(empty_resp.status_code, 400)

                    # Oversized Content-Length rejected (413)
                    big_resp = client.post(
                        "/api/upload?filename=huge.mp4",
                        content=b"x",
                        headers={"Content-Type": "application/octet-stream", "Content-Length": str(600 * 1024 * 1024)},
                    )
                    self.assertEqual(big_resp.status_code, 413)

                # Exercise deterministic playback directly on a fresh non-threaded worker
                worker2 = PreviewWorker(manifest, width=160, height=120, target_fps=25)
                try:
                    worker2.save_and_activate_upload(clip_bytes, "exact4s.avi", act=1)
                    tempdir_path = Path(worker2._upload_tempdir.name)
                    self.assertTrue(tempdir_path.exists())
                    worker2._apply_pending()

                    reached_ready = False
                    # Run slightly past 1 loop (110 frames) so exact 4.0s clip finishes buffering & loops
                    for _ in range(110):
                        if not worker2._process_single():
                            worker2._loop_clip()
                            worker2._process_single()
                        st = worker2.state()
                        if st["status"] == "ready" and st["bpm"] is not None:
                            reached_ready = True
                    self.assertTrue(reached_ready, f"4.0s clip never reached ready: {worker2.state()['status']}")
                    self.assertLessEqual(worker2.state()["min_buffer_sec"], 4.0)

                    # Explicit EOF loop must keep status == "ready" and held bpm on loop 2 frame 1
                    worker2._loop_clip()
                    worker2._process_single()
                    held = worker2.state()
                    self.assertEqual(held["status"], "ready")
                    self.assertIsNotNone(held["bpm"])

                    # Switch to Act 3 uploaded_attack and verify EOF loop holds ready status too
                    worker2.set_act(3)
                    worker2._apply_pending()
                    for _ in range(110):
                        if not worker2._process_uploaded_attack():
                            worker2._loop_clip()
                            worker2._process_uploaded_attack()
                    worker2._loop_clip()
                    worker2._process_uploaded_attack()
                    atk_held = worker2.state()
                    self.assertEqual(atk_held["mode"], "uploaded_attack")
                    self.assertEqual(atk_held["status"], "ready")
                    self.assertIsNotNone(atk_held["left_bpm"])
                finally:
                    worker2.stop()
                self.assertFalse(tempdir_path.exists())

    def test_view_mode_invariance_and_simulate_deepfake_e2e_in_worker(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                try:
                    base = _make_synthetic_face_frame(160, 120).astype(np.float32)
                    fps = 20.0
                    worker.set_source({"mode": "camera", "camera_source": "browser"})

                    # Warm up >= 6.5s of clean pulsing face -> REAL
                    st_real = None
                    for i in range(145):
                        t = i / fps
                        pulse = 2.4 * np.sin(2.0 * np.pi * (76.0 / 60.0) * t)
                        f = base.copy()
                        f[:, :, 1] = np.clip(f[:, :, 1] + pulse, 0, 255)
                        st_real = worker.ingest_browser_frame(_encode_bgr_jpeg(f.astype(np.uint8)), timestamp_sec=t)
                    self.assertIsNotNone(st_real)
                    self.assertEqual(st_real["detector_verdict"], "REAL")

                    # Toggle simulate_deepfake -> resets buffer then scores FAKE after warmup
                    worker.set_detector_config(simulate_deepfake=True)
                    st_after_toggle = worker.ingest_browser_frame(_encode_bgr_jpeg(base.astype(np.uint8)), timestamp_sec=146 / fps)
                    self.assertEqual(st_after_toggle["detector_features"]["status"], "buffering")

                    st_fake = None
                    for i in range(147, 300):
                        t = i / fps
                        pulse = 2.4 * np.sin(2.0 * np.pi * (76.0 / 60.0) * t)
                        f = base.copy()
                        f[:, :, 1] = np.clip(f[:, :, 1] + pulse, 0, 255)
                        st_fake = worker.ingest_browser_frame(_encode_bgr_jpeg(f.astype(np.uint8)), timestamp_sec=t)
                    self.assertIsNotNone(st_fake)
                    self.assertEqual(st_fake["detector_verdict"], "FAKE")

                    # Act 3 live_attack: warm up >= 6.5s, then verify split -> delta -> boost preserves buffer & PSNR
                    worker.set_source({"mode": "live_attack", "camera_source": "browser", "variant": "b"})
                    for i in range(145):
                        t = (400 + i) / fps
                        f = base.copy()
                        f[:, :, 1] = np.clip(f[:, :, 1] + 2.0 * np.sin(2.0 * np.pi * 1.2 * t), 0, 255)
                        worker.ingest_browser_frame(_encode_bgr_jpeg(f.astype(np.uint8)), timestamp_sec=t)

                    buf_before = worker.state()["buffer_sec"]
                    self.assertGreaterEqual(buf_before, 6.0)

                    # Deterministic check: identical frame across split / delta / boost keeps buffer non-reset & PSNR > 40 dB
                    worker.set_attack_config(view_mode="split")
                    st_split = worker.ingest_browser_frame(_encode_bgr_jpeg(base.astype(np.uint8)), timestamp_sec=550 / fps)
                    worker.set_attack_config(view_mode="delta")
                    st_delta = worker.ingest_browser_frame(_encode_bgr_jpeg(base.astype(np.uint8)), timestamp_sec=551 / fps)
                    worker.set_attack_config(view_mode="boost")
                    st_boost = worker.ingest_browser_frame(_encode_bgr_jpeg(base.astype(np.uint8)), timestamp_sec=552 / fps)

                    self.assertGreaterEqual(st_delta["buffer_sec"], st_split["buffer_sec"])
                    self.assertGreaterEqual(st_boost["buffer_sec"], st_delta["buffer_sec"])
                    self.assertEqual(st_split["live_attack"]["attacked_detector"]["status"], "ready")
                    self.assertEqual(st_boost["live_attack"]["attacked_detector"]["status"], "ready")
                    self.assertGreater(st_boost["live_attack"]["psnr_db"], 40.0)
                finally:
                    worker.stop()

    def test_apply_compression_stress_degrades_monotonically_and_validates_inputs(self):
        from ui.live_analysis import STRESS_PRESETS, apply_compression_stress

        # Structured spatial-gradient + edge face-like frame (realistic video frequency content)
        yy, xx = np.mgrid[0:240, 0:320]
        frame = _make_synthetic_face_frame(320, 240).astype(np.float32)
        frame[:, :, 0] += 28.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
        frame[:, :, 1] += 24.0 * np.sin((xx + yy) / 7.5)
        frame[:, :, 2] += 22.0 * np.cos(xx / 6.0)
        cv2.circle(frame, (120, 95), 14, (40, 45, 55), -1)
        cv2.circle(frame, (200, 95), 14, (40, 45, 55), -1)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        clean_out, clean_psnr = apply_compression_stress(frame, "clean")
        self.assertTrue(np.array_equal(clean_out, frame))
        self.assertIsNone(clean_psnr)

        psnrs = []
        for key in ("2000k", "1000k", "500k", "250k"):
            self.assertIn(key, STRESS_PRESETS)
            out, psnr = apply_compression_stress(frame, key)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertIsNotNone(psnr)
            psnrs.append(psnr)

        # Higher compression must yield strictly lower PSNR
        self.assertGreater(psnrs[0], psnrs[1])
        self.assertGreater(psnrs[1], psnrs[2])
        self.assertGreater(psnrs[2], psnrs[3])
        self.assertLess(psnrs[-1], 34.0)

        with self.assertRaises(ValueError):
            apply_compression_stress(frame, "invalid_preset")
        with self.assertRaises(ValueError):
            apply_compression_stress(np.zeros((32, 32), dtype=np.uint8), "500k")

    def test_act4_live_stress_mode_api_and_session_scorecard(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                app = create_app(manifest=manifest, worker=worker)
                with TestClient(app) as client:
                    # Validate /api/stress-config updates and rejects invalid values
                    bad = client.post("/api/stress-config", json={"preset": "9999k"})
                    self.assertEqual(bad.status_code, 422)

                    cfg = client.post(
                        "/api/stress-config",
                        json={"preset": "250k", "input_mode": "raw", "window_sec": 6.0},
                    )
                    self.assertEqual(cfg.status_code, 200)
                    scfg = cfg.json()["stress_config"]
                    self.assertEqual(scfg["preset"], "250k")
                    self.assertEqual(scfg["input_mode"], "raw")
                    self.assertEqual(scfg["window_sec"], 6.0)

                    # Start live camera in Act 1 -> warm up briefly, then switch to Act 4 -> live_stress
                    src = client.post("/api/source", json={"mode": "live_stress", "camera_source": "browser"})
                    self.assertEqual(src.status_code, 200)
                    self.assertEqual(src.json()["mode"], "live_stress")

                    # Feed structured pulsing frames >= 6.5s over worker directly so detectors reach ready
                    yy, xx = np.mgrid[0:120, 0:160]
                    base = _make_synthetic_face_frame(160, 120).astype(np.float32)
                    base[:, :, 0] += 14.0 * np.sin(xx / 10.0)
                    base[:, :, 2] += 12.0 * np.cos(yy / 10.0)
                    st = None
                    for i in range(145):
                        t = i / 20.0
                        f = base.copy()
                        f[:, :, 1] = np.clip(f[:, :, 1] + 2.5 * np.sin(2.0 * np.pi * (78.0 / 60.0) * t), 0, 255)
                        st = worker.ingest_browser_frame(_encode_bgr_jpeg(f.astype(np.uint8)), timestamp_sec=t)

                    self.assertIsNotNone(st)
                    self.assertEqual(st["mode"], "live_stress")
                    self.assertIn("live_stress", st)
                    ls = st["live_stress"]
                    self.assertEqual(ls["preset"], "250k")
                    self.assertIsNotNone(ls["psnr_db"])
                    self.assertIsNotNone(ls["clean_bpm"])
                    self.assertIn("250k", st["session_log"]["act4_sweep"])

                    # Session report endpoint exports live session + published metrics
                    rep = client.get("/api/session-report")
                    self.assertEqual(rep.status_code, 200)
                    rep_json = rep.json()
                    self.assertIn("session_log", rep_json)
                    self.assertIn("250k", rep_json["session_log"]["act4_sweep"])

                    # Switch to injected input mode and verify config updates cleanly
                    inj_cfg = client.post(
                        "/api/stress-config",
                        json={"preset": "500k", "input_mode": "injected", "window_sec": 10.0},
                    )
                    self.assertEqual(inj_cfg.status_code, 200)
                    self.assertEqual(inj_cfg.json()["stress_config"]["input_mode"], "injected")
                    st_inj = worker.ingest_browser_frame(
                        _encode_bgr_jpeg(base.astype(np.uint8)), timestamp_sec=200 / 20.0
                    )
                    self.assertEqual(st_inj["live_stress"]["input_mode"], "injected")

                    # Clear session log works cleanly
                    clr = client.post("/api/session-log/clear")
                    self.assertEqual(clr.status_code, 200)
                    self.assertEqual(clr.json()["session_log"]["act4_sweep"], {})

    def test_whole_ui_lifecycle_fixes_stop_race_sim_leak_and_act4_cleanup(self):
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                try:
                    frame_jpg = _encode_bgr_jpeg(_make_synthetic_face_frame(160, 120))

                    # 1) Leaving Act 2 with simulate_deepfake=True must clear it when returning to Act 1
                    worker.set_act(2)
                    worker.set_source({"mode": "camera", "camera_source": "browser"})
                    worker.set_detector_config(simulate_deepfake=True)
                    self.assertTrue(worker.state()["simulate_deepfake"])
                    worker.set_act(1)
                    self.assertFalse(worker.state()["simulate_deepfake"])

                    # 2) Switching from OpenCV camera to browser camera must release _cap_camera
                    fake_cap = SimpleNamespace(released=False, release=lambda: setattr(fake_cap, "released", True))
                    worker._cap_camera = fake_cap
                    worker.set_source({"mode": "camera", "camera_source": "browser"})
                    self.assertTrue(fake_cap.released)
                    self.assertIsNone(worker._cap_camera)

                    # 3) Entering Act 4 without camera/upload must stop prior clip source instead of leaving it running
                    clip_path = Path(tmpdir) / "bg_clip.avi"
                    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
                    try:
                        base_frame = _make_synthetic_face_frame(160, 120)
                        for _ in range(20):
                            writer.write(base_frame)
                    finally:
                        writer.release()
                    worker.set_source({"mode": "clip", "path": str(clip_path), "title": "demo"})
                    worker._apply_pending()
                    self.assertIsNotNone(worker._cap_left)
                    worker.set_act(4)
                    self.assertEqual(worker.state()["mode"], "idle")
                    self.assertEqual(worker.state()["active_act"], 4)
                    self.assertIsNone(worker._cap_left)

                    # 4) In-flight browser frame arriving before stop_camera() must NOT resurrect camera
                    worker.set_source({"mode": "camera", "camera_source": "browser"})
                    worker.ingest_browser_frame(frame_jpg, timestamp_sec=0.05)
                    self.assertTrue(worker.state()["camera_started"])
                    # Simulate a frame that arrived slightly before stop_camera() completed
                    with patch("ui.capture.time.monotonic", side_effect=[100.5, 100.0]):
                        worker.stop_camera()
                        st = worker.ingest_browser_frame(frame_jpg, timestamp_sec=0.10)
                        self.assertFalse(st["camera_started"])
                        self.assertEqual(st["mode"], "idle")

                    # 5) Switching stress preset must not log incomplete None entry on frame 1
                    worker.set_source({"mode": "live_stress", "camera_source": "browser"})
                    worker._tracker_camera.current_bpm = 74.0
                    worker._tracker_camera.snr_db = 5.2
                    worker.set_stress_config(preset="250k")
                    worker._record_session_metrics(
                        mode="live_stress",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        clean_bpm=74.0,
                        clean_snr=5.2,
                        clean_det={"status": "ready", "score": 0.2, "verdict": "REAL"},
                        right_bpm=None,
                        right_snr=None,
                        right_det={"status": "buffering"},
                    )
                    self.assertNotIn("250k", worker.state()["session_log"]["act4_sweep"])
                finally:
                    worker.stop()

    def test_decoupled_pulse_window_defaults_and_api(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
            app = create_app(manifest=manifest, worker=worker)
            with TestClient(app) as client:
                # Defaults: 15s pulse tracker (6s warmup) decoupled from 10s M2 detector
                st = client.get("/api/state").json()
                self.assertEqual(st["pulse_window_sec"], 15.0)
                self.assertEqual(st["stress_config"]["window_sec"], 10.0)
                self.assertEqual(worker._tracker_camera.window_sec, 15.0)
                self.assertEqual(worker._tracker_camera.min_seconds, 6.0)
                self.assertEqual(worker._live_detector.window_sec, 10.0)

                # Invalid pulse window is rejected
                bad = client.post("/api/pulse-window", json={"window_sec": 30})
                self.assertEqual(bad.status_code, 422)

                # Changing pulse window updates trackers only, keeping M2 detector at 10s
                resp = client.post("/api/pulse-window", json={"window_sec": 10})
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["pulse_window_sec"], 10.0)
                self.assertEqual(body["stress_config"]["window_sec"], 10.0)
                self.assertEqual(worker._tracker_camera.window_sec, 10.0)
                self.assertEqual(worker._tracker_attacked.window_sec, 10.0)
                self.assertEqual(worker._live_detector.window_sec, 10.0)

                resp6 = client.post("/api/pulse-window", json={"window_sec": 6})
                self.assertEqual(resp6.status_code, 200)
                self.assertEqual(worker._tracker_camera.window_sec, 6.0)
                self.assertEqual(worker._live_detector.window_sec, 10.0)

                # Changing Act 4 stress window keeps Act 1-3 pulse_window_sec untouched,
                # and entering/leaving live_stress applies stress_window_sec vs pulse_window_sec.
                stress = client.post("/api/stress-config", json={"window_sec": 15.0})
                self.assertEqual(stress.status_code, 200)
                self.assertEqual(stress.json()["stress_config"]["window_sec"], 15.0)
                self.assertEqual(stress.json()["pulse_window_sec"], 6.0)
                self.assertEqual(worker._live_detector.window_sec, 15.0)
                self.assertEqual(worker._tracker_camera.window_sec, 6.0)

                # Inside live_stress, tracker uses stress window (15s) and sweeps cleanly
                client.post("/api/source", json={"mode": "live_stress", "camera_source": "browser"})
                self.assertEqual(worker._tracker_camera.window_sec, 15.0)
                client.post("/api/stress-config", json={"window_sec": 10.0})
                self.assertEqual(worker._tracker_camera.window_sec, 10.0)
                self.assertEqual(worker.state()["pulse_window_sec"], 6.0)

                # Returning to Act 1 camera restores Act 1's 6s pulse window
                client.post("/api/source", json={"mode": "camera", "camera_source": "browser"})
                self.assertEqual(worker._tracker_camera.window_sec, 6.0)

                # Restart restores 15s pulse tracker and 10s M2 detector defaults
                rst = client.post("/api/restart")
                self.assertEqual(rst.status_code, 200)
                rst_state = rst.json()["state"]
                self.assertEqual(rst_state["pulse_window_sec"], 15.0)
                self.assertEqual(rst_state["stress_config"]["window_sec"], 10.0)
                self.assertEqual(worker._tracker_camera.window_sec, 15.0)
                self.assertEqual(worker._live_detector.window_sec, 10.0)

    def test_step2_fixes_buffer_isolation_scorecard_spectrum_and_glob(self):
        from ui.capture import PreviewWorker
        from ui.live_analysis import LivePulseInjector, LiveRPPGTracker
        from ui.prepare_demo import _locate_attacked

        # 1) LiveRPPGTracker computes full-window FFT spectrum (resolving >5s peaks cleanly)
        tracker = LiveRPPGTracker(window_sec=15.0, min_seconds=6.0, update_interval_sec=0.5, method="pos")
        fps = 20.0
        st = None
        for idx in range(300):  # 15.0s
            t = idx / fps
            sig = 1.8 * np.sin(2.0 * np.pi * (82.0 / 60.0) * t)
            # Competing weaker peak 8 BPM away (cannot be resolved in 5s/12-BPM tail, resolved in 15s)
            comp = 0.9 * np.sin(2.0 * np.pi * (90.0 / 60.0) * t)
            rgb = np.array([155.0, 128.0, 112.0]) + np.array([0.3, 1.0, 0.3]) * (sig + comp)
            st = tracker.update(t, rgb)
        assert st is not None
        self.assertLessEqual(len(st["pulse_tail"]), 150)
        self.assertIsNotNone(st["spectrum"]["peak_bpm"])
        self.assertAlmostEqual(st["spectrum"]["peak_bpm"], 82.0, delta=2.5)

        # 2) Variant B supports high target_bpm up to 180 BPM without 168 BPM clamping
        inj = LivePulseInjector(variant="b", target_bpm=178.0, amplitude=1.4, seed=5)
        frame = _make_synthetic_face_frame(160, 120)
        landmarks = smooth_landmark_coordinates(build_mock_face_landmarks(), None)
        hi_tracker = LiveRPPGTracker(window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5, method="pos")
        hi_state = None
        for idx in range(160):
            t = idx / 20.0
            atk_bgr, _ = inj.inject_frame(frame, landmarks, timestamp_sec=t)
            rgb = cv2.cvtColor(atk_bgr, cv2.COLOR_BGR2RGB)
            rois = _extract_roi_rgb_means(rgb, landmarks, 160, 120, include_forehead=True, allow_partial=True)
            valid = [v for v in rois.values() if np.all(np.isfinite(v))]
            hi_state = hi_tracker.update(t, np.mean(np.asarray(valid), axis=0))
        assert hi_state is not None
        self.assertGreater(hi_state["bpm"], 170.0)

        # 3) _locate_attacked must NOT match letter 'a' inside video stem onto a _b.mkv file
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inj_dir = root / "injected"
            inj_dir.mkdir()
            (inj_dir / "01_02__talking_b.mkv").write_bytes(b"fake")
            self.assertIsNone(_locate_attacked(inj_dir, "01_02__talking", "a"))
            self.assertIsNotNone(_locate_attacked(inj_dir, "01_02__talking", "b"))

            # 4) Switching Act 3/4 -> Act 1/2 resets live buffers and scorecard protects act1 & raw sweep
            manifest = self._make_manifest(tmpdir)
            mock_lm = _MockLandmarker()
            with patch("ui.capture.create_face_landmarker", return_value=mock_lm), patch(
                "ui.capture.mp", SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))
            ):
                worker = PreviewWorker(manifest, width=160, height=120, target_fps=20)
                try:
                    # Seed Act 1 measurement
                    worker.set_act(1)
                    worker._record_session_metrics(
                        mode="camera",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        simulate_fake=False,
                        clean_bpm=72.0,
                        clean_snr=6.5,
                        clean_det={"status": "ready", "score": 0.18, "verdict": "REAL"},
                    )
                    # Simulate deepfake in Act 2 must NOT overwrite Act 1 BPM
                    worker.set_act(2)
                    worker._record_session_metrics(
                        mode="camera",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        simulate_fake=True,
                        clean_bpm=148.0,
                        clean_snr=-4.0,
                        clean_det={"status": "ready", "score": 0.85, "verdict": "FAKE"},
                    )
                    # Uploaded clip in Act 2 records to act2_uploaded, not act2_real
                    worker._record_session_metrics(
                        mode="uploaded_clip",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        simulate_fake=False,
                        clean_bpm=80.0,
                        clean_snr=3.0,
                        clean_det={"status": "ready", "score": 0.72, "verdict": "FAKE"},
                    )
                    # Act 4 raw vs injected sweep keeps raw in act4_sweep and tracks both in act4_sweep_by_input
                    worker._record_session_metrics(
                        mode="live_stress",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        clean_bpm=72.0,
                        clean_snr=6.5,
                        right_bpm=70.0,
                        right_snr=2.0,
                        stress_cfg={"preset": "500k", "kbps": 500, "label": "500k", "input_mode": "raw", "window_sec": 10.0},
                        stress_psnr_db=28.0,
                    )
                    worker._record_session_metrics(
                        mode="live_stress",
                        method_name="pos",
                        sig_quality={"level": "good"},
                        clean_bpm=105.0,
                        clean_snr=8.0,
                        right_bpm=104.0,
                        right_snr=5.0,
                        stress_cfg={"preset": "500k", "kbps": 500, "label": "500k", "input_mode": "injected", "window_sec": 10.0},
                        stress_psnr_db=29.0,
                    )
                    log = worker.state()["session_log"]
                    self.assertEqual(log["act1"]["bpm"], 72.0)
                    self.assertEqual(log["act2_real"]["verdict"], "REAL")
                    self.assertEqual(log["act2_uploaded"]["verdict"], "FAKE")
                    self.assertEqual(log["act4_sweep"]["500k"]["input_mode"], "raw")
                    self.assertIn("500k", log["act4_sweep_by_input"]["injected"])

                    # Returning from Act 3 live_attack -> Act 2 camera resets camera buffer cleanly
                    worker.set_source({"mode": "live_attack", "camera_source": "browser", "variant": "b"})
                    jpg = _encode_bgr_jpeg(frame)
                    for i in range(10):
                        worker.ingest_browser_frame(jpg, timestamp_sec=i / 20.0)
                    self.assertGreater(len(worker._tracker_camera._buffer), 0)
                    worker.set_source({"mode": "camera", "camera_source": "browser"})
                    self.assertEqual(len(worker._tracker_camera._buffer), 0)
                    self.assertEqual(len(worker._live_detector._buffer), 0)
                finally:
                    worker.stop()

    def test_static_assets_and_es_modules_served_with_valid_dom_ids(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        static_dir = ROOT / "ui" / "static"
        js_dir = static_dir / "js"
        html_text = (static_dir / "index.html").read_text(encoding="utf-8")
        self.assertFalse((static_dir / "app.js").exists())
        self.assertIn('<script type="module" src="/static/js/app.js', html_text)

        js_files = sorted(js_dir.glob("*.js"))
        expected_modules = {
            "app.js",
            "camera.js",
            "charts.js",
            "dom.js",
            "overlays.js",
            "results.js",
            "state.js",
        }
        self.assertEqual({p.name for p in js_files}, expected_modules)

        # Verify every DOM ID referenced by $("#...") / $$("#...") exists in index.html
        html_ids = set(re.findall(r'id=["\']([A-Za-z0-9_-]+)["\']', html_text))
        for js_path in js_files:
            src = js_path.read_text(encoding="utf-8")
            for dom_id in re.findall(r'\$\$?\(\s*["\']#([A-Za-z0-9_-]+)', src):
                self.assertIn(
                    dom_id,
                    html_ids,
                    msg=f"{js_path.name} references missing DOM id #{dom_id}",
                )

            # Verify every relative ES module import resolves to an exported symbol
            for block, rel_mod in re.findall(
                r'import\s*\{([^}]+)\}\s*from\s*["\'](\./[^"\']+)["\']',
                src,
                flags=re.DOTALL,
            ):
                target_path = (js_dir / rel_mod).resolve()
                self.assertTrue(
                    target_path.is_file(),
                    msg=f"{js_path.name} imports missing module {rel_mod}",
                )
                target_src = target_path.read_text(encoding="utf-8")
                exports = set(
                    re.findall(
                        r'export\s+(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z0-9_$]+)',
                        target_src,
                    )
                )
                for raw_sym in block.split(","):
                    sym = raw_sym.strip().split(" as ")[0].strip()
                    if sym:
                        self.assertIn(
                            sym,
                            exports,
                            msg=f"{js_path.name} imports {sym!r} not exported by {rel_mod}",
                        )

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            worker = PreviewWorker(manifest, width=160, height=120, target_fps=15)
            app = create_app(manifest=manifest, worker=worker)
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("CardioBreak", home.text)

                css = client.get("/static/styles.css")
                self.assertEqual(css.status_code, 200)
                self.assertGreater(len(css.content), 100)

                for js_path in js_files:
                    resp = client.get(f"/static/js/{js_path.name}")
                    self.assertEqual(resp.status_code, 200, msg=js_path.name)
                    self.assertIn("javascript", resp.headers.get("content-type", "").lower())

                node_bin = shutil.which("node")
                if node_bin:
                    manifest_json = client.get("/api/manifest").json()
                    state_json = client.get("/api/state").json()
                    node_payload = json.dumps(
                        {"manifest": manifest_json, "state": state_json, "ids": sorted(html_ids)}
                    )
                    node_harness = r"""
import { readFileSync } from 'node:fs';
const data = JSON.parse(readFileSync(0, 'utf-8'));
const noop = () => {};
const stepButtons = [];
function makeEl(id = '', tag = 'div') {
  const listeners = {};
  const obj = {
    id, tagName: tag.toUpperCase(), textContent: '', value: '',
    _innerHTML: '',
    get innerHTML() { return this._innerHTML; },
    set innerHTML(v) { this._innerHTML = String(v); if (v === '') this.children.length = 0; },
    disabled: false, hidden: false, className: '',
    dataset: {}, style: {}, children: [], open: false, complete: false, naturalWidth: 0,
    options: [],
    classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
    setAttribute: noop, getAttribute: () => null, removeAttribute: noop,
    addEventListener: (k, fn) => { (listeners[k] ||= []).push(fn); },
    _trigger: async (k, ev = {}) => { for (const fn of listeners[k] || []) await fn(ev); },
    appendChild: (c) => { obj.children.push(c); return c; },
    append: noop, remove: noop, add: (opt) => { obj.options.push(opt); }, showModal: noop, close: noop,
    getContext: () => ({ save: noop, translate: noop, scale: noop, drawImage: noop, restore: noop }),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 300 }),
    querySelector: () => makeEl('', 'span'),
    querySelectorAll: () => [],
  };
  return obj;
}
const elsById = new Map(data.ids.map((id) => [id, makeEl(id)]));
const stepsItems = [1, 2, 3, 4].map((n) => {
  const btn = makeEl('', 'button');
  const li = makeEl('', 'li');
  li.dataset.step = String(n);
  li.querySelector = () => btn;
  stepButtons.push(btn);
  return li;
});
const docListeners = {};
globalThis.window = {
  location: { origin: 'http://localhost:8000', protocol: 'http:', host: 'localhost:8000', reload: noop },
  addEventListener: noop, setTimeout: () => 1, clearTimeout: noop, setInterval: () => 1,
};
Object.defineProperty(globalThis, 'navigator', {
  value: { mediaDevices: { getUserMedia: async () => ({ getVideoTracks: () => [] }) }, sendBeacon: noop },
  configurable: true,
});
globalThis.Option = function Option(text = '', value = '') { return { text, value }; };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = noop;
globalThis.document = {
  body: makeEl('body', 'body'),
  documentElement: makeEl('html', 'html'),
  addEventListener: (k, fn) => { docListeners[k] = fn; },
  createElement: (tag) => makeEl('', tag),
  createElementNS: (_ns, tag) => makeEl('', tag),
  querySelector: (sel) => {
    const m = sel.match(/^#([A-Za-z0-9_-]+)$/);
    return m ? (elsById.get(m[1]) || null) : makeEl(sel);
  },
  querySelectorAll: (sel) => (sel === '#steps li' ? stepsItems : []),
};
const errs = [];
console.error = (...args) => { errs.push(args.join(' ')); };
let activeState = structuredClone(data.state);
let uploadTitleDuringFetch = '';
globalThis.fetch = async (url, opts) => {
  if (url.startsWith('/api/manifest')) return { ok: true, status: 200, json: async () => data.manifest };
  if (url.startsWith('/api/upload?')) {
    uploadTitleDuringFetch = elsById.get('fallback-title').textContent;
    activeState = { ...activeState, mode: 'uploaded_clip', status: 'buffering', uploaded_clip: { name: 'clip.mp4', duration_sec: 12.0, fps: 24.0 } };
    return { ok: true, status: 200, json: async () => activeState };
  }
  if (url === '/api/act' && opts?.body) {
    const { act } = JSON.parse(opts.body);
    activeState = { ...activeState, active_act: act };
    return { ok: true, status: 200, json: async () => ({ act, available: true, state: activeState }) };
  }
  return { ok: true, status: 200, json: async () => activeState };
};
await import('./ui/static/js/app.js');
await docListeners['DOMContentLoaded']();
const act1Status = elsById.get('run-status-label').textContent;
const initSigStatus = elsById.get('signal-pill').textContent;
for (const btn of stepButtons) await btn._trigger('click');
const cardCount = elsById.get('results-cards').children.length;
for (let idx = 0; idx < cardCount; idx += 1) await elsById.get('results-cards').children[idx]._trigger('click');
// Exercise file picker upload & oversized upload error card
const uploadInput = elsById.get('video-upload-input');
uploadInput.files = [{ name: 'clip.mp4', size: 1024 }];
await uploadInput._trigger('change', { target: uploadInput });
const modeAfterUpload = elsById.get('stage').dataset.mode;
const uploadSigStatus = elsById.get('signal-pill').textContent;
uploadInput.files = [{ name: 'huge_ubfc.avi', size: 700 * 1024 * 1024 }];
await uploadInput._trigger('change', { target: uploadInput });
const errEyebrow = elsById.get('fallback-eyebrow').textContent;
console.log(JSON.stringify({ act1Status, initSigStatus, uploadSigStatus, cardCount, uploadTitleDuringFetch, modeAfterUpload, errEyebrow, errs }));
"""
                    proc = subprocess.run(
                        [node_bin, "--input-type=module", "-e", node_harness],
                        cwd=str(ROOT),
                        input=node_payload,
                        text=True,
                        capture_output=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                    summary = json.loads(proc.stdout.strip())
                    self.assertEqual(summary["errs"], [])
                    self.assertEqual(summary["act1Status"], "Ready")
                    self.assertEqual(summary["initSigStatus"], "idle")
                    self.assertEqual(summary["uploadSigStatus"], "measuring")
                    self.assertEqual(summary["cardCount"], 4)
                    self.assertEqual(summary["uploadTitleDuringFetch"], "Loading uploaded video")
                    self.assertEqual(summary["modeAfterUpload"], "uploaded_clip")
                    self.assertEqual(summary["errEyebrow"], "Upload failed")

    def test_full_rest_lifecycle_and_mjpeg_stream_smoke(self):
        from ui.app import create_app
        from ui.capture import PreviewWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._make_manifest(tmpdir)
            worker = PreviewWorker(manifest, width=160, height=120, target_fps=15)
            app = create_app(manifest=manifest, worker=worker)
            with TestClient(app) as client:
                manifest_resp = client.get("/api/manifest")
                self.assertEqual(manifest_resp.status_code, 200)
                manifest_json = manifest_resp.json()
                self.assertIn("manifest", manifest_json)
                self.assertIn("app", manifest_json)
                self.assertIn("metrics", manifest_json["manifest"])

                for act_num in (1, 2, 3, 4):
                    act_resp = client.post("/api/act", json={"act": act_num})
                    self.assertEqual(act_resp.status_code, 200)
                    act_json = act_resp.json()
                    self.assertEqual(act_json["act"], act_num)
                    self.assertEqual(act_json["state"]["active_act"], act_num)

                self.assertEqual(client.post("/api/method", json={"method": "chrom"}).json()["method"], "chrom")
                self.assertEqual(client.post("/api/method", json={"method": "green"}).json()["method"], "green")
                self.assertEqual(client.post("/api/method", json={"method": "chrom"}).json()["method"], "chrom")
                self.assertEqual(client.post("/api/pulse-window", json={"window_sec": 6}).json()["pulse_window_sec"], 6.0)

                det_resp = client.post("/api/detector-config", json={"simulate_deepfake": True})
                self.assertEqual(det_resp.status_code, 200)
                self.assertTrue(det_resp.json()["simulate_deepfake"])

                atk_resp = client.post(
                    "/api/attack-config",
                    json={
                        "variant": "c",
                        "target_bpm": 92,
                        "amplitude": 1.8,
                        "left_mode": "original",
                        "view_mode": "delta",
                    },
                )
                self.assertEqual(atk_resp.status_code, 200)
                self.assertEqual(atk_resp.json()["attack_config"]["variant"], "c")
                self.assertEqual(atk_resp.json()["attack_config"]["view_mode"], "delta")

                variant_d_resp = client.post("/api/attack-config", json={"variant": "d"})
                self.assertEqual(variant_d_resp.status_code, 200)
                self.assertEqual(variant_d_resp.json()["attack_config"]["variant"], "d")

                stress_resp = client.post(
                    "/api/stress-config",
                    json={"preset": "250k", "input_mode": "injected", "window_sec": 6},
                )
                self.assertEqual(stress_resp.status_code, 200)
                self.assertEqual(stress_resp.json()["stress_config"]["preset"], "250k")
                self.assertEqual(stress_resp.json()["stress_config"]["input_mode"], "injected")

                report_resp = client.get("/api/session-report")
                self.assertEqual(report_resp.status_code, 200)
                report_json = report_resp.json()
                self.assertIn("exported_at_unix", report_json)
                self.assertIn("session_log", report_json)
                self.assertEqual(report_json["method"], "chrom")

                restart_resp = client.post("/api/restart")
                self.assertEqual(restart_resp.status_code, 200)
                restart_json = restart_resp.json()
                self.assertTrue(restart_json["ok"])
                self.assertEqual(restart_json["state"]["mode"], "idle")
                self.assertEqual(restart_json["state"]["active_act"], 1)
                self.assertEqual(restart_json["state"]["method"], "pos")

                # Stream endpoint emits valid multipart JPEG boundaries immediately
                buf = bytearray()
                with client.stream("GET", "/stream.mjpg") as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertIn(
                        "multipart/x-mixed-replace",
                        stream_resp.headers.get("content-type", ""),
                    )
                    for chunk in stream_resp.iter_raw():
                        buf.extend(chunk)
                        if b"--frame\r\nContent-Type: image/jpeg" in buf and b"\xff\xd8" in buf:
                            break
                self.assertIn(b"--frame\r\nContent-Type: image/jpeg", bytes(buf))
                self.assertIn(b"\xff\xd8", bytes(buf))


if __name__ == "__main__":
    unittest.main()
