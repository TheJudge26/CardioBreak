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
    apply_tpdf_dithering,
    build_feathered_skin_alpha_maps,
    generate_variant_a,
    generate_variant_b,
    generate_variant_c,
    inject_pulse_into_video,
    inject_variants_into_video,
    run_pulse_attack,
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

    def test_variant_a_b_c_properties_and_validation(self):
        fs = 30.0
        dur = 15.0

        sig_a = generate_variant_a(dur, fs=fs, bpm=72.0, amplitude=1.2)
        sig_b = generate_variant_b(dur, fs=fs, bpm=72.0, amplitude=1.2, seed=42)
        sigs_c = generate_variant_c(dur, roi_names=SKIN_ROI_PATCHES, fs=fs, bpm=72.0, amplitude=1.2, seed=42)

        self.assertEqual(len(sig_a), int(round(dur * fs)))
        self.assertEqual(len(sig_b), len(sig_a))
        self.assertEqual(set(sigs_c), set(SKIN_ROI_PATCHES))

        bpm_a = estimate_bpm_fft(filter_rppg(sig_a, fs=fs), fs=fs)
        bpm_b = estimate_bpm_fft(filter_rppg(sig_b, fs=fs), fs=fs)
        self.assertLess(abs(bpm_a - 72.0), 2.5)
        self.assertLess(abs(bpm_b - 72.0), 8.0)

        # Variant C must produce distinct per-patch amplitude/phase signals
        self.assertFalse(np.allclose(sigs_c["forehead"], sigs_c["left_cheek"]))

        with self.assertRaises(ValueError):
            generate_variant_a(10.0, fs=30.0, bpm=20.0)
        with self.assertRaises(ValueError):
            generate_variant_b(-1.0, fs=30.0, bpm=72.0)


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


class TestPulseAttackEvaluationPipeline(unittest.TestCase):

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
