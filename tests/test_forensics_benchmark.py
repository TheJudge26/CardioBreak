"""Unit and integration tests for forensics_benchmark.py and webcam_demo.py."""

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

from webcam_demo import (
    RealtimeRPPGTracker,
    annotate_demo_frame,
    resolve_video_playlist,
    run_webcam_demo,
)
from tests.test_deepfake_detector import build_mock_face_landmarks, _synthesize_roi_pulse_video
from deepfake_detector import parse_video_identity_metadata, run_deepfake_detector, split_by_connected_identities
from pulse_attacker import _fit_frozen_detector_folds
from forensics_benchmark import (
    _load_cached_stage_json,
    bootstrap_ci,
    bootstrap_subject_metric,
    compute_corneal_iou_ncc,
    compute_eye_aspect_ratio,
    compute_saved_milestone_bootstraps,
    evaluate_ubfc_dataset,
    generate_benchmark_plots,
    load_ubfc_dataset2_ground_truth,
    reencode_h264_bitrate,
    run_bitrate_sweep,
    run_corneal_study,
    run_forensics_benchmark,
    run_window_duration_sweep,
    track_video_landmarks,
)


def _landmarks_with_eyes_and_irises(ear_scale: float = 1.0) -> list:
    """Build 478 normalized landmarks including explicit left/right eye + iris clusters."""
    coords = np.zeros((478, 2), dtype=np.float64)
    # Fill base 468 from shared test fixture
    base = build_mock_face_landmarks()
    for i, pt in enumerate(base[:468]):
        coords[i] = [pt.x, pt.y]

    # Subject right eye centered around (0.35, 0.42), width=0.08
    dy = 0.015 * ear_scale
    coords[33] = [0.31, 0.42]
    coords[133] = [0.39, 0.42]
    coords[160] = [0.33, 0.42 - dy]
    coords[158] = [0.37, 0.42 - dy]
    coords[153] = [0.37, 0.42 + dy]
    coords[144] = [0.33, 0.42 + dy]
    # Subject left eye centered around (0.65, 0.42), width=0.08
    coords[362] = [0.61, 0.42]
    coords[263] = [0.69, 0.42]
    coords[385] = [0.63, 0.42 - dy]
    coords[387] = [0.67, 0.42 - dy]
    coords[373] = [0.67, 0.42 + dy]
    coords[380] = [0.63, 0.42 + dy]

    # Iris clusters (~0.04 normalized width -> ~13px at 320px width)
    for center, r_pts in ((0.35, (468, 469, 470, 471, 472)), (0.65, (473, 474, 475, 476, 477))):
        coords[r_pts[0]] = [center, 0.42]
        coords[r_pts[1]] = [center + 0.02, 0.42]
        coords[r_pts[2]] = [center, 0.40]
        coords[r_pts[3]] = [center - 0.02, 0.42]
        coords[r_pts[4]] = [center, 0.44]

    return [SimpleNamespace(x=float(x), y=float(y), z=0.0) for x, y in coords]


class TestBootstrappingAndValidation(unittest.TestCase):

    def test_bootstrap_ci_and_subject_grouping(self):
        vals = np.array([2.1, 2.5, 3.0, 3.4, 2.8, 3.1], dtype=np.float64)
        res = bootstrap_ci(vals, n_boot=500, ci=0.95, seed=42)
        self.assertAlmostEqual(res["point_estimate"], float(np.mean(vals)))
        self.assertLessEqual(res["ci_low"], res["point_estimate"])
        self.assertGreaterEqual(res["ci_high"], res["point_estimate"])
        self.assertEqual(res["n_units"], 6)

        with self.assertRaises(ValueError):
            bootstrap_ci(np.array([1.0, np.nan]), n_boot=100)
        with self.assertRaises(ValueError):
            bootstrap_ci(vals, ci=1.5)

        # Subject-grouped bootstrap with degenerate single-class guards
        units = ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4"]
        items = [0.0, 0.2, 0.8, 0.9, 0.1, 0.3, 0.7, 0.95]
        s_res = bootstrap_subject_metric(
            units,
            items,
            lambda seq: float(np.mean(seq)),
            n_boot=300,
            seed=7,
        )
        self.assertEqual(s_res["n_units"], 4)
        self.assertEqual(s_res["n_items"], 8)
        self.assertLess(s_res["ci_low"], s_res["ci_high"])

    def test_compute_saved_milestone_bootstraps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            m3_path = Path(tmpdir) / "m3_results.json"
            clean_vpreds = []
            video_meta = {}
            tp_clips = []
            for i in range(1, 11):
                sid = f"S{i:02d}"
                tid = f"T{i:02d}"
                r_vid = f"orig/{sid}__scene"
                f_vid = f"fake/{tid}_{sid}__scene__TAG"
                clean_p_real = 0.20 + 0.02 * (i % 3)
                clean_p_fake = 0.80 + 0.01 * (i % 3)
                clean_vpreds.extend([
                    {"video_id": r_vid, "true_label": 0, "pred_label": 0, "mean_prob": clean_p_real},
                    {"video_id": f_vid, "true_label": 1, "pred_label": 1, "mean_prob": clean_p_fake},
                ])
                video_meta[r_vid] = {"source_id": sid, "target_id": sid, "label": 0}
                video_meta[f_vid] = {"source_id": sid, "target_id": tid, "label": 1}
                tp_clips.append({
                    "video_id": f_vid,
                    "clean_prob": clean_p_fake,
                    "attacked_prob": 0.12 if i <= 6 else 0.72,
                    "prob_drop": clean_p_fake - (0.12 if i <= 6 else 0.72),
                    "bypassed": i <= 6,
                    "mean_psnr_db": 54.0,
                })

            m3_path.write_text(
                json.dumps({"variants": {"variant_b": {"mean_psnr_db": 54.0, "clips": tp_clips}}}),
                encoding="utf-8",
            )
            bundle = {"clean_video_predictions": clean_vpreds, "video_meta": video_meta}
            boot = compute_saved_milestone_bootstraps(bundle, m3_path, n_boot=200, seed=42)

            self.assertAlmostEqual(boot["m2"]["video_roc_auc_ci"]["point_estimate"], 1.0)
            self.assertEqual(boot["m2"]["num_videos"], 20)
            self.assertEqual(boot["m2"]["num_identity_components"], 10)
            self.assertEqual(boot["m2"]["videos_by_corpus"], {"DFD": 20})
            self.assertAlmostEqual(boot["m3"]["variant_b"]["bypass_rate_ci"]["point_estimate"], 0.6)
            self.assertGreater(boot["m3"]["variant_b"]["auc_drop_ci"]["point_estimate"], 0.0)

    def test_load_cached_stage_json_supports_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            primary = root / "corneal_results.json"
            legacy = root / "m4_corneal_results.json"
            legacy.write_text(json.dumps({"iou_roc_auc": 0.51}), encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                loaded = _load_cached_stage_json(primary, "Corneal Study", fallback_path=legacy)
            self.assertEqual(loaded, {"iou_roc_auc": 0.51})


class TestMulticorpusEvaluation(unittest.TestCase):

    def test_extraction_failures_remove_both_matched_partners_from_combined_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd, ffpp = root / "dfd", root / "ffpp"
            for corpus in (dfd, ffpp):
                original = corpus / ("DFD_original sequences" if corpus == dfd else "original_sequences/youtube/c23/videos")
                fake = corpus / ("DFD_manipulated_sequences" if corpus == dfd else "manipulated_sequences/FaceSwap/c23/videos")
                original.mkdir(parents=True)
                fake.mkdir(parents=True)
                for i in range(4):
                    (original / (f"{i:03d}__talking.mp4" if corpus == dfd else f"{i:03d}.mp4")).write_bytes(b"real")
                    (fake / (f"{i:03d}_{i + 100:03d}__talking__TAG.mp4" if corpus == dfd else f"{i:03d}_{i + 100:03d}.mp4")).write_bytes(b"fake")

            def extract(path, *args, **kwargs):
                meta = parse_video_identity_metadata(Path(path))
                if meta["corpus"] == "DFD" and meta["target_id"] == "000" and meta["label"] == 0:
                    raise RuntimeError("unreadable original")
                return meta

            def features(meta, **kwargs):
                if meta["corpus"] == "FF++" and meta["target_id"] == "000" and meta["label"] == 1:
                    return np.empty((0, 30)), np.empty((0, 21))
                rng = np.random.default_rng(int(meta["target_id"]) * 10 + meta["label"])
                values = rng.normal(0, 0.1, size=(2, 51)) + 2 * meta["label"]
                return values[:, :30], values[:, 30:]

            common = dict(dataset_root=str(dfd), ffpp_dataset_root=ffpp, model_path="unused.task", cache_dir=str(root / "rois"))
            with patch("pulse_attacker.get_multi_roi_video_signals", side_effect=extract), patch(
                "pulse_attacker.extract_video_window_features", side_effect=features
            ):
                bundle = _fit_frozen_detector_folds(
                    **common, max_pairs=None, max_seconds=20., window_sec=10.,
                    step_sec=5., n_splits=5, target_height=720, seed=42,
                )
            self.assertEqual(len(bundle["clean_video_predictions"]), 12)
            self.assertEqual(len(bundle["skipped_videos"]), 4)
            self.assertEqual(sum("matched partner" in item["reason"] for item in bundle["skipped_videos"]), 2)
            self.assertTrue(all(not item["target_id"].endswith("000") for item in bundle["video_meta"].values()))
            for item in bundle["video_meta"].values():
                self.assertEqual(item["corpus"], "DFD" if item["target_id"].startswith("dfd_") else "FF++")

            with patch("deepfake_detector.get_multi_roi_video_signals", side_effect=extract), patch(
                "deepfake_detector.extract_video_window_features", side_effect=features
            ), redirect_stdout(io.StringIO()):
                detector = run_deepfake_detector(**common, results_path=None, max_pairs=None)
            self.assertEqual(detector["usable_subset_stats"]["num_videos"], 12)
            self.assertEqual(detector["usable_subset_stats"]["videos_by_corpus"], {"DFD": 6, "FF++": 6})
            self.assertTrue(all(model["num_videos"] == 12 for model in detector["models"].values()))

            with patch("forensics_benchmark.get_multi_roi_video_signals", side_effect=extract), patch(
                "forensics_benchmark.extract_video_window_features", side_effect=features
            ), redirect_stdout(io.StringIO()):
                windows = run_window_duration_sweep(**common, results_path=None, max_pairs=None, n_boot=10)
            self.assertEqual({result["num_usable_videos"] for result in windows["windows"].values()}, {12})
            json.dumps(bundle["skipped_videos"], allow_nan=False)

    def test_twenty_component_run_fits_disjoint_folds_and_bootstraps_actual_cohort(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd, ffpp = root / "dfd", root / "ffpp"
            for corpus, count in ((dfd, 2), (ffpp, 38)):
                original = corpus / ("DFD_original sequences" if corpus == dfd else "original_sequences/youtube/c23/videos")
                manipulated = corpus / ("DFD_manipulated_sequences" if corpus == dfd else "manipulated_sequences/FaceSwap/c23/videos")
                original.mkdir(parents=True)
                manipulated.mkdir(parents=True)
                for i in range(count):
                    real_name = f"{i:03d}__talking.mp4" if corpus == dfd else f"{i:03d}.mp4"
                    fake_name = f"{i:03d}_{i ^ 1:03d}__talking__TAG.mp4" if corpus == dfd else f"{i:03d}_{i ^ 1:03d}.mp4"
                    (original / real_name).write_bytes(b"real")
                    (manipulated / fake_name).write_bytes(b"fake")

            def extract(path, *args, **kwargs):
                meta = parse_video_identity_metadata(Path(path))
                return _synthesize_roi_pulse_video(
                    duration_sec=10.0, fs=20.0, is_fake=bool(meta["label"]),
                    seed=int(meta["target_id"]) * 10 + meta["label"],
                )

            result_path = root / "benchmark.json"
            options = dict(
                dataset_root=str(dfd), ffpp_dataset_root=ffpp,
                detector_max_pairs=None, results_path=str(result_path),
                benchmark_cache_dir=str(root / "bench"), figures_dir=str(root / "figures"),
                detector_results_path=str(root / "missing_detector.json"),
                attack_results_path=str(root / "missing_attacks.json"),
                run_corneal=False, run_bitrate=False, run_window=False, run_ubfc=False,
                n_boot=1000,
            )
            with patch("pulse_attacker.get_multi_roi_video_signals", side_effect=extract), patch(
                "pulse_attacker.split_by_connected_identities", wraps=split_by_connected_identities
            ) as splitting, redirect_stdout(io.StringIO()):
                result = run_forensics_benchmark(**options)
            self.assertEqual(splitting.call_count, 1)
            pairs = splitting.call_args.args[0]
            for train, test in split_by_connected_identities(pairs):
                training = {pairs[i][key] for i in train for key in ("source_id", "target_id")}
                held_out = {pairs[i][key] for i in test for key in ("source_id", "target_id")}
                self.assertFalse(training & held_out)
            m2 = result["bootstraps"]["m2"]
            self.assertEqual(m2["num_identity_components"], 20)
            self.assertEqual(m2["num_videos"], 80)
            self.assertEqual(m2["videos_by_corpus"], {"DFD": 4, "FF++": 76})
            self.assertEqual(m2["video_roc_auc_ci"]["n_units"], 20)
            self.assertEqual(m2["video_roc_auc_ci"]["n_boot_valid"], 1000)
            baseline = result["detector_baseline"]
            self.assertEqual(len(baseline["baseline_signature"]), 64)
            self.assertTrue((root / "bench/dfd_ffpp" / baseline["baseline_signature"][:16]).is_dir())
            self.assertEqual(json.loads(result_path.read_text())["bootstraps"]["m2"], m2)
            json.dumps(result, allow_nan=False)
            attacks = [
                dict(video_id=video["video_id"], clean_prob=video["mean_prob"], attacked_prob=.1, bypassed=True)
                for video in baseline["clean_video_predictions"] if video["is_true_positive_fake"]
            ]
            attack_path = root / "attacks.json"
            attack_path.write_text(json.dumps({
                "baseline_signature": baseline["baseline_signature"],
                "variants": {"variant_d": dict(clips=attacks, mean_psnr_db=54.)},
            }))
            paired = compute_saved_milestone_bootstraps(baseline, attack_path, n_boot=1000)
            m3 = paired["m3"]["variant_d"]
            self.assertEqual(m3["num_attacked_components"], 20)
            self.assertEqual(m3["auc_drop_ci"]["n_units"], 20)
            self.assertEqual(m3["auc_drop_ci"]["n_boot_valid"], 1000)
            self.assertEqual(m3["attacked_roc_auc_ci"]["n_boot_valid"], 1000)
            self.assertEqual(m3["bypass_rate_ci"]["point_estimate"], 1.)
            with patch("forensics_benchmark._fit_frozen_detector_folds", return_value=baseline), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "20 usable.*requires 21"):
                    run_forensics_benchmark(**options, min_identity_components=21)

    def test_saved_attacks_must_match_combined_baseline_and_clean_predictions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            attack_path = Path(tmpdir) / "attacks.json"
            videos, meta, attacks = [], {}, []
            for corpus in ("DFD", "FF++"):
                for label in (0, 1):
                    vid = f"{corpus}/{label}"
                    probability = .8 if label else .2
                    videos.append(dict(video_id=vid, true_label=label, pred_label=label, mean_prob=probability))
                    meta[vid] = dict(source_id=f"{corpus}_S", target_id=f"{corpus}_T", label=label, corpus=corpus)
                    if label:
                        attacks.append(dict(video_id=vid, clean_prob=probability, attacked_prob=.1, bypassed=True))
            bundle = dict(clean_video_predictions=videos, video_meta=meta, baseline_signature="new-folds")
            payload = dict(baseline_signature="old-folds", variants={"variant_a": dict(clips=attacks, mean_psnr_db=54.)})
            attack_path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "different detector baseline"):
                compute_saved_milestone_bootstraps(bundle, attack_path, n_boot=10)
            payload["baseline_signature"] = "new-folds"
            attacks[0]["clean_prob"] = .9
            attack_path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "clean probability differs"):
                compute_saved_milestone_bootstraps(bundle, attack_path, n_boot=10)
            attacks[0]["clean_prob"] = .8
            attack_path.write_text(json.dumps(payload))
            boot = compute_saved_milestone_bootstraps(bundle, attack_path, n_boot=10)
            self.assertEqual(boot["m3"]["variant_a"]["num_attacked"], 2)
            self.assertEqual(boot["m3"]["variant_a"]["num_attacked_components"], 2)


class TestCornealSpecularReflection(unittest.TestCase):

    def test_ear_and_bilateral_iou_ncc_symmetry(self):
        open_eye = np.array([[0, 0], [1, 2], [2, 2], [3, 0], [2, -2], [1, -2]], dtype=np.float64)
        closed_eye = np.array([[0, 0], [1, 0.1], [2, 0.1], [3, 0], [2, -0.1], [1, -0.1]], dtype=np.float64)
        self.assertGreater(compute_eye_aspect_ratio(open_eye), 0.30)
        self.assertLess(compute_eye_aspect_ratio(closed_eye), 0.10)

        with self.assertRaises(ValueError):
            compute_eye_aspect_ratio(np.zeros((4, 2)))

        # Symmetric bilateral glints vs mismatched glints
        left = np.full((32, 32), 60.0, dtype=np.float64)
        right_sym = np.full((32, 32), 60.0, dtype=np.float64)
        right_bad = np.full((32, 32), 60.0, dtype=np.float64)
        left[10:15, 8:13] = 245.0
        right_sym[10:15, 19:24] = 245.0  # Exact horizontal mirror of 8:13 across width 32
        right_bad[24:29, 4:9] = 245.0

        sym = compute_corneal_iou_ncc(left, right_sym)
        bad = compute_corneal_iou_ncc(left, right_bad)
        flat = compute_corneal_iou_ncc(np.full((32, 32), 120.0), np.full((32, 32), 120.0))

        self.assertGreater(sym["iou"], 0.99)
        self.assertGreater(sym["ncc"], 0.99)
        self.assertEqual(bad["iou"], 0.0)
        self.assertLess(bad["ncc"], 0.1)
        self.assertEqual(flat["iou"], 0.0)
        self.assertEqual(flat["ncc"], 0.0)

    def test_run_corneal_study_with_blink_filter(self):
        open_lm = _landmarks_with_eyes_and_irises(ear_scale=1.0)
        blink_lm = _landmarks_with_eyes_and_irises(ear_scale=0.1)

        class BlinkAwareLandmarker:
            def __init__(self):
                self.calls = 0

            def detect_for_video(self, mp_image, timestamp_ms):
                idx = self.calls
                self.calls += 1
                return SimpleNamespace(face_landmarks=[blink_lm if idx == 0 else open_lm])

            def close(self):
                pass

        fake_mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB=1),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd_dir = root / "dfd_dataset"
            orig_dir = dfd_dir / "DFD_original sequences"
            fake_dir = dfd_dir / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            orig_dir.mkdir(parents=True)
            fake_dir.mkdir(parents=True)
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")

            def write_eye_clip(path: Path, is_fake: bool):
                w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
                self.assertTrue(w.isOpened())
                try:
                    for _ in range(4):
                        frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
                        # Draw bright mirrored corneal glint for real; asymmetric glint for fake
                        cv2.circle(frame, (int(0.35 * 320) - 2, int(0.42 * 240) - 2), 2, (250, 250, 250), -1)
                        rx = int(0.65 * 320) + (2 if not is_fake else -6)
                        ry = int(0.42 * 240) + (-2 if not is_fake else 5)
                        cv2.circle(frame, (rx, ry), 2, (250, 250, 250), -1)
                        w.write(frame)
                finally:
                    w.release()

            actors = [f"{i:02d}" for i in range(1, 13)]
            for idx, actor in enumerate(actors):
                other = actors[idx ^ 1]
                write_eye_clip(orig_dir / f"{actor}__talking_angry_couch.avi", is_fake=False)
                write_eye_clip(fake_dir / f"{actor}_{other}__talking_angry_couch__TAG.avi", is_fake=True)

            out_json = root / "corneal.json"
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("forensics_benchmark.create_face_landmarker", side_effect=lambda *a, **kw: BlinkAwareLandmarker()),
                redirect_stdout(io.StringIO()),
            ):
                res = run_corneal_study(
                    dataset_root=str(dfd_dir),
                    model_path=str(model_path),
                    results_path=str(out_json),
                    max_pairs=6,
                    max_frames_per_clip=4,
                    ear_threshold=0.20,
                    n_boot=100,
                    seed=42,
                )

            self.assertEqual(res["num_evaluated"], 12)
            # Frame 0 (blink) skipped out of 4 => 3/4 = 0.75 open-eye fraction
            self.assertAlmostEqual(res["mean_open_eye_fraction"], 0.75, places=3)
            self.assertFalse(res["negative_result"])
            self.assertGreater(res["ncc_roc_auc"], 0.85)
            self.assertTrue(out_json.is_file())


class TestBitrateWindowAndPlots(unittest.TestCase):

    def test_reencode_h264_landmark_cache_and_plots(self):
        landmarks_frame = _landmarks_with_eyes_and_irises()

        class StaticLandmarker:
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
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")
            in_avi = root / "test_in.avi"
            writer = cv2.VideoWriter(str(in_avi), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                rng = np.random.default_rng(1)
                for _ in range(30):
                    # High-entropy textured frame ensures bitrate delta reflects in MP4 size
                    frame = rng.integers(60, 200, size=(240, 320, 3), dtype=np.uint8)
                    writer.write(frame)
            finally:
                writer.release()

            hi_mp4 = root / "enc_hi.mp4"
            lo_mp4 = root / "enc_lo.mp4"
            hi_info = reencode_h264_bitrate(in_avi, hi_mp4, bitrate_kbps=2500, target_height=240, preset="ultrafast")
            lo_info = reencode_h264_bitrate(in_avi, lo_mp4, bitrate_kbps=200, target_height=240, preset="ultrafast")
            self.assertTrue(hi_mp4.is_file() and lo_mp4.is_file())
            self.assertGreater(hi_info["size_bytes"], lo_info["size_bytes"])

            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("forensics_benchmark.create_face_landmarker", return_value=StaticLandmarker()),
            ):
                coords_1, fps_1 = track_video_landmarks(
                    in_avi, model_path, cache_dir=str(root / "lm_cache"), max_seconds=1.0, target_height=240
                )
            # Second call hits .npz cache with zero MediaPipe dependency
            coords_2, fps_2 = track_video_landmarks(
                in_avi, model_path, cache_dir=str(root / "lm_cache"), max_seconds=1.0, target_height=240
            )
            self.assertEqual(len(coords_1), len(coords_2))
            self.assertAlmostEqual(fps_1, fps_2)
            np.testing.assert_allclose(coords_1[0], coords_2[0], atol=1e-5)

            # Dataset 2 ground-truth parser check
            gt2 = root / "ground_truth.txt"
            gt2.write_text("0.1 0.2 0.3\n70.0 71.0 72.0\n1.0 2.0 3.0\n", encoding="utf-8")
            ts2, hr2 = load_ubfc_dataset2_ground_truth(gt2)
            np.testing.assert_allclose(ts2, [0.0, 1.0, 2.0])
            np.testing.assert_allclose(hr2, [70.0, 71.0, 72.0])

            # Plot rendering check across all 5 M1-M4 figures
            synthetic_summary = {
                "ubfc": {
                    "windows": {
                        "15s": {
                            "methods": {
                                "Green": {"point_estimate": 5.4, "ci_low": 3.5, "ci_high": 7.4},
                                "CHROM": {"point_estimate": 3.1, "ci_low": 2.0, "ci_high": 4.2},
                                "POS": {"point_estimate": 2.7, "ci_low": 1.8, "ci_high": 3.6},
                            }
                        }
                    }
                },
                "bootstraps": {
                    "m2": {"video_roc_auc_ci": {"point_estimate": 0.67, "ci_low": 0.58, "ci_high": 0.76}},
                    "m3": {
                        "variant_a": {"attacked_roc_auc_ci": {"point_estimate": 0.61, "ci_low": 0.52, "ci_high": 0.70}},
                        "variant_b": {"attacked_roc_auc_ci": {"point_estimate": 0.60, "ci_low": 0.51, "ci_high": 0.69}},
                        "variant_c": {"attacked_roc_auc_ci": {"point_estimate": 0.59, "ci_low": 0.50, "ci_high": 0.68}},
                    },
                },
                "bitrate_sweep": {
                    "bitrates": {
                        "4000": {"bitrate_kbps": 4000, "roc_auc": 0.67, "false_positive_rate": 0.35},
                        "1000": {"bitrate_kbps": 1000, "roc_auc": 0.62, "false_positive_rate": 0.42},
                        "250": {"bitrate_kbps": 250, "roc_auc": 0.53, "false_positive_rate": 0.55},
                    }
                },
                "window_sweep": {
                    "windows": {
                        "10s": {"window_sec": 10.0, "fft_bin_resolution_bpm": 6.0, "video_roc_auc": 0.67},
                        "30s": {"window_sec": 30.0, "fft_bin_resolution_bpm": 2.0, "video_roc_auc": 0.64},
                    }
                },
                "corneal_study": {
                    "iou_roc_auc": 0.52,
                    "ncc_roc_auc": 0.51,
                    "real_iou_ci": {"point_estimate": 0.11},
                    "fake_iou_ci": {"point_estimate": 0.10},
                    "real_ncc_ci": {"point_estimate": 0.25},
                    "fake_ncc_ci": {"point_estimate": 0.24},
                },
            }
            m2_mock = {
                "models": {
                    "coherence_logreg": {"video_roc_auc": 0.5516},
                    "coherence_sync_logreg": {"video_roc_auc": 0.6247},
                    "coherence_plus_pivot_logreg": {"video_roc_auc": 0.6685},
                }
            }
            figs = generate_benchmark_plots(synthetic_summary, figures_dir=root / "figs", detector_results=m2_mock)
            self.assertEqual(len(figs), 5)
            for p_str in figs.values():
                self.assertGreater(Path(p_str).stat().st_size, 1000)

    def test_run_bitrate_sweep_end_to_end_frozen_oof(self):
        landmarks_frame = _landmarks_with_eyes_and_irises()

        class StaticLandmarker:
            def detect_for_video(self, mp_image, timestamp_ms):
                return SimpleNamespace(face_landmarks=[landmarks_frame])

            def close(self):
                pass

        fake_mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB=1),
        )

        class DummyModel:
            def predict_proba(self, X):
                p_fake = np.clip(0.8 - 0.5 * X[:, 0], 0.05, 0.95)
                return np.column_stack([1.0 - p_fake, p_fake])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")

            fps = 30.0
            n_frames = 330  # 11s -> yields 10s M2 analysis window
            t = np.arange(n_frames, dtype=np.float64) / fps
            clips = []
            for idx, (sid, tid, lbl) in enumerate([("01", "01", 0), ("02", "01", 1), ("03", "03", 0), ("04", "03", 1)]):
                vid_file = root / f"clip_{idx}.avi"
                w = cv2.VideoWriter(str(vid_file), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
                self.assertTrue(w.isOpened())
                try:
                    sig = 3.0 * np.sin(2.0 * np.pi * 1.2 * t) if lbl == 0 else np.zeros(n_frames)
                    for k in range(n_frames):
                        val = int(np.clip(140.0 + sig[k], 20, 235))
                        frame = np.full((120, 160, 3), (110, val, 150), dtype=np.uint8)
                        w.write(frame)
                finally:
                    w.release()
                clips.append({
                    "video_id": f"clip_{idx}",
                    "video_path": str(vid_file),
                    "label": lbl,
                    "source_id": sid,
                    "target_id": tid,
                })

            video_to_fold = {c["video_id"]: idx % 2 for idx, c in enumerate(clips)}
            res_json = root / "bitrate_res.json"
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("forensics_benchmark.create_face_landmarker", side_effect=lambda *a, **kw: StaticLandmarker()),
                redirect_stdout(io.StringIO()),
            ):
                sweep = run_bitrate_sweep(
                    clips,
                    bitrates_kbps=(2000, 300),
                    model_path=str(model_path),
                    fold_models=[DummyModel(), DummyModel()],
                    video_to_fold=video_to_fold,
                    landmark_cache_dir=str(root / "lm"),
                    roi_cache_dir=str(root / "rois"),
                    results_path=str(res_json),
                    max_seconds=11.0,
                    window_sec=10.0,
                    step_sec=5.0,
                    target_height=120,
                    preset="ultrafast",
                    n_boot=50,
                    seed=42,
                    resume=False,
                )

            self.assertEqual(sweep["evaluation_mode"], "frozen_oof")
            self.assertEqual(sweep["bitrates"]["2000"]["num_videos"], 4)
            self.assertEqual(sweep["bitrates"]["300"]["num_videos"], 4)
            self.assertTrue(res_json.is_file())

    def test_evaluate_ubfc_reuses_m1_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ubfc_dir = root / "ubfc_rppg"
            m1_cache = root / "rgb_signals"
            m1_cache.mkdir(parents=True)

            fs = 30.0
            n_frames = 1200  # 40s so 10s, 15s, and 30s windows all execute
            t = np.arange(n_frames, dtype=np.float64) / fs

            for idx, (sub_name, bpm, vid_bytes) in enumerate([("5-gt", 72.0, b"vid_5gt_payload"), ("6-gt", 84.0, b"vid_6gt_payload_xx")]):
                sub_dir = ubfc_dir / sub_name
                sub_dir.mkdir(parents=True)
                (sub_dir / "vid.avi").write_bytes(vid_bytes)
                # 4-col gtdump.xmp: timestamp_ms, hr_bpm, spo2, ppg
                gt_rows = np.column_stack([
                    t * 1000.0,
                    np.full(n_frames, bpm, dtype=np.float64),
                    np.full(n_frames, 98.0, dtype=np.float64),
                    np.sin(2.0 * np.pi * (bpm / 60.0) * t),
                ])
                np.savetxt(sub_dir / "gtdump.xmp", gt_rows, delimiter=",")

                pulse = np.sin(2.0 * np.pi * (bpm / 60.0) * t)
                smoothed_rgb = np.column_stack([
                    150.0 + 0.3 * pulse,
                    130.0 + 1.2 * pulse,
                    110.0 + 0.2 * pulse,
                ])
                np.savez(
                    m1_cache / f"cached_{idx}.npz",
                    video_size=len(vid_bytes),
                    smoothed_rgb_signals=smoothed_rgb,
                    fps=fs,
                )

            out_json = root / "m4_ubfc.json"
            with redirect_stdout(io.StringIO()):
                res = evaluate_ubfc_dataset(
                    ubfc_root=str(ubfc_dir),
                    model_path=str(root / "dummy.task"),
                    cache_dir=str(root / "ubfc_cache"),
                    rgb_cache_dir=str(m1_cache),
                    results_path=str(out_json),
                    window_durations=(10.0, 15.0, 30.0),
                    n_boot=100,
                    seed=42,
                )

            self.assertEqual(res["skipped"], [])
            for w_key in ("10s", "15s", "30s"):
                w_data = res["windows"][w_key]
                self.assertEqual(w_data["num_subjects"], 2)
                self.assertLess(w_data["methods"]["POS"]["point_estimate"], 2.0)
                self.assertLess(w_data["methods"]["CHROM"]["point_estimate"], 2.0)
            self.assertTrue(out_json.is_file())


class TestRealtimeDemoTracker(unittest.TestCase):

    def test_tracker_recovers_bpm_under_jittered_fps_and_renders_hud(self):
        tracker = RealtimeRPPGTracker(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5, target_fs=30.0, method="pos"
        )
        # Simulate webcam timing jitter (~23-31 Hz) at 75 BPM
        rng = np.random.default_rng(99)
        t = 0.0
        target_hz = 75.0 / 60.0
        state = None
        while t < 10.0:
            pulse = np.sin(2.0 * np.pi * target_hz * t)
            # POS projection direction on skin (subtle green dominance)
            rgb = np.array([150.0 + 0.3 * pulse, 130.0 + 1.0 * pulse, 110.0 + 0.2 * pulse])
            state = tracker.update(t, rgb)
            if t < 5.5:
                self.assertEqual(state["status"], "buffering")
            t += float(rng.uniform(0.032, 0.044))

        self.assertIsNotNone(state)
        self.assertEqual(state["status"], "ready")
        self.assertLess(abs(state["bpm"] - 75.0), 5.0)
        self.assertGreater(state["snr_db"], 0.0)

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        rendered = annotate_demo_frame(frame, None, state, method="pos", min_seconds=6.0)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(rendered.sum()), 0)

    def test_tracker_supports_green_method(self):
        tracker = RealtimeRPPGTracker(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=0.5, target_fs=30.0, method="green"
        )
        self.assertEqual(tracker.method, "green")
        state = None
        for idx in range(300):
            t = idx / 30.0
            pulse = np.sin(2.0 * np.pi * (72.0 / 60.0) * t)
            rgb = np.array([150.0 + 0.6 * pulse, 130.0 + 1.0 * pulse, 110.0 + 0.4 * pulse])
            state = tracker.update(t, rgb)

        self.assertIsNotNone(state)
        self.assertEqual(state["status"], "ready")
        self.assertLess(abs(state["bpm"] - 72.0), 5.0)
        with self.assertRaises(ValueError):
            RealtimeRPPGTracker(method="blue")

    def test_run_webcam_demo_plays_video_file_cleanly(self):
        landmarks_frame = _landmarks_with_eyes_and_irises()

        class StaticLandmarker:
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
            vid = root / "demo_in.avi"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                bgr = np.full((240, 320, 3), (110, 140, 175), dtype=np.uint8)
                for _ in range(15):
                    writer.write(bgr)
            finally:
                writer.release()

            shown_frames = []
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("webcam_demo.create_face_landmarker", return_value=StaticLandmarker()),
                patch("cv2.imshow", side_effect=lambda title, img: shown_frames.append(img.shape)),
                patch("cv2.waitKey", return_value=-1),
                patch("cv2.destroyAllWindows"),
                redirect_stdout(io.StringIO()),
            ):
                run_webcam_demo(video_path=str(vid), model_path=str(model_path), method="pos")

            self.assertEqual(len(shown_frames), 15)

    def test_run_webcam_demo_exits_when_window_closed_via_x_button(self):
        landmarks_frame = _landmarks_with_eyes_and_irises()

        class StaticLandmarker:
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
            vid = root / "demo_close.avi"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                bgr = np.full((240, 320, 3), (110, 140, 175), dtype=np.uint8)
                for _ in range(15):
                    writer.write(bgr)
            finally:
                writer.release()

            shown_frames = []
            # Window visible on frames 1-2, then closed via [X] button (WND_PROP_VISIBLE -> 0.0)
            vis_seq = iter([1.0, 1.0, 1.0, 0.0])
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("webcam_demo.create_face_landmarker", return_value=StaticLandmarker()),
                patch("cv2.imshow", side_effect=lambda title, img: shown_frames.append(img.shape)),
                patch("cv2.waitKey", return_value=-1),
                patch("cv2.getWindowProperty", side_effect=lambda *a: next(vis_seq, 0.0)),
                patch("cv2.destroyAllWindows"),
                redirect_stdout(io.StringIO()),
            ):
                run_webcam_demo(video_path=str(vid), model_path=str(model_path), method="pos")

            self.assertLess(len(shown_frames), 15)
            self.assertEqual(len(shown_frames), 2)

    def test_resolve_video_playlist_folder_and_siblings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sub = root / "nested"
            sub.mkdir()
            v1 = root / "a_first.avi"
            v2 = root / "b_second.mp4"
            v3 = sub / "c_third.mkv"
            txt = root / "ignore.txt"
            for p in (v1, v2, v3, txt):
                p.write_bytes(b"stub")

            # Folder resolves recursively, ignoring non-video files
            folder_list, start_idx = resolve_video_playlist(str(root))
            self.assertEqual(start_idx, 0)
            self.assertEqual([p.name for p in folder_list], ["a_first.avi", "b_second.mp4", "c_third.mkv"])

            # Single file resolves siblings in same folder starting at that file
            sib_list, sib_idx = resolve_video_playlist(str(v2))
            self.assertEqual([p.name for p in sib_list], ["a_first.avi", "b_second.mp4"])
            self.assertEqual(sib_idx, 1)

            with self.assertRaises(FileNotFoundError):
                resolve_video_playlist(str(root / "missing.mp4"))

            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaises(RuntimeError):
                resolve_video_playlist(str(empty_dir))

    def test_run_webcam_demo_buttons_switch_clips_method_and_open(self):
        landmarks_frame = _landmarks_with_eyes_and_irises()

        class StaticLandmarker:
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
            clip_dir = root / "clips"
            other_dir = root / "other"
            clip_dir.mkdir()
            other_dir.mkdir()
            vid_a = clip_dir / "clip_a.avi"
            vid_b = clip_dir / "clip_b.avi"
            vid_c = other_dir / "clip_c.avi"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")

            for vid_p, shade in ((vid_a, 110), (vid_b, 140), (vid_c, 170)):
                writer = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (760, 360))
                self.assertTrue(writer.isOpened())
                try:
                    bgr = np.full((360, 760, 3), (shade, 140, 175), dtype=np.uint8)
                    for _ in range(10):
                        writer.write(bgr)
                finally:
                    writer.release()

            # Verify control rects fit within frame bounds without modifying small-frame behavior
            rects = {}
            annotate_demo_frame(
                np.zeros((360, 760, 3), dtype=np.uint8),
                None,
                {"status": "buffering", "bpm": None, "fps": 30.0, "buffer_sec": 1.0, "snr_db": None, "pulse_tail": None},
                show_controls=True,
                has_prev_next=True,
                button_rects=rects,
            )
            self.assertEqual(set(rects), {"prev", "next", "method", "open"})
            for x1, y1, x2, y2 in rects.values():
                self.assertGreater(x1, 410)
                self.assertLess(x2, 760)
                self.assertLess(y1, y2)

            mouse_cbs = []
            step_counter = [0]

            def fake_set_mouse(win, cb, param=None):
                mouse_cbs.append(cb)

            def fake_wait_key(delay):
                idx = step_counter[0]
                step_counter[0] += 1
                cb = mouse_cbs[-1]
                if idx == 0:
                    x1, y1, x2, y2 = rects["next"]
                    cb(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)
                    return -1
                if idx == 1:
                    x1, y1, x2, y2 = rects["method"]
                    cb(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)
                    return -1
                if idx == 2:
                    x1, y1, x2, y2 = rects["prev"]
                    cb(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)
                    return -1
                if idx == 3:
                    x1, y1, x2, y2 = rects["open"]
                    cb(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)
                    return -1
                return ord("q")

            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("webcam_demo.create_face_landmarker", return_value=StaticLandmarker()),
                patch("webcam_demo._pick_video_file_dialog", return_value=str(vid_c)),
                patch("webcam_demo.annotate_demo_frame", wraps=annotate_demo_frame) as spy_annotate,
                patch("cv2.imshow"),
                patch("cv2.setMouseCallback", side_effect=fake_set_mouse),
                patch("cv2.waitKey", side_effect=fake_wait_key),
                patch("cv2.destroyAllWindows"),
                redirect_stdout(io.StringIO()),
            ):
                run_webcam_demo(video_path=str(clip_dir), model_path=str(model_path), method="pos")

            observed = [
                (c.kwargs["clip_label"], c.kwargs["method"])
                for c in spy_annotate.call_args_list
            ]
            self.assertEqual(
                observed,
                [
                    ("[1/2] clip_a.avi", "pos"),
                    ("[2/2] clip_b.avi", "pos"),
                    ("[2/2] clip_b.avi", "chrom"),
                    ("[1/2] clip_a.avi", "chrom"),
                    ("[1/1] clip_c.avi", "chrom"),
                ],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
