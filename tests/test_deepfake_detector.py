"""Unit and integration tests for rPPG deepfake detector (deepfake_detector.py)."""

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
import warnings

import cv2
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rppg_core import extract_chrom, extract_multi_roi_rgb_signals, extract_video_rgb_signals
from deepfake_detector import (
    COHERENCE_FEATURE_NAMES,
    DETECTOR_FEATURE_NAMES,
    PIVOT_FEATURE_NAMES,
    SYNC_FEATURE_NAMES,
    _build_classifier_pipeline,
    build_matched_dfd_pairs,
    compute_coherence_features,
    compute_cross_roi_sync_features,
    compute_spectral_pivot_features,
    discover_dfd_dataset,
    discover_multicorpus_dataset,
    extract_video_window_features,
    get_multi_roi_video_signals,
    export_detector_from_roi_cache,
    load_detector_weights,
    parse_video_identity_metadata,
    roi_cache_dir_for_clip,
    run_deepfake_detector,
    save_detector_weights,
    save_multi_roi_cache,
    score_detector_weights,
    split_by_connected_identities,
    train_and_evaluate_detector,
)


def _synthesize_roi_pulse_video(
    duration_sec: float = 20.0,
    fs: float = 30.0,
    hr_bpm: float = 72.0,
    is_fake: bool = False,
    seed: int = 0,
) -> dict:
    """Create synthetic 3-ROI RGB traces modeling real vs. deepfake pulse behavior."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * fs))
    t = np.arange(n, dtype=np.float64) / fs
    f_hr = hr_bpm / 60.0

    # Base physiological reflectance changes (strongest on green, subtle RGB ratios)
    base_rgb = np.array([180.0, 145.0, 125.0], dtype=np.float64)
    pulse_vec = np.array([0.4, 1.8, 0.3], dtype=np.float64)

    out = {}
    if not is_fake:
        shared_pulse = np.sin(2.0 * np.pi * f_hr * t)
        for idx, name in enumerate(("forehead", "left_cheek", "right_cheek")):
            amp = 1.0 - 0.1 * idx
            motion = 0.08 * np.sin(2.0 * np.pi * 0.25 * t + idx)
            noise = rng.normal(0.0, 0.05, size=(n, 3))
            trace = (
                base_rgb[None, :]
                + (amp * shared_pulse)[:, None] * pulse_vec[None, :]
                + motion[:, None]
                + noise
            )
            out[name] = trace
    else:
        for idx, name in enumerate(("forehead", "left_cheek", "right_cheek")):
            if idx == 0:
                # Forehead unswapped, weak pulse + high noise
                local = 0.35 * np.sin(2.0 * np.pi * f_hr * t)
            else:
                # Swapped inner regions suffer decorrelated/flickering synthesis noise
                local = 0.4 * np.sin(2.0 * np.pi * (f_hr + 0.55 * idx) * t + idx * 2.1)
            high_freq_flicker = 0.35 * np.sin(2.0 * np.pi * (5.2 + idx) * t)
            noise = rng.normal(0.0, 0.45, size=(n, 3))
            trace = (
                base_rgb[None, :]
                + local[:, None] * pulse_vec[None, :]
                + high_freq_flicker[:, None] * np.array([0.5, 0.5, 0.5])[None, :]
                + noise
            )
            out[name] = trace

    out["fps"] = fs
    out["num_frames"] = n
    return out


class TestConnectedIdentitySplitting(unittest.TestCase):

    def test_transitive_components_stay_disjoint_across_folds(self):
        # Component 0: chain (A-B-C-D), plus 4 isolated components
        pairs = [
            ("A", "B"),
            ("B", "C"),
            ("C", "D"),
            ("E", "E"),
            ("E", "F"),
            ("G", "H"),
            ("I", "J"),
            ("K", "L"),
        ]
        folds = split_by_connected_identities(pairs, n_splits=5, seed=42)
        self.assertEqual(len(folds), 5)

        seen_test = []
        for train_idx, test_idx in folds:
            seen_test.extend(test_idx.tolist())
            train_ids = {id_ for i in train_idx for id_ in pairs[i]}
            test_ids = {id_ for i in test_idx for id_ in pairs[i]}
            self.assertEqual(train_ids & test_ids, set())

            # Component 0 indices {0, 1, 2} must always move together
            comp0_in_test = {0, 1, 2} & set(test_idx.tolist())
            self.assertIn(comp0_in_test, (set(), {0, 1, 2}))

        self.assertEqual(sorted(seen_test), list(range(len(pairs))))

    def test_invalid_split_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            split_by_connected_identities([], n_splits=5)

        with self.assertRaises(ValueError):
            split_by_connected_identities([("A", "B"), ("C", "D")], n_splits=3)

        with self.assertRaises(ValueError):
            split_by_connected_identities([("A", "B"), ("C", "D")], n_splits=1)


class TestDfdDatasetParsingAndMatching(unittest.TestCase):

    def test_parses_dfd_original_and_manipulated_paths(self):
        root = Path("/data/dfd_dataset")
        orig = parse_video_identity_metadata(
            root / "DFD_original sequences" / "01__exit_phone_room.mp4",
            dataset_root=root,
        )
        fake = parse_video_identity_metadata(
            root
            / "DFD_manipulated_sequences"
            / "DFD_manipulated_sequences"
            / "01_02__exit_phone_room__YVGY8LOK.mp4",
            dataset_root=root,
        )

        self.assertEqual(orig["label"], 0)
        self.assertEqual(orig["target_id"], "01")
        self.assertEqual(orig["source_id"], "01")
        self.assertEqual(orig["scene"], "exit_phone_room")

        self.assertEqual(fake["label"], 1)
        self.assertEqual(fake["target_id"], "01")
        self.assertEqual(fake["source_id"], "02")
        self.assertEqual(fake["scene"], "exit_phone_room")
        self.assertEqual(fake["clip_tag"], "YVGY8LOK")

    def test_parses_ffpp_target_source_and_matches_same_corpus_original(self):
        root = Path("/data/faceforensics_c23")
        original = parse_video_identity_metadata(
            root / "original_sequences" / "youtube" / "c23" / "videos" / "003.mp4",
            dataset_root=root,
        )
        fake = parse_video_identity_metadata(
            root / "manipulated_sequences" / "FaceSwap" / "c23" / "videos" / "003_017.mp4",
            dataset_root=root,
        )

        self.assertEqual(original["corpus"], "FF++")
        self.assertEqual(original["match_key"], "003")
        self.assertEqual(original["scene"], "003")
        self.assertEqual(fake["corpus"], "FF++")
        self.assertEqual(fake["target_id"], "003")
        self.assertEqual(fake["source_id"], "017")
        self.assertEqual(fake["match_key"], "003")
        self.assertEqual(fake["clip_tag"], "FaceSwap")

    def test_multicorpus_loader_prefixes_ids_and_keeps_matching_isolated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd = root / "dfd_dataset"
            ffpp = root / "faceforensics_c23"
            dfd_original = dfd / "DFD_original sequences"
            dfd_fake = dfd / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            ffpp_original = ffpp / "original_sequences" / "youtube" / "c23" / "videos"
            ffpp_fake = ffpp / "manipulated_sequences" / "FaceSwap" / "c23" / "videos"
            for folder in (dfd_original, dfd_fake, ffpp_original, ffpp_fake):
                folder.mkdir(parents=True)
            (dfd_original / "003__talking.mp4").write_bytes(b"d-real")
            (dfd_fake / "003_017__talking__HASH.mp4").write_bytes(b"d-fake")
            (ffpp_original / "003.mp4").write_bytes(b"f-real")
            (ffpp_fake / "003_017.mp4").write_bytes(b"f-fake")
            c40_original = ffpp_original.parent.parent / "c40" / "videos"
            c40_original.mkdir(parents=True)
            (c40_original / "003.mp4").write_bytes(b"low-quality-copy")
            ubfc = dfd / "ubfc_rppg" / "subject1"
            ubfc.mkdir(parents=True)
            (ubfc / "vid.avi").write_bytes(b"heart-rate-only")

            clips = discover_multicorpus_dataset(dfd, ffpp)
            self.assertEqual(len(clips), 4)
            self.assertEqual({clip["corpus"] for clip in clips}, {"DFD", "FF++"})
            self.assertEqual(
                {clip["target_id"] for clip in clips}, {"dfd_003", "ffpp_003"}
            )
            self.assertEqual(
                {clip["source_id"] for clip in clips},
                {"dfd_003", "dfd_017", "ffpp_003", "ffpp_017"},
            )
            selected, stats = build_matched_dfd_pairs(clips, max_pairs=2, n_splits=2, seed=3)
            self.assertEqual(stats["num_pairs"], 2)
            self.assertEqual({clip["corpus"] for clip in selected}, {"DFD", "FF++"})
            self.assertEqual(stats["selected_components"], 2)
            for real, fake in zip(selected[::2], selected[1::2]):
                self.assertEqual((real["label"], fake["label"]), (0, 1))
                self.assertEqual(real["corpus"], fake["corpus"])
                self.assertEqual(real["match_key"], fake["match_key"])
                self.assertEqual(real["scene"], fake["scene"])
                self.assertTrue(real["video_id"].startswith(("dfd/", "ffpp/")))
            for train, test in split_by_connected_identities(selected, n_splits=2):
                train_ids = {selected[i][key] for i in train for key in ("source_id", "target_id")}
                test_ids = {selected[i][key] for i in test for key in ("source_id", "target_id")}
                self.assertFalse(train_ids & test_ids)
            dfd_clip = next(clip for clip in selected if clip["corpus"] == "DFD")
            ffpp_clip = next(clip for clip in selected if clip["corpus"] == "FF++" and clip["label"] == 1)
            self.assertEqual(roi_cache_dir_for_clip(root / "cache", dfd_clip), root / "cache")
            self.assertEqual(roi_cache_dir_for_clip(root / "cache", ffpp_clip), root / "cache" / "ffpp" / "faceswap")

    def test_matching_cannot_substitute_a_real_from_another_corpus(self):
        # These records deliberately collide on every matching field except
        # corpus; identity namespacing alone must not be the matching control.
        real = dict(video_id="real", label=0, source_id="003", target_id="003", scene="003", corpus="DFD")
        fake = dict(video_id="fake", label=1, source_id="017", target_id="003", scene="003", corpus="FF++")
        with self.assertRaisesRegex(RuntimeError, "No matched"):
            build_matched_dfd_pairs([real, fake], n_splits=2)

    def test_requested_corpus_requires_its_own_matched_c23_clips(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = (
                "DFD_original sequences/003__talking.mp4",
                "DFD_manipulated_sequences/003_017__talking__TAG.mp4",
                "original_sequences/youtube/c40/videos/003.mp4",
                "manipulated_sequences/FaceSwap/c40/videos/003_017.mp4",
            )
            for name in paths:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"clip")
            # A common root can contain both corpora, but c40 cannot satisfy
            # an explicitly requested FF++ c23 evaluation.
            with self.assertRaisesRegex(RuntimeError, r"No matched FF\+\+ c23"):
                discover_multicorpus_dataset(root, root)
            original = root / "original_sequences/youtube/c23/videos/003.mp4"
            fake = root / "manipulated_sequences/FaceSwap/c23/videos/004_017.mp4"
            for path in (original, fake):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"clip")
            with self.assertRaisesRegex(RuntimeError, r"No matched FF\+\+ c23"):
                discover_multicorpus_dataset(root, root)
            fake.with_name("003_017.mp4").write_bytes(b"matched")
            clips = discover_multicorpus_dataset(root, root)
            self.assertEqual({clip["corpus"] for clip in clips}, {"DFD", "FF++"})
            self.assertEqual(len({clip["video_id"] for clip in clips}), len(clips))
            self.assertTrue(all("c40" not in clip["video_id"] for clip in clips))

    def test_dataset_parent_name_does_not_change_labels_and_missing_roots_fail(self):
        root = Path("/fake-workspace/faceforensics_c23")
        original = parse_video_identity_metadata(root / "original_sequences/youtube/c23/videos/003.mp4", root)
        self.assertEqual(original["label"], 0)
        self.assertIsNone(parse_video_identity_metadata(root / "ubfc_rppg/subject1/vid.avi", root))
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                discover_multicorpus_dataset(Path(tmpdir) / "missing")
        with self.assertRaises(ValueError):
            discover_multicorpus_dataset()

    def test_dense_dfd_graph_partitions_into_disjoint_folds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = root / "DFD_original sequences"
            fake_dir = root / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            orig_dir.mkdir(parents=True)
            fake_dir.mkdir(parents=True)

            actors = [f"{i:02d}" for i in range(1, 16)]
            scenes = ["exit_phone_room", "kitchen_still"]
            for actor in actors:
                for scene in scenes:
                    (orig_dir / f"{actor}__{scene}.mp4").write_bytes(b"real")
                    for other in actors:
                        if other != actor:
                            (
                                fake_dir / f"{actor}_{other}__{scene}__HASH.mp4"
                            ).write_bytes(b"fake")

            clips = discover_dfd_dataset(root)
            selected, stats = build_matched_dfd_pairs(
                clips, max_pairs=20, n_splits=5, seed=7
            )

            self.assertGreaterEqual(stats["selected_components"], 5)
            reals = [c for c in selected if c["label"] == 0]
            fakes = [c for c in selected if c["label"] == 1]
            self.assertEqual(len(reals), len(fakes))

            folds = split_by_connected_identities(selected, n_splits=5, seed=7)
            for train_idx, test_idx in folds:
                train_ids = {
                    id_
                    for i in train_idx
                    for id_ in (selected[i]["source_id"], selected[i]["target_id"])
                }
                test_ids = {
                    id_
                    for i in test_idx
                    for id_ in (selected[i]["source_id"], selected[i]["target_id"])
                }
                self.assertEqual(train_ids & test_ids, set())

    def test_scene_priority_prefers_talking_scenes_over_exit_scenes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = root / "DFD_original sequences"
            fake_dir = root / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            orig_dir.mkdir(parents=True)
            fake_dir.mkdir(parents=True)

            actors = [f"{i:02d}" for i in range(1, 11)]
            for idx, actor in enumerate(actors):
                other = actors[idx ^ 1]
                for scene in ("exit_phone_room", "talking_angry_couch"):
                    (orig_dir / f"{actor}__{scene}.mp4").write_bytes(b"real")
                    (fake_dir / f"{actor}_{other}__{scene}__HASH.mp4").write_bytes(b"fake")

            clips = discover_dfd_dataset(root)
            selected, _ = build_matched_dfd_pairs(clips, max_pairs=5, n_splits=5, seed=42)
            self.assertEqual(len(selected), 10)
            self.assertTrue(all(c["scene"] == "talking_angry_couch" for c in selected))


class TestWelchCoherenceAndPivotFeatures(unittest.TestCase):

    def test_coherence_distinguishes_synced_pulse_from_noise(self):
        fs = 30.0
        t = np.arange(300, dtype=np.float64) / fs
        rng = np.random.default_rng(123)

        s1 = np.sin(2.0 * np.pi * 1.2 * t) + 0.05 * rng.normal(size=len(t))
        s2 = np.sin(2.0 * np.pi * 1.2 * t + 0.15) + 0.05 * rng.normal(size=len(t))
        synced = compute_coherence_features(s1, s2, fs=fs)

        n1 = rng.normal(size=len(t))
        n2 = rng.normal(size=len(t))
        uncorr = compute_coherence_features(n1, n2, fs=fs)

        self.assertEqual(synced.shape, (6,))
        self.assertTrue(np.all(np.isfinite(synced)))
        self.assertGreater(synced[1], 0.85)  # cardiac_max
        self.assertGreater(synced[2], 0.85)  # cardiac_csd_peak_coh
        self.assertGreater(synced[0], uncorr[0] + 0.2)
        self.assertLess(uncorr[0], 0.55)

        flat_feats = compute_coherence_features(np.zeros(120), s1[:120], fs=fs)
        np.testing.assert_allclose(flat_feats, 0.0)

    def test_coherence_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compute_coherence_features(np.ones(20), np.ones(20), fs=30.0)
        with self.assertRaises(ValueError):
            compute_coherence_features(np.ones(100), np.ones(80), fs=30.0)
        bad = np.ones(100)
        bad[10] = np.nan
        with self.assertRaises(ValueError):
            compute_coherence_features(bad, np.ones(100), fs=30.0)

    def test_spectral_pivot_features_reflect_cardiac_peak(self):
        fs = 30.0
        t = np.arange(300, dtype=np.float64) / fs
        rng = np.random.default_rng(99)
        clean_pulse = np.sin(2.0 * np.pi * 1.25 * t) + 0.05 * rng.normal(size=len(t))
        white_noise = rng.normal(size=len(t))

        p_clean = compute_spectral_pivot_features(clean_pulse, fs=fs)
        p_noise = compute_spectral_pivot_features(white_noise, fs=fs)

        self.assertEqual(p_clean.shape, (7,))
        self.assertGreater(p_clean[0], p_noise[0])  # stronger [0.7, 1.5] Hz band ratio
        self.assertLess(p_clean[4], p_noise[4])     # lower cardiac spectral entropy
        self.assertGreater(p_clean[5], p_noise[5])  # higher PAPR
        self.assertLess(p_clean[6], p_noise[6])     # lower broadband entropy

    def test_cross_roi_sync_and_broadband_chrom_preserve_residual_band(self):
        fs = 30.0
        t = np.arange(300, dtype=np.float64) / fs
        rng = np.random.default_rng(55)
        s1 = np.sin(2.0 * np.pi * 1.2 * t)
        s2 = np.sin(2.0 * np.pi * 1.2 * t + 0.1)
        synced = compute_cross_roi_sync_features(s1, s2, fs=fs)
        uncorr = compute_cross_roi_sync_features(rng.normal(size=len(t)), rng.normal(size=len(t)), fs=fs)
        self.assertEqual(synced.shape, (4,))
        self.assertGreater(synced[0], 0.90)  # PLV
        self.assertLess(uncorr[0], 0.45)

        rgb = _synthesize_roi_pulse_video(duration_sec=10.0, fs=fs, is_fake=True, seed=5)["left_cheek"]
        c_narrow = extract_chrom(rgb, fs=fs, low_hz=0.7, high_hz=3.0, filter_chrom_components=True)
        c_broad = extract_chrom(rgb, fs=fs, low_hz=0.7, high_hz=12.0, filter_chrom_components=False)
        freqs = np.fft.rfftfreq(len(c_narrow), 1.0 / fs)
        hf_narrow = float(np.sum(np.abs(np.fft.rfft(c_narrow))[freqs > 3.5] ** 2))
        hf_broad = float(np.sum(np.abs(np.fft.rfft(c_broad))[freqs > 3.5] ** 2))
        self.assertGreater(hf_broad, hf_narrow * 10.0)

    def test_window_feature_extraction_interpolates_small_gaps_and_skips_dropout(self):
        real_rois = _synthesize_roi_pulse_video(duration_sec=22.0, fs=30.0, is_fake=False, seed=1)
        # Small 3-frame gap inside first window (recoverable)
        real_rois["forehead"][40:43, :] = np.nan
        # Complete face loss in tail window (should be skipped without crashing)
        real_rois["left_cheek"][-200:, :] = np.nan

        x_coh, x_piv = extract_video_window_features(real_rois, window_sec=10.0, step_sec=5.0)
        self.assertEqual(
            x_coh.shape[1], len(COHERENCE_FEATURE_NAMES) + len(SYNC_FEATURE_NAMES)
        )
        self.assertEqual(x_piv.shape[1], len(PIVOT_FEATURE_NAMES))
        self.assertGreaterEqual(len(x_coh), 2)
        self.assertEqual(len(x_coh), len(x_piv))

    def test_fallback_scan_recovers_isolated_frontal_segment(self):
        # 15s clip @ 24fps where only [3.0s .. 10.5s] (7.5s) is valid (< 8s standard window)
        rois = _synthesize_roi_pulse_video(duration_sec=15.0, fs=24.0, is_fake=False, seed=8)
        for name in ("forehead", "left_cheek", "right_cheek"):
            rois[name][:72, :] = np.nan
            rois[name][252:, :] = np.nan

        x_coh, x_piv = extract_video_window_features(rois, window_sec=8.0, step_sec=4.0)
        self.assertGreaterEqual(len(x_coh), 1)
        self.assertEqual(len(x_coh), len(x_piv))


class TestDetectorTrainingAndVoting(unittest.TestCase):

    def test_train_and_evaluate_with_synthetic_real_vs_fake_rois(self):
        X_list, X_comb_list, y_list, pairs, video_ids = [], [], [], [], []
        for comp_idx in range(6):
            target_id = f"T{comp_idx:02d}"
            source_id = f"S{comp_idx:02d}"
            for label, src in ((0, target_id), (1, source_id)):
                rois = _synthesize_roi_pulse_video(
                    duration_sec=20.0,
                    fs=30.0,
                    hr_bpm=65.0 + 4.0 * comp_idx,
                    is_fake=bool(label),
                    seed=100 * comp_idx + label,
                )
                x_c, x_p = extract_video_window_features(rois, window_sec=10.0, step_sec=5.0)
                vid = f"{target_id}_{src}_{label}"
                n_w = len(x_c)
                X_list.append(x_c)
                X_comb_list.append(np.hstack([x_c, x_p]))
                y_list.append(np.full(n_w, label, dtype=np.int64))
                pairs.extend([{"source_id": src, "target_id": target_id, "label": label}] * n_w)
                video_ids.extend([vid] * n_w)

        X_coh = np.vstack(X_list)
        y = np.concatenate(y_list)

        res = train_and_evaluate_detector(
            X_coh, y, pairs, video_ids=video_ids, n_splits=5, seed=42, model_type="logreg"
        )
        self.assertTrue(res["gate_passed"])
        self.assertGreaterEqual(res["video_roc_auc"], 0.85)
        self.assertEqual(res["num_videos"], 12)
        self.assertGreaterEqual(len(res["true_positive_fakes"]), 4)

    def test_rejects_inconsistent_video_labels_and_bad_arrays(self):
        X = np.ones((4, 3))
        y = np.array([0, 1, 0, 1])
        pairs = [("A", "A"), ("A", "A"), ("B", "B"), ("B", "B")]
        with self.assertRaises(ValueError):
            train_and_evaluate_detector(
                X, y, pairs, video_ids=["v1", "v1", "v2", "v2"], n_splits=2
            )

        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            train_and_evaluate_detector(X_nan, y, [("A", "A"), ("B", "B"), ("C", "C"), ("D", "D")], n_splits=2)


class TestSvmProbabilityCalibration(unittest.TestCase):

    @staticmethod
    def _features(negative_count=24, positive_count=24):
        rng = np.random.default_rng(64)
        y = np.concatenate([np.zeros(negative_count, dtype=np.int64), np.ones(positive_count, dtype=np.int64)])
        X = rng.normal(scale=0.4, size=(len(y), 4)) + (y * 2 - 1)[:, None]
        return X, y

    def test_rbf_and_linear_aliases_fit_valid_probabilities_without_futurewarnings(self):
        X, y = self._features()
        for kind in ("svm", "svm_rbf", "rbf_svm", "svm_linear", "linear_svm"):
            with self.subTest(model_type=kind), warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                pipeline = _build_classifier_pipeline(kind, seed=21).fit(X, y)
                probabilities = pipeline.predict_proba(X)
                classifier = pipeline.named_steps["clf"]
                self.assertIsInstance(classifier, CalibratedClassifierCV)
                self.assertEqual(classifier.cv, 3)
                self.assertEqual(classifier.method, "sigmoid")
                self.assertIs(classifier.ensemble, False)
                self.assertEqual(len(classifier.calibrated_classifiers_), 1)
                kernel = "linear" if "linear" in kind else "rbf"
                self.assertEqual(classifier.estimator.kernel, kernel)
                np.testing.assert_array_equal(pipeline.classes_, [0, 1])
                self.assertEqual(probabilities.shape, (len(y), 2))
                self.assertTrue(np.all(np.isfinite(probabilities)))
                self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)
                self.assertGreater(float(np.mean(probabilities[y == 1, 1])), 0.8)
                self.assertLess(float(np.mean(probabilities[y == 0, 1])), 0.2)

    def test_two_minority_samples_use_two_fold_calibration(self):
        for negative_count, positive_count in ((2, 8), (8, 2), (2, 2)):
            X, y = self._features(negative_count, positive_count)
            with self.subTest(counts=(negative_count, positive_count)), warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                pipeline = _build_classifier_pipeline("svm_rbf", seed=21, y_train=y).fit(X, y)
                self.assertEqual(pipeline.named_steps["clf"].cv, 2)
                probabilities = pipeline.predict_proba(X)
                self.assertTrue(np.all(np.isfinite(probabilities)))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)

    def test_single_minority_sample_uses_regularized_logreg_without_in_sample_calibration(self):
        for counts in ((1, 8), (8, 1), (1, 1)):
            X, y = self._features(*counts)
            with self.subTest(counts=counts), warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                pipeline = _build_classifier_pipeline("svm_linear", seed=21, y_train=y).fit(X, y)
                baseline = _build_classifier_pipeline("logreg", seed=21).fit(X, y)
                self.assertIsInstance(pipeline.named_steps["clf"], LogisticRegression)
                np.testing.assert_allclose(pipeline.predict_proba(X), baseline.predict_proba(X), rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "two training classes"):
            _build_classifier_pipeline("svm_rbf", seed=21, y_train=np.zeros(4, dtype=np.int64))

    def test_identity_disjoint_folds_use_only_training_counts_and_report_actual_classifiers(self):
        for components, expected_cv in ((2, None), (3, 2), (5, 3)):
            with self.subTest(components=components), warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                X, y = self._features(components, components)
                pairs = [(f"T{i}", f"T{i}") for i in range(components)]
                pairs += [(f"S{i}", f"T{i}") for i in range(components)]
                expected_splits = split_by_connected_identities(pairs, n_splits=components, seed=21)
                with patch("deepfake_detector._build_classifier_pipeline", wraps=_build_classifier_pipeline) as build:
                    result = train_and_evaluate_detector(
                        X, y, pairs, n_splits=components, seed=21, model_type="svm_rbf"
                    )
                # Singleton fallbacks also call the logistic factory; inspect SVM calls only.
                svm_calls = [call for call in build.call_args_list if call.args[0] == "svm_rbf"]
                self.assertEqual(len(svm_calls), components)
                for call, (train_idx, test_idx) in zip(svm_calls, expected_splits):
                    np.testing.assert_array_equal(call.kwargs["y_train"], y[train_idx])
                    train_ids = {identity for idx in train_idx for identity in pairs[idx]}
                    test_ids = {identity for idx in test_idx for identity in pairs[idx]}
                    self.assertFalse(train_ids & test_ids)
                self.assertEqual(result["model_type"], "svm_rbf")
                self.assertEqual(result["num_windows"], len(y))
                self.assertEqual(len(result["fold_classifiers"]), components)
                for fold in result["fold_classifiers"]:
                    self.assertEqual(fold["calibration_cv"], expected_cv)
                    if expected_cv is None:
                        self.assertEqual(fold["classifier"], "logreg")
                        self.assertIn("one minority-class training sample", fold["fallback_reason"])
                    else:
                        self.assertEqual(fold["classifier"], "calibrated_svc")
                        self.assertEqual(fold["calibration_method"], "sigmoid")
                        self.assertIsNone(fold["fallback_reason"])
                self.assertTrue(all(np.isfinite(row["mean_prob"]) for row in result["video_predictions"]))
                json.dumps(result, allow_nan=False)

    def test_seeded_calibration_is_reproducible_and_pipeline_is_cloneable(self):
        X, y = self._features()
        pipeline = _build_classifier_pipeline("svm_rbf", seed=21, y_train=y)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            first = pipeline.fit(X, y).predict_proba(X)
            second = clone(pipeline).fit(X, y).predict_proba(X)
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)

    def test_older_calibrator_without_ensemble_parameter_fits(self):
        class LegacyCalibrator(CalibratedClassifierCV):
            def __init__(self, base_estimator=None, *, method="sigmoid", cv=None):
                self.base_estimator = base_estimator
                super().__init__(estimator=base_estimator, method=method, cv=cv, ensemble=True)

        class TransitionalCalibrator(CalibratedClassifierCV):
            def __init__(self, base_estimator="deprecated", *, estimator=None, method="sigmoid", cv=None, ensemble=True):
                self.base_estimator = base_estimator
                if base_estimator != "deprecated":
                    warnings.warn("base_estimator is deprecated; use estimator", FutureWarning)
                super().__init__(estimator=estimator, method=method, cv=cv, ensemble=ensemble)

        X, y = self._features()
        for calibrator, expected_models in ((LegacyCalibrator, 3), (TransitionalCalibrator, 1)):
            with self.subTest(calibrator=calibrator.__name__), warnings.catch_warnings(), patch(
                "deepfake_detector.CalibratedClassifierCV", calibrator
            ):
                warnings.simplefilter("error", FutureWarning)
                pipeline = _build_classifier_pipeline("svm_rbf", seed=21, y_train=y).fit(X, y)
                probabilities = pipeline.predict_proba(X)
            self.assertIsInstance(pipeline.named_steps["clf"], calibrator)
            self.assertEqual(len(pipeline.named_steps["clf"].calibrated_classifiers_), expected_models)
            self.assertTrue(np.all(np.isfinite(probabilities)))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)


class TestPortableDetectorWeights(unittest.TestCase):

    def test_json_scores_match_sklearn_to_1e_10_including_constant_features(self):
        from deepfake_detector import _build_classifier_pipeline

        rng = np.random.default_rng(91)
        X = rng.normal(size=(100, 51)) * np.linspace(0.01, 50.0, 51) + 30.0
        X[:, 4] = 7.0  # StandardScaler represents a zero-variance column with scale=1.
        y = np.tile([0, 1], 50)
        pipeline = _build_classifier_pipeline("logreg", seed=42).fit(X, y)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "models" / "dfd_detector.json"
            save_detector_weights(pipeline, path)
            weights = load_detector_weights(path)
            self.assertEqual(weights["feature_names"], list(DETECTOR_FEATURE_NAMES))
            np.testing.assert_allclose(
                score_detector_weights(X, weights), pipeline.predict_proba(X)[:, 1],
                atol=1e-10, rtol=0,
            )
            np.testing.assert_allclose(
                score_detector_weights(X[3], weights), pipeline.predict_proba(X[3:4])[:, 1],
                atol=1e-10, rtol=0,
            )
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            weights["classifier"]["intercept"] = 1000.0
            self.assertTrue(np.all(np.isfinite(score_detector_weights(X, weights))))

    def test_rejects_wrong_models_features_and_corrupt_weights(self):
        from copy import deepcopy
        from deepfake_detector import _build_classifier_pipeline

        rng = np.random.default_rng(7)
        X = rng.normal(size=(20, 51))
        y = np.tile([0, 1], 10)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "weights.json"
            with self.assertRaises(ValueError):
                save_detector_weights(_build_classifier_pipeline("logreg", 42), path)
            with self.assertRaises(ValueError):
                save_detector_weights(_build_classifier_pipeline("svm_rbf", 42), path)
            pipeline = _build_classifier_pipeline("logreg", 42).fit(X, y)
            weights = save_detector_weights(pipeline, path)
            for broken in (np.ones((1, 50)), np.full((1, 51), np.nan)):
                with self.assertRaises(ValueError):
                    score_detector_weights(broken, weights)
            corruptions = [
                ("feature_names", list(reversed(weights["feature_names"]))),
                ("classes", [1, 0]), ("schema_version", 99),
                ("scaler", {"mean": [0.0] * 51, "scale": [0.0] * 51}),
                ("classifier", {"coef": [0.0] * 50, "intercept": 0.0}),
            ]
            for key, value in corruptions:
                bad = deepcopy(weights)
                bad[key] = value
                with self.subTest(field=key), self.assertRaises(ValueError):
                    score_detector_weights(X, bad)

    def test_export_from_matched_roi_caches_uses_identity_disjoint_evaluation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "m2_roi_signals"
            for idx in range(3):
                for label in (0, 1):
                    stem = f"T{idx}__kitchen_still" if label == 0 else f"T{idx}_S{idx}__kitchen_still__HASH"
                    rois = _synthesize_roi_pulse_video(
                        duration_sec=8.0, fs=20.0, is_fake=bool(label), seed=idx * 10 + label
                    )
                    save_multi_roi_cache(cache / f"{stem}_{idx * 2 + label:016x}.npz", 1000 + idx, rois)
            # A UBFC cache and an unrelated result file cannot enter the detector split.
            np.savez(cache / "7c425f267ed58878.npz", cache_version=3)
            np.savez(cache / "LEGACY__kitchen_still_ffffffffffffffff.npz", cache_version=1)
            path = Path(tmpdir) / "models" / "dfd_detector.json"
            with patch("deepfake_detector.split_by_connected_identities", wraps=split_by_connected_identities) as splitting:
                result = export_detector_from_roi_cache(cache, path, n_splits=3)
            self.assertEqual(result["num_videos"], 6)
            self.assertEqual(splitting.call_count, 1)
            training = load_detector_weights(path)["training"]
            self.assertEqual(training["corpus"], "DFD")
            self.assertEqual(training["n_splits"], 3)
            self.assertEqual(training["benchmark_decision_threshold"], 0.50)
            self.assertEqual(training["ui_decision_threshold"], 0.65)


class TestRunDetectorIntegration(unittest.TestCase):

    def test_run_deepfake_detector_end_to_end_mocked_video_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dfd_dir = root / "dfd_dataset"
            orig_dir = dfd_dir / "DFD_original sequences"
            fake_dir = dfd_dir / "DFD_manipulated_sequences" / "DFD_manipulated_sequences"
            orig_dir.mkdir(parents=True)
            fake_dir.mkdir(parents=True)

            actors = [f"{i:02d}" for i in range(1, 13)]
            for idx, actor in enumerate(actors):
                (orig_dir / f"{actor}__kitchen_still.mp4").write_bytes(b"orig")
                other = actors[(idx + 1) % len(actors)] if idx % 2 == 0 else actors[(idx - 1) % len(actors)]
                (fake_dir / f"{actor}_{other}__kitchen_still__HASH.mp4").write_bytes(b"fake")

            def fake_extractor(video_path, model_path, cache_dir=None, max_seconds=20.0, target_height=720):
                p = Path(video_path)
                is_fake = "DFD_manipulated_sequences" in p.parts
                actor_num = int(p.stem.split("_")[0])
                return _synthesize_roi_pulse_video(
                    duration_sec=20.0,
                    fs=30.0,
                    hr_bpm=64.0 + 3.0 * actor_num,
                    is_fake=is_fake,
                    seed=actor_num * 10 + int(is_fake),
                )

            results_file = root / "detector_results.json"
            with patch("deepfake_detector.get_multi_roi_video_signals", side_effect=fake_extractor):
                with redirect_stdout(io.StringIO()):
                    summary = run_deepfake_detector(
                        dataset_root=str(dfd_dir),
                        model_path=str(root / "dummy.task"),
                        cache_dir=str(root / "cache"),
                        results_path=str(results_file),
                        max_pairs=12,
                        n_splits=5,
                        seed=42,
                    )

            self.assertTrue(summary["gate_passed"])
            self.assertGreaterEqual(summary["best_video_roc_auc"], 0.85)
            self.assertTrue(results_file.is_file())
            saved = json.loads(results_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["gate_passed"], True)
            self.assertGreater(len(saved["true_positive_fakes"]), 0)


def build_mock_face_landmarks():
    """Return synthetic 478 MediaPipe landmarks with realistic facial contours."""
    pts = np.full((478, 2), 0.5, dtype=np.float64)
    oval = [
        (10, (0.50, 0.14)), (338, (0.60, 0.16)), (297, (0.68, 0.21)),
        (332, (0.74, 0.28)), (284, (0.77, 0.36)), (251, (0.79, 0.43)),
        (389, (0.80, 0.48)), (356, (0.80, 0.52)), (454, (0.79, 0.56)),
        (323, (0.76, 0.65)), (361, (0.72, 0.72)), (288, (0.68, 0.78)),
        (397, (0.63, 0.82)), (365, (0.58, 0.85)), (379, (0.55, 0.87)),
        (378, (0.53, 0.88)), (400, (0.51, 0.88)), (377, (0.505, 0.88)),
        (152, (0.50, 0.88)), (148, (0.495, 0.88)), (176, (0.49, 0.88)),
        (149, (0.47, 0.88)), (150, (0.45, 0.87)), (136, (0.42, 0.85)),
        (172, (0.37, 0.82)), (58, (0.32, 0.78)), (132, (0.28, 0.72)),
        (93, (0.24, 0.65)), (234, (0.21, 0.56)), (127, (0.20, 0.48)),
        (162, (0.21, 0.40)), (21, (0.23, 0.32)), (54, (0.26, 0.28)),
        (103, (0.31, 0.22)), (67, (0.37, 0.18)), (109, (0.43, 0.15)),
    ]
    forehead_lower = [
        (71, (0.31, 0.33)), (68, (0.36, 0.32)), (104, (0.41, 0.31)),
        (69, (0.46, 0.31)), (108, (0.50, 0.31)), (337, (0.55, 0.31)),
        (299, (0.61, 0.32)), (333, (0.69, 0.33)),
    ]
    right_eye = [
        (33, (0.34, 0.42)), (7, (0.35, 0.43)), (163, (0.365, 0.435)),
        (144, (0.375, 0.44)), (145, (0.385, 0.44)), (153, (0.40, 0.44)),
        (154, (0.415, 0.435)), (155, (0.425, 0.425)), (133, (0.43, 0.42)),
        (173, (0.425, 0.41)), (157, (0.41, 0.405)), (158, (0.398, 0.40)),
        (159, (0.385, 0.40)), (160, (0.37, 0.402)), (161, (0.355, 0.408)),
        (246, (0.345, 0.415)),
    ]
    left_eye = [
        (362, (0.57, 0.42)), (382, (0.575, 0.43)), (381, (0.585, 0.435)),
        (380, (0.60, 0.44)), (374, (0.615, 0.44)), (373, (0.63, 0.438)),
        (390, (0.645, 0.432)), (249, (0.655, 0.425)), (263, (0.66, 0.42)),
        (466, (0.652, 0.41)), (388, (0.64, 0.404)), (387, (0.628, 0.40)),
        (386, (0.615, 0.40)), (385, (0.60, 0.402)), (384, (0.585, 0.408)),
        (398, (0.575, 0.414)),
    ]
    right_brow = [
        (70, (0.33, 0.37)), (63, (0.355, 0.36)), (105, (0.385, 0.355)),
        (66, (0.415, 0.36)), (107, (0.44, 0.368)), (55, (0.44, 0.378)),
        (65, (0.415, 0.373)), (52, (0.385, 0.37)), (53, (0.355, 0.373)),
        (46, (0.33, 0.38)),
    ]
    left_brow = [
        (336, (0.56, 0.368)), (296, (0.585, 0.36)), (334, (0.615, 0.355)),
        (293, (0.645, 0.36)), (300, (0.67, 0.37)), (276, (0.67, 0.38)),
        (283, (0.645, 0.373)), (282, (0.615, 0.37)), (295, (0.585, 0.373)),
        (285, (0.56, 0.378)),
    ]
    outer_lips = [
        (61, (0.41, 0.73)), (185, (0.43, 0.715)), (40, (0.455, 0.708)),
        (39, (0.475, 0.705)), (37, (0.49, 0.704)), (0, (0.50, 0.705)),
        (267, (0.51, 0.704)), (269, (0.525, 0.705)), (270, (0.545, 0.708)),
        (409, (0.57, 0.715)), (291, (0.59, 0.73)), (375, (0.57, 0.745)),
        (321, (0.545, 0.752)), (405, (0.525, 0.755)), (314, (0.51, 0.756)),
        (17, (0.50, 0.756)), (84, (0.49, 0.756)), (181, (0.475, 0.755)),
        (91, (0.455, 0.752)), (146, (0.43, 0.745)), (13, (0.50, 0.72)),
        (14, (0.50, 0.74)),
    ]
    nose = [(327, (0.55, 0.55)), (98, (0.45, 0.55))]

    for idx, coord in (
        oval + forehead_lower + right_eye + left_eye + right_brow + left_brow + outer_lips + nose
    ):
        pts[idx] = coord
    return [SimpleNamespace(x=float(x), y=float(y)) for x, y in pts]


class TestMultiRoiExtractionAndCache(unittest.TestCase):

    @staticmethod
    def _mock_face_landmarks():
        return build_mock_face_landmarks()

    def test_extract_multi_roi_and_disk_cache_roundtrip(self):
        landmarks_frame = self._mock_face_landmarks()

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
            video_path = root / "clip.avi"
            model_path = root / "dummy.task"
            model_path.write_bytes(b"model")
            cache_dir = root / "m2_cache"

            # Write a tiny 5-frame 240x320 solid-color AVI video
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                bgr = np.full((240, 320, 3), (110, 140, 170), dtype=np.uint8)
                for _ in range(5):
                    writer.write(bgr)
            finally:
                writer.release()

            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("rppg_core.create_face_landmarker", return_value=FakeLandmarker()),
            ):
                first = get_multi_roi_video_signals(
                    video_path, model_path, cache_dir=cache_dir, max_seconds=5.0, target_height=240
                )

            self.assertFalse(first["from_cache"])
            self.assertEqual(first["num_frames"], 5)
            for roi in ("forehead", "left_cheek", "right_cheek"):
                self.assertEqual(first[roi].shape, (5, 3))
                self.assertTrue(np.all(np.isfinite(first[roi])))

            # Second load must hit cache without calling extract_multi_roi_rgb_signals
            with patch(
                "deepfake_detector.extract_multi_roi_rgb_signals",
                side_effect=AssertionError("Expected cache hit"),
            ):
                second = get_multi_roi_video_signals(
                    video_path, model_path, cache_dir=cache_dir, max_seconds=5.0, target_height=240
                )
            self.assertTrue(second["from_cache"])
            np.testing.assert_allclose(first["forehead"], second["forehead"])

            # Direct call to rppg_core.extract_multi_roi_rgb_signals also respects max_frames
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("rppg_core.create_face_landmarker", return_value=FakeLandmarker()),
            ):
                direct = extract_multi_roi_rgb_signals(
                    str(video_path), str(model_path), max_frames=3, target_height=None
                )
            self.assertEqual(direct["num_frames"], 3)

            # Verify extract_video_rgb_signals returns expected shape & cheek mean
            with (
                patch.dict(sys.modules, {"mediapipe": fake_mp}),
                patch("rppg_core.create_face_landmarker", return_value=FakeLandmarker()),
            ):
                raw_rgb, smoothed_rgb, raw_mot, smooth_mot, fps = extract_video_rgb_signals(
                    str(video_path), str(model_path)
                )
            self.assertEqual(raw_rgb.shape, (5, 3))
            self.assertEqual(smoothed_rgb.shape, (5, 3))
            self.assertAlmostEqual(fps, 30.0)
            np.testing.assert_allclose(
                smoothed_rgb[:3],
                0.5 * (direct["left_cheek"] + direct["right_cheek"]),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
