"""Tests for the separately versioned spoof-aware detector features and evaluation."""

from __future__ import annotations

from pathlib import Path
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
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

from deepfake_detector import DETECTOR_FEATURE_NAMES, extract_video_window_features
from forensics_benchmark import generate_benchmark_plots
from spoof_defense import (
    SPOOF_DEFENSE_CACHE_VERSION,
    SPOOF_DEFENSE_FEATURE_NAMES,
    _control_cache_path,
    _harmonic_log_ratio,
    _hb_vector_residual,
    _feature_artifact_provenance,
    _load_attack_spoof_features,
    create_perimeter_control_mask,
    compute_spoof_defense_bootstraps,
    evaluate_spoof_aware_models,
    extract_perimeter_rgb_signals,
    extract_spoof_aware_video_features,
    get_video_perimeter_rgb_signals,
    run_spoof_aware_benchmark,
)
from pulse_attacker import run_pulse_attack
from tests.test_deepfake_detector import _synthesize_roi_pulse_video, build_mock_face_landmarks


class TestSpoofAwareFeatures(unittest.TestCase):

    def test_paired_auc_bootstrap_resamples_components_and_retains_clean_controls(self):
        metadata = {
            "r0": dict(label=0, source_id="T0", target_id="T0"),
            "f0": dict(label=1, source_id="S0", target_id="T0"),
            "r1": dict(label=0, source_id="T1", target_id="T1"),
            "f1": dict(label=1, source_id="S1", target_id="T1"),
        }
        ids = list(metadata)
        def predictions(scores):
            return [dict(video_id=vid, true_label=metadata[vid]["label"], mean_prob=score)
                    for vid, score in zip(ids, scores)]
        result = {"clean": {
            "baseline": {"predictions": predictions([.2, .4, .6, .8])},
            "spoof_aware": {"predictions": predictions([.1, .9, .15, .85])},
        }, "attacked": {"variant_a": {
            model: {"predictions": [dict(video_id="f0", true_label=1, mean_prob=.01)]}
            for model in ("baseline", "spoof_aware")
        }}}
        intervals = compute_spoof_defense_bootstraps(result, metadata, n_boot=200)
        self.assertEqual(intervals["num_components"], 2)
        self.assertFalse(intervals["training_refitted_per_draw"])
        clean = intervals["scenarios"]["clean"]
        self.assertEqual(clean["point_estimate"], .25)
        self.assertEqual((clean["ci_low"], clean["ci_high"]), (0., .25))
        self.assertEqual(clean["n_units"], 2)
        self.assertEqual(clean["n_items"], 4)
        self.assertEqual(clean["n_boot_valid"], 200)
        # Both variants lose f0; retaining r0/r1 and f1 gives each model AUC=.5.
        attacked = intervals["scenarios"]["variant_a"]
        self.assertEqual(attacked["point_estimate"], 0.)
        reordered = deepcopy(result)
        for model in reordered["clean"].values():
            model["predictions"].reverse()
        self.assertEqual(intervals, compute_spoof_defense_bootstraps(reordered, metadata, n_boot=200))
        identical = deepcopy(result)
        identical["clean"]["spoof_aware"] = deepcopy(identical["clean"]["baseline"])
        zero = compute_spoof_defense_bootstraps(identical, metadata, n_boot=20)
        for record in zero["scenarios"].values():
            self.assertEqual((record["point_estimate"], record["ci_low"], record["ci_high"]), (0., 0., 0.))

    def test_paired_auc_bootstrap_rejects_unpaired_or_invalid_predictions(self):
        metadata = {"r": dict(label=0, source_id="T", target_id="T"),
                    "f": dict(label=1, source_id="S", target_id="T")}
        clean = {model: {"predictions": [dict(video_id=vid, true_label=meta["label"],
                                              mean_prob=.8 if meta["label"] else .2)
                                         for vid, meta in metadata.items()]}
                 for model in ("baseline", "spoof_aware")}
        result = dict(clean=clean, attacked={})
        invalid = deepcopy(result)
        invalid["clean"]["spoof_aware"]["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "same non-empty clean cohort"):
            compute_spoof_defense_bootstraps(invalid, metadata, n_boot=10)
        invalid = deepcopy(result)
        invalid["attacked"]["variant_a"] = {
            "baseline": {"predictions": [dict(video_id="f", mean_prob=.1)]},
            "spoof_aware": {"predictions": []},
        }
        with self.assertRaisesRegex(ValueError, "same attacked cohort"):
            compute_spoof_defense_bootstraps(invalid, metadata, n_boot=10)
        invalid = deepcopy(result)
        invalid["clean"]["baseline"]["predictions"][0]["mean_prob"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite and in"):
            compute_spoof_defense_bootstraps(invalid, metadata, n_boot=10)
        with self.assertRaisesRegex(ValueError, "n_boot"):
            compute_spoof_defense_bootstraps(result, metadata, n_boot=0)

    def test_attack_features_survive_video_cleanup_and_resume_without_reencoding(self):
        rois = _synthesize_roi_pulse_video(duration_sec=15.0, fs=30., hr_bpm=72, seed=91)
        control = np.full((rois["num_frames"], 3), 120.)
        clean = [dict(video_id="real", true_label=0, mean_prob=.1),
                 dict(video_id="fake", true_label=1, mean_prob=.9)]
        bundle = dict(clean_video_predictions=clean, clean_tp_fakes=[clean[1]],
                      video_meta={"fake": {"video_path": "source.mp4"}},
                      video_to_fold={"fake": 0}, fold_models=[object()],
                      baseline_signature="frozen-baseline")
        calls = []

        def inject(source, outputs, **kwargs):
            calls.append(tuple(outputs))
            for path in outputs.values():
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(b"lossless attack bytes")
            return {variant: {"mean_psnr_db": 48.} for variant in outputs}

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = root / "model.task"
            model.write_bytes(b"model")
            options = dict(dataset_root="unused", model_path=str(model),
                           injected_output_dir=str(root / "videos"),
                           results_path=str(root / "attacks.json"),
                           defense_features_dir=str(root / "features"),
                           max_clips=1, keep_sample_videos=0, purge_after_eval=True)
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=bundle), patch(
                "pulse_attacker.inject_variants_into_video", side_effect=inject
            ), patch("pulse_attacker._score_attacked_video_oof", return_value={"mean_prob": .2, "bypassed": True}), patch(
                "spoof_defense.ensure_face_landmarker_model", return_value=model
            ), patch("spoof_defense.get_multi_roi_video_signals", return_value=rois), patch(
                "spoof_defense.get_video_perimeter_rgb_signals", return_value={"perimeter": control, "fps": 30.}
            ) as perimeter, redirect_stdout(io.StringIO()):
                first = run_pulse_attack(**options)
                for variant, result in first["variants"].items():
                    clip = result["clips"][0]
                    self.assertIsNone(clip["attacked_video_path"])
                    archive = Path(clip["auxiliary_artifacts"]["spoof_features"])
                    expected = _feature_artifact_provenance(
                        "fake", variant, "frozen-baseline", model, 20., 10., 5., 720
                    )
                    base, extra = _load_attack_spoof_features(archive, expected)
                    self.assertEqual(base.shape[1], 51)
                    self.assertEqual(extra.shape, (len(base), 10))
                    for key, value in (("video_id", "another"), ("baseline_signature", "stale"),
                                       ("window_sec", 15.), ("model_sha256", "another-model")):
                        with self.assertRaisesRegex(ValueError, "provenance differs"):
                            _load_attack_spoof_features(archive, {**expected, key: value})
                self.assertFalse(list((root / "videos").rglob("*.mkv")))
                second = run_pulse_attack(**options)
                self.assertEqual(first, second)
                self.assertEqual(len(calls), 1)
                missing = first["variants"]["variant_d"]["clips"][0]["auxiliary_artifacts"]["spoof_features"]
                Path(missing).unlink()
                perimeter.side_effect = RuntimeError("perimeter extraction failed")
                with self.assertRaisesRegex(RuntimeError, "All attacked clips failed"):
                    run_pulse_attack(**options)
                self.assertFalse(Path(missing).exists())
                perimeter.side_effect = None
                run_pulse_attack(**options)
                self.assertEqual(calls[-1], ("variant_d",))
                self.assertTrue(Path(missing).is_file())

    def test_hemoglobin_vector_residual_distinguishes_injected_direction(self):
        rng = np.random.default_rng(61)
        amplitude = rng.normal(size=(600, 1))
        vector = np.asarray([0.3, 1.0, 0.3])
        aligned = amplitude * vector + rng.normal(scale=0.005, size=(600, 3))
        dispersed = rng.normal(size=(600, 3))
        self.assertLess(_hb_vector_residual(aligned), 0.001)
        self.assertGreater(_hb_vector_residual(dispersed), 0.5)

    def test_spoof_features_align_with_the_unchanged_51_feature_windows(self):
        fps = 30.0
        rois = _synthesize_roi_pulse_video(duration_sec=24.0, fs=fps, hr_bpm=72, seed=31)
        t = np.arange(rois["num_frames"]) / fps
        pulse = np.sin(2 * np.pi * 1.2 * t)
        rng = np.random.default_rng(32)
        perimeter = np.column_stack((
            135 + 0.4 * pulse + rng.normal(0, 0.1, len(t)),
            120 + 0.7 * pulse + rng.normal(0, 0.1, len(t)),
            105 + 0.2 * pulse + rng.normal(0, 0.1, len(t)),
        ))
        baseline, auxiliary = extract_spoof_aware_video_features(
            rois, perimeter, window_sec=10.0, step_sec=5.0
        )
        self.assertEqual(baseline.shape[1], len(DETECTOR_FEATURE_NAMES))
        self.assertEqual(auxiliary.shape[1], len(SPOOF_DEFENSE_FEATURE_NAMES))
        self.assertGreater(len(baseline), 0)
        self.assertEqual(len(baseline), len(auxiliary))
        self.assertTrue(np.all(np.isfinite(auxiliary)))
        self.assertEqual(SPOOF_DEFENSE_CACHE_VERSION, 1)
        c, p = extract_video_window_features(rois)
        np.testing.assert_allclose(baseline, np.hstack((c, p)), rtol=0, atol=1e-12)
        for bad_control, bad_fps in ((perimeter[:-1], fps), (perimeter, 20.0)):
            with self.assertRaisesRegex(ValueError, "align frame|same frame rate"):
                extract_spoof_aware_video_features(rois, bad_control, perimeter_fps=bad_fps)

        # The control mask must exclude the filled face interior and neck.
        landmarks = np.asarray([[point.x, point.y] for point in build_mock_face_landmarks()])
        mask = create_perimeter_control_mask(landmarks, 320, 240)
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertFalse(mask[100, 160])
        self.assertFalse(np.any(mask[200:, :]))

    def test_perimeter_cache_is_independent_versioned_and_refreshes_old_entries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video, model = root / "clip.avi", root / "model.task"
            video.write_bytes(b"video")
            model.write_bytes(b"model")
            cache_dir = root / "perimeter"
            cache_dir.mkdir()
            path = _control_cache_path(video, model, cache_dir, 20.0, 720)
            trace = np.full((90, 3), 120.0)
            np.savez(path, cache_version=1, video_size=video.stat().st_size,
                     perimeter=trace, fps=30.0, num_frames=90)
            with patch("spoof_defense.ensure_face_landmarker_model", return_value=model), patch(
                "spoof_defense.extract_perimeter_rgb_signals"
            ) as extracting:
                cached = get_video_perimeter_rgb_signals(
                    video, model, cache_dir=cache_dir, max_seconds=20.0
                )
            self.assertTrue(cached["from_cache"])
            np.testing.assert_array_equal(cached["perimeter"], trace)
            extracting.assert_not_called()

            np.savez(path, cache_version=0, video_size=video.stat().st_size,
                     perimeter=trace, fps=30.0, num_frames=90)
            refreshed = {"perimeter": trace + 1, "fps": 30.0, "num_frames": 90}
            with patch("spoof_defense.ensure_face_landmarker_model", return_value=model), patch(
                "spoof_defense.extract_perimeter_rgb_signals", return_value=refreshed
            ) as extracting:
                result = get_video_perimeter_rgb_signals(
                    video, model, cache_dir=cache_dir, max_seconds=20.0
                )
            extracting.assert_called_once()
            self.assertFalse(result["from_cache"])
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(int(saved["cache_version"].item()), SPOOF_DEFENSE_CACHE_VERSION)
                self.assertFalse(np.array_equal(saved["perimeter"], trace))
            self.assertFalse(path.with_name(path.stem + ".tmp.npz").exists())

    def test_harmonic_feature_keeps_variant_d_second_harmonic_above_90_bpm(self):
        fps = 30.0
        t = np.arange(900) / fps
        pulse = np.sin(2 * np.pi * 2.0 * t) + 0.25 * np.sin(2 * np.pi * 4.0 * t - 0.6)
        rgb = np.array([150.0, 125.0, 110.0]) + pulse[:, None] * np.array([0.3, 1.0, 0.3])
        ratio = _harmonic_log_ratio(
            pulse / np.mean(rgb[:, 1]), fps
        )
        self.assertAlmostEqual(ratio, np.log10(0.25**2), delta=0.12)
        rois = {name: rgb.copy() for name in ("forehead", "left_cheek", "right_cheek")}
        rois.update(fps=fps, num_frames=len(t))
        _, features = extract_spoof_aware_video_features(rois, np.full_like(rgb, 120.0))
        self.assertGreater(len(features), 0)
        index = SPOOF_DEFENSE_FEATURE_NAMES.index("harmonic_log_ratio_mean")
        np.testing.assert_allclose(features[:, index], np.log10(0.25**2), atol=0.2)
        self.assertTrue(np.all(np.isfinite(features)))
        _, scaled_control = extract_spoof_aware_video_features(rois, rgb)
        power_index = SPOOF_DEFENSE_FEATURE_NAMES.index("skin_perimeter_log_cardiac_power_ratio")
        np.testing.assert_allclose(scaled_control[:, power_index], 0.0, atol=1e-9)

    def test_extracts_geometric_control_from_real_video_and_closes_on_failure(self):
        landmarks = build_mock_face_landmarks()
        coords = np.asarray([[point.x, point.y] for point in landmarks])
        mask = create_perimeter_control_mask(coords, 160, 120)
        fake_mp = SimpleNamespace(Image=lambda image_format, data: data, ImageFormat=SimpleNamespace(SRGB=1))

        class StaticLandmarker:
            def __init__(self, fail=False):
                self.fail = fail
                self.calls = 0
                self.closed = False

            def detect_for_video(self, image, timestamp_ms):
                self.calls += 1
                if self.fail:
                    raise RuntimeError("tracking failed")
                return SimpleNamespace(face_landmarks=[landmarks] if self.calls != 2 else [])

            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as tmpdir:
            video = Path(tmpdir) / "perimeter.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 30., (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(3):
                    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
                    frame[mask] = [30, 60, 90]  # BGR; decode must report RGB.
                    writer.write(frame)
            finally:
                writer.release()
            tracker = StaticLandmarker()
            with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
                "spoof_defense.create_face_landmarker", return_value=tracker
            ):
                result = extract_perimeter_rgb_signals(video, "unused.task")
            self.assertTrue(tracker.closed)
            self.assertEqual(result["num_frames"], 3)
            np.testing.assert_allclose(result["perimeter"][[0, 2]], [[90, 60, 30]] * 2)
            self.assertTrue(np.all(np.isnan(result["perimeter"][1])))
            tracker = StaticLandmarker(fail=True)
            with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
                "spoof_defense.create_face_landmarker", return_value=tracker
            ), self.assertRaisesRegex(RuntimeError, "tracking failed"):
                extract_perimeter_rgb_signals(video, "unused.task")
            self.assertTrue(tracker.closed)

    def test_identity_disjoint_comparison_scores_clean_and_all_attack_variants(self):
        rng = np.random.default_rng(63)
        clean = {}
        metadata = {}
        fold_by_video = {}
        attacks = {f"variant_{letter}": {} for letter in "abcd"}
        for component in range(10):
            real_id, fake_id = f"real_{component}", f"fake_{component}"
            for vid, label in ((real_id, 0), (fake_id, 1)):
                base = rng.normal(size=(3, len(DETECTOR_FEATURE_NAMES)))
                base[:, :5] += label * 1.5
                extra = rng.normal(size=(3, len(SPOOF_DEFENSE_FEATURE_NAMES)))
                extra[:, :2] += label
                clean[vid] = (base, extra)
                metadata[vid] = {
                    "label": label,
                    "source_id": f"source_{component}" if label else fake_id,
                    "target_id": fake_id,
                }
                fold_by_video[vid] = component % 5
                if label:
                    for letter, variant in zip("abcd", attacks):
                        attacked_base = base + rng.normal(scale=0.05, size=base.shape)
                        attacked_extra = extra.copy()
                        attacked_extra[:, (ord(letter) - ord("a")) % len(SPOOF_DEFENSE_FEATURE_NAMES)] += 0.2
                        attacks[variant][vid] = (attacked_base, attacked_extra)

        result = evaluate_spoof_aware_models(
            clean, metadata, attacks, n_splits=5, seed=42,
            fold_by_video=fold_by_video,
        )
        self.assertEqual(result["evaluation_mode"], "frozen_identity_disjoint_oof")
        self.assertEqual(result["num_clean_videos"], 20)
        self.assertEqual(result["num_identity_components"], 10)
        json.dumps(result, allow_nan=False)
        self.assertIn("roc_auc", result["clean"]["baseline"])
        self.assertEqual(set(result["attacked"]), set(attacks))
        for curves in result["attacked"].values():
            self.assertEqual(curves["baseline"]["num_attacked"], 10)
            self.assertEqual(curves["spoof_aware"]["num_attacked"], 10)
        leaking_folds = dict(fold_by_video)
        leaking_folds["real_0"] = 1
        with self.assertRaisesRegex(ValueError, "leaks a connected identity"):
            evaluate_spoof_aware_models(
                clean, metadata, attacks, n_splits=5, seed=42,
                fold_by_video=leaking_folds,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            figure_paths = generate_benchmark_plots(
                {"spoof_defense": result}, figures_dir=tmpdir
            )
            figure = Path(figure_paths["spoof_defense_roc"])
            self.assertEqual(figure.name, "fig6_defense_roc.png")
            self.assertGreater(figure.stat().st_size, 1000)

    def test_runner_uses_same_cohort_and_reports_missing_attacks_and_bad_provenance(self):
        rng = np.random.default_rng(147)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            meta, clean, features = {}, [], {}
            for i in range(6):
                for label in (0, 1):
                    vid = f"{i}_{label}"
                    meta[vid] = dict(video_id=vid, video_path=vid + ".mp4", label=label,
                                     source_id=f"S{i}" if label else f"T{i}", target_id=f"T{i}", scene=str(i))
                    clean.append(dict(video_id=vid, true_label=label, mean_prob=.8 if label else .2,
                                      pred_label=label, is_true_positive_fake=bool(label)))
                    base = rng.normal(0, .1, (2, 51)) + label
                    features[vid + ".mp4"] = (base, rng.normal(0, .1, (2, 10)) + label)
            bundle = dict(video_meta=meta, clean_video_predictions=clean,
                          fold_models=[object()] * 3, video_to_fold={vid: int(vid.split("_")[0]) % 3 for vid in meta},
                          baseline_signature="original-baseline")
            retained = root / "variant_d.mkv"
            retained.write_bytes(b"retained")
            features[str(retained)] = features["0_1.mp4"]
            payload = dict(baseline_signature="original-baseline", variants={
                "variant_d": dict(clips=[
                    dict(video_id="0_1", clean_prob=.8, attacked_video_path=str(retained)),
                    dict(video_id="1_1", clean_prob=.8, attacked_video_path=None),
                ])
            })
            attacks = root / "attacks.json"
            attacks.write_text(json.dumps(payload))

            def get_rois(path, *args, **kwargs):
                return {"path": str(path)}

            def extract(rois, perimeter, **kwargs):
                # Simulate one missing real control window: its fake partner
                # must also leave the evaluation cohort.
                if rois["path"] == "5_0.mp4":
                    return np.empty((0, 51)), np.empty((0, 10))
                return features[rois["path"]]

            options = dict(dataset_root="unused", results_path=root / "results.json", figures_dir=root / "figures",
                           attack_results_path=attacks, n_splits=3, n_boot=20)
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=bundle), patch(
                "spoof_defense.get_multi_roi_video_signals", side_effect=get_rois
            ), patch("spoof_defense.get_video_perimeter_rgb_signals", return_value={"perimeter": None, "fps": 30.}), patch(
                "spoof_defense.extract_spoof_aware_video_features", side_effect=extract
            ):
                result = run_spoof_aware_benchmark(**options)
                self.assertEqual(result["num_clean_videos"], 10)
                self.assertEqual(result["attacked_video_counts"], {"variant_d": 1})
                self.assertEqual(result["pending_variants"], ["variant_a", "variant_b", "variant_c"])
                self.assertEqual(result["paired_auc_gain_bootstrap"]["num_components"], 5)
                self.assertEqual(result["paired_auc_gain_bootstrap"]["scenarios"]["clean"]["n_boot_valid"], 20)
                self.assertTrue(any(row.get("video_id") == "1_1" and row["kind"] == "attack" for row in result["skipped"]))
                self.assertTrue(any(row.get("video_id") == "5_1" for row in result["skipped"]))
                self.assertTrue(Path(result["figure"]).is_file())
                json.dumps(result, allow_nan=False)
                self.assertEqual(json.loads((root / "results.json").read_text())["num_clean_videos"], 10)
                payload["baseline_signature"] = "another-baseline"
                attacks.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "do not match"):
                    run_spoof_aware_benchmark(**options)

    def test_runner_scores_archived_features_and_rejects_mismatched_provenance(self):
        rng = np.random.default_rng(52)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = root / "model.task"
            model.write_bytes(b"model")
            meta, predictions, features = {}, [], {}
            for component in range(3):
                for label in (0, 1):
                    vid = f"{component}_{label}"
                    meta[vid] = dict(video_id=vid, video_path=vid + ".mp4", label=label,
                                     source_id=f"S{component}" if label else f"T{component}",
                                     target_id=f"T{component}", scene=str(component))
                    predictions.append(dict(video_id=vid, true_label=label, mean_prob=.8 if label else .2,
                                            is_true_positive_fake=bool(label)))
                    features[vid + ".mp4"] = (rng.normal(size=(2, 51)) + label,
                                              rng.normal(size=(2, 10)) + label)
            bundle = dict(video_meta=meta, clean_video_predictions=predictions,
                          fold_models=[object()] * 3,
                          video_to_fold={vid: int(vid[0]) for vid in meta}, baseline_signature="baseline")
            expected = _feature_artifact_provenance("0_1", "variant_d", "baseline", model, 20., 10., 5., 720)
            provenance = {**expected, "source_sha256": "fingerprint", "source_bytes": 123}
            archive = root / "features.npz"
            np.savez(archive, provenance=json.dumps(provenance), baseline=features["0_1.mp4"][0],
                     spoof=features["0_1.mp4"][1])
            attack_file = root / "attacks.json"
            attack_file.write_text(json.dumps(dict(baseline_signature="baseline", variants={
                "variant_d": dict(clips=[dict(video_id="0_1", clean_prob=.8, attacked_video_path=None,
                                             auxiliary_artifacts={"spoof_features": str(archive)})])})))
            options = dict(dataset_root="unused", model_path=model, attack_results_path=attack_file,
                           results_path=root / "result.json", figures_dir=root / "figures", n_splits=3, n_boot=20)
            with patch("pulse_attacker._fit_frozen_detector_folds", return_value=bundle), patch(
                "spoof_defense.get_multi_roi_video_signals", side_effect=lambda path, *a, **kw: {"path": path}
            ), patch("spoof_defense.get_video_perimeter_rgb_signals", return_value={"perimeter": None, "fps": 30.}), patch(
                "spoof_defense.extract_spoof_aware_video_features", side_effect=lambda rois, *a, **kw: features[rois["path"]]
            ):
                result = run_spoof_aware_benchmark(**options)
                self.assertEqual(result["attacked_video_counts"], {"variant_d": 1})
                self.assertEqual(result["feature_artifact_counts"], {"variant_d": 1})
                provenance["baseline_signature"] = "stale"
                np.savez(archive, provenance=json.dumps(provenance), baseline=features["0_1.mp4"][0],
                         spoof=features["0_1.mp4"][1])
                result = run_spoof_aware_benchmark(**options)
                self.assertFalse(result["attacked_video_counts"])
                self.assertTrue(any("provenance differs" in row["reason"] for row in result["skipped"]))


if __name__ == "__main__":
    unittest.main()
