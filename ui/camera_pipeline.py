"""Frame analysis and rendering for browser and OpenCV camera previews.

PreviewWorker owns the source state, locks, trackers, and capture resources. These
functions process that shared state without maintaining a second camera lifecycle.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .annotate import compose_comparison, compose_delta_comparison, render_preview
from .live_analysis import compute_live_skin_alpha_maps, evaluate_signal_quality
from .telemetry import (
    build_attack_payload,
    build_frame_state,
    build_stress_payload,
    combined_status,
    extract_tracker_metrics,
)

if TYPE_CHECKING:
    from .capture import PreviewWorker


def process_frame(
    worker: PreviewWorker,
    frame_bgr: np.ndarray,
    timestamp_sec: float,
    *,
    source: str,
    publish_to_stage: bool,
    live_attack: bool,
    compress: Callable[[np.ndarray, str], tuple[np.ndarray, float | None]],
    live_stress: bool = False,
    expected_gen: int | None = None,
) -> dict[str, Any]:
    """Analyze one camera frame, including optional pulse injection or JPEG stress."""
    frame = worker._resize_for_detection(frame_bgr, worker.width)
    with worker._analysis_lock:
        prev_lm = worker._prev_camera
    landmarks, raw_roi_means = worker._detect(frame, prev_lm)

    with worker._analysis_lock:
        with worker._lock:
            if expected_gen is not None and expected_gen != worker._source_gen:
                return dict(worker._state)
            simulate_fake = worker._simulate_deepfake
            left_mode = worker._left_mode
            view_mode = worker._view_mode
            stress_preset = worker._stress_preset
            stress_input = worker._stress_input

        worker._prev_camera = landmarks
        sig_quality = evaluate_signal_quality(landmarks, prev_lm, raw_roi_means)
        quality_level = sig_quality["level"]

        cfg = worker._attack_config_dict()
        scfg = worker._stress_config_dict()
        attacked_state: dict[str, Any] = {}
        attacked_detector: dict[str, Any] | None = None
        psnr_db = worker._last_psnr_db
        stress_psnr_db = worker._last_stress_psnr_db

        if live_stress:
            if stress_input == "injected" and landmarks is not None:
                left_frame, _, _ = worker._live_injector.inject_frame_with_preview(
                    frame, landmarks, timestamp_sec, display_boost=1.0
                )
                left_roi_means = worker._extract_rois_for_frame(left_frame, landmarks)
            else:
                left_frame = frame
                left_roi_means = raw_roi_means

            left_mean_rgb = worker._mean_rgb(left_roi_means) if landmarks is not None else None
            tracker_state = worker._tracker_camera.update(timestamp_sec, left_mean_rgb)
            detector_state = worker._live_detector.update(
                timestamp_sec,
                left_roi_means if landmarks is not None else None,
                signal_quality=quality_level,
            )

            stressed_frame, frame_stress_psnr = compress(left_frame, stress_preset)
            stress_psnr_db = frame_stress_psnr
            worker._last_stress_psnr_db = frame_stress_psnr

            stressed_roi_means = worker._extract_rois_for_frame(stressed_frame, landmarks)
            stressed_mean_rgb = worker._mean_rgb(stressed_roi_means) if landmarks is not None else None
            attacked_state = worker._tracker_attacked.update(timestamp_sec, stressed_mean_rgb)
            attacked_detector = worker._live_detector_attacked.update(
                timestamp_sec,
                stressed_roi_means if landmarks is not None else None,
                signal_quality=quality_level,
            )
            canvas = compose_comparison(
                left_frame, stressed_frame, landmarks, landmarks, worker.width, worker.height
            )
        elif live_attack:
            shared_alpha = compute_live_skin_alpha_maps(frame, landmarks) if landmarks is not None else None
            left_frame = (
                worker._deepfake_sim.corrupt_frame(
                    frame, landmarks, timestamp_sec, alpha_maps=shared_alpha
                )
                if (left_mode == "simulated_fake" and landmarks is not None)
                else frame
            )
            left_roi_means = (
                worker._extract_rois_for_frame(left_frame, landmarks)
                if left_mode == "simulated_fake"
                else raw_roi_means
            )
            left_mean_rgb = worker._mean_rgb(left_roi_means) if landmarks is not None else None
            tracker_state = worker._tracker_camera.update(timestamp_sec, left_mean_rgb)
            detector_state = worker._live_detector.update(
                timestamp_sec,
                left_roi_means if landmarks is not None else None,
                signal_quality=quality_level,
            )

            display_boost = 8.0 if view_mode == "boost" else 1.0
            attacked_frame, display_right, frame_psnr = worker._live_injector.inject_frame_with_preview(
                left_frame,
                landmarks,
                timestamp_sec,
                display_boost=display_boost,
                alpha_maps=shared_alpha,
            )
            if frame_psnr is not None:
                psnr_db = frame_psnr
                worker._last_psnr_db = frame_psnr

            attacked_roi_means = worker._extract_rois_for_frame(attacked_frame, landmarks)
            attacked_mean_rgb = worker._mean_rgb(attacked_roi_means) if landmarks is not None else None
            attacked_state = worker._tracker_attacked.update(timestamp_sec, attacked_mean_rgb)
            attacked_detector = worker._live_detector_attacked.update(
                timestamp_sec,
                attacked_roi_means if landmarks is not None else None,
                signal_quality=quality_level,
            )

            if view_mode == "delta":
                canvas = compose_delta_comparison(
                    left_frame, attacked_frame, landmarks, worker.width, worker.height, gain=25.0
                )
            else:
                canvas = compose_comparison(
                    left_frame, display_right, landmarks, landmarks, worker.width, worker.height
                )
        else:
            active_frame = (
                worker._deepfake_sim.corrupt_frame(frame, landmarks, timestamp_sec)
                if (simulate_fake and landmarks is not None)
                else frame
            )
            active_roi_means = (
                worker._extract_rois_for_frame(active_frame, landmarks)
                if simulate_fake
                else raw_roi_means
            )
            mean_rgb = worker._mean_rgb(active_roi_means) if landmarks is not None else None
            tracker_state = worker._tracker_camera.update(timestamp_sec, mean_rgb)
            detector_state = worker._live_detector.update(
                timestamp_sec,
                active_roi_means if landmarks is not None else None,
                signal_quality=quality_level,
            )
            canvas = render_preview(active_frame, landmarks, worker.width, worker.height, show_roi=True)

        method_name = worker._method
        paused_flag = worker._paused
        spec = dict(worker._spec) if worker._spec else {}

    face = landmarks is not None
    status = combined_status(tracker_state, face)
    left_m = extract_tracker_metrics(tracker_state)
    dual_mode = live_attack or live_stress
    right_m = extract_tracker_metrics(attacked_state) if dual_mode else None

    bypassed = bool(
        live_attack
        and detector_state.get("status") == "ready"
        and (attacked_detector or {}).get("status") == "ready"
        and detector_state.get("verdict") == "FAKE"
        and (attacked_detector or {}).get("verdict") == "REAL"
    )
    snr_drop_db = (
        round(left_m["snr_db"] - right_m["snr_db"], 2)
        if (live_stress and right_m and left_m["snr_db"] is not None and right_m["snr_db"] is not None)
        else None
    )
    mode = "live_stress" if live_stress else ("live_attack" if live_attack else "camera")

    worker._record_session_metrics(
        mode=mode,
        method_name=method_name,
        sig_quality=sig_quality,
        simulate_fake=simulate_fake,
        clean_bpm=left_m["bpm"],
        clean_snr=left_m["snr_db"],
        clean_det=detector_state,
        right_bpm=right_m["bpm"] if right_m else None,
        right_snr=right_m["snr_db"] if right_m else None,
        right_det=attacked_detector,
        attack_cfg=cfg,
        psnr_db=psnr_db,
        bypassed=bypassed,
        stress_cfg=scfg,
        stress_psnr_db=stress_psnr_db,
    )

    if not publish_to_stage:
        with worker._lock:
            worker._state.update({
                "camera_started": True,
                "camera_source": source,
                "camera_bpm": left_m["bpm"],
                "camera_snr_db": left_m["snr_db"],
                "camera_buffer_sec": left_m["buffer_sec"],
                "camera_fps": left_m["fps"],
                "camera_pulse_tail": left_m["pulse_tail"],
                "camera_status": status,
                "camera_face": face,
            })
            return dict(worker._state)

    source_title = spec.get(
        "title",
        "Live camera · M4 compression stress"
        if live_stress
        else ("Live camera · pulse injection" if live_attack else "Laptop camera"),
    )
    source_detail = (
        f"{'Injected pulse' if stress_input == 'injected' else 'Raw camera'} → "
        f"{scfg['label']} · {int(scfg['window_sec'])}s window"
        if live_stress
        else (
            f"{'Simulated deepfake' if left_mode == 'simulated_fake' else 'Raw camera'} → "
            f"Var {cfg['variant'].upper()} +{int(round(cfg['target_bpm']))} BPM"
            if live_attack
            else (
                "Simulated deepfake (pulse-stripped)"
                if simulate_fake
                else f"{source.title()} webcam · {method_name.upper()} pulse"
            )
        )
    )
    state = build_frame_state(
        worker._idle_state(),
        mode=mode,
        status=status,
        min_buffer_sec=6.0,
        source_title=source_title,
        source_detail=source_detail,
        method=method_name,
        paused=paused_flag,
        face=face,
        error=worker._landmarker_error,
        signal_quality=sig_quality,
        frame_size=[worker.width, worker.height],
        left=left_m,
        right=right_m,
        simulate_deepfake=simulate_fake,
        detector_state=detector_state,
        extra={
            "camera_source": source,
            "camera_started": True,
            "camera_bpm": left_m["bpm"],
            "camera_snr_db": left_m["snr_db"],
            "camera_buffer_sec": left_m["buffer_sec"],
            "camera_fps": left_m["fps"],
            "camera_pulse_tail": left_m["pulse_tail"],
            "camera_status": status,
            "camera_face": face,
            "live_attack": build_attack_payload(
                cfg,
                active=live_attack,
                psnr_db=psnr_db,
                clean_bpm=left_m["bpm"],
                attacked_bpm=right_m["bpm"] if right_m else None,
                clean_snr_db=left_m["snr_db"],
                attacked_snr_db=right_m["snr_db"] if right_m else None,
                clean_detector=detector_state,
                attacked_detector=attacked_detector,
                bypassed=bypassed,
            ),
            "live_stress": build_stress_payload(
                scfg,
                active=live_stress,
                psnr_db=stress_psnr_db,
                clean_bpm=left_m["bpm"],
                stressed_bpm=right_m["bpm"] if right_m else None,
                clean_snr_db=left_m["snr_db"],
                stressed_snr_db=right_m["snr_db"] if right_m else None,
                snr_drop_db=snr_drop_db,
                clean_detector=detector_state,
                stressed_detector=attacked_detector,
            ),
        },
    )
    return worker._publish(canvas, state, expected_gen=expected_gen)
