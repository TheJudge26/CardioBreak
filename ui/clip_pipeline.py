"""Frame analysis and rendering for prepared and uploaded video clips.

PreviewWorker retains capture ownership, source transitions, and EOF handling.
Processing uses its existing locks and generation checks before updating buffers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .annotate import compose_comparison, compose_delta_comparison, render_preview
from .live_analysis import evaluate_signal_quality
from .telemetry import (
    apply_dual_clip_hold,
    apply_single_clip_hold,
    build_attack_payload,
    build_frame_state,
    build_stress_payload,
    combined_status,
    extract_tracker_metrics,
)

if TYPE_CHECKING:
    from .capture import PreviewWorker


def process_single(worker: PreviewWorker) -> bool:
    """Process one frame of a prepared demo clip or uploaded video clip."""
    ok, gen, timestamp, frame, prev_lm, landmarks, roi_means = worker._read_and_detect_left(worker.width)
    if not ok or frame is None:
        return False

    with worker._analysis_lock:
        with worker._lock:
            if gen != worker._source_gen:
                return True
        if worker._tracker_left is None:
            return False
        worker._prev_left = landmarks
        sig_quality = evaluate_signal_quality(landmarks, prev_lm, roi_means)
        mean_rgb = worker._mean_rgb(roi_means) if landmarks is not None else None
        tracker_state = worker._tracker_left.update(timestamp, mean_rgb)
        min_buf = round(float(worker._tracker_left.min_seconds), 1)

        spec = dict(worker._spec) if worker._spec else {}
        mode = spec.get("mode", "clip")
        is_uploaded = mode == "uploaded_clip"
        detector_state = (
            worker._clip_detector_left.update(
                timestamp,
                roi_means if landmarks is not None else None,
                signal_quality=sig_quality["level"],
            )
            if is_uploaded or worker._scoring_mode == "trained_dfd"
            else None
        )

        raw_metrics = extract_tracker_metrics(tracker_state)
        status = combined_status(tracker_state, landmarks is not None)
        metrics, status = apply_single_clip_hold(
            worker._clip_held, raw_metrics, status, is_uploaded=is_uploaded
        )
        canvas = render_preview(frame, landmarks, worker.width, worker.height, show_roi=True)
        method_name = worker._method
        paused_flag = worker._paused

    if is_uploaded:
        worker._record_session_metrics(
            mode="uploaded_clip",
            method_name=method_name,
            sig_quality=sig_quality,
            clean_bpm=metrics["bpm"],
            clean_snr=metrics["snr_db"],
            clean_det=detector_state,
        )

    state = build_frame_state(
        worker._idle_state(),
        mode=mode,
        status=status,
        min_buffer_sec=min_buf,
        source_title=spec.get("title", ""),
        source_detail=spec.get("detail", ""),
        method=method_name,
        paused=paused_flag,
        face=landmarks is not None,
        error=worker._landmarker_error,
        signal_quality=sig_quality,
        frame_size=[worker.width, worker.height],
        left=metrics,
        detector_state=detector_state,
        extra={
            "clip_kind": spec.get("clip_kind"),
            "clip_score": spec.get("score"),
        },
    )
    worker._publish(canvas, state, expected_gen=gen)
    return True


def process_uploaded_attack(worker: PreviewWorker) -> bool:
    """Run live Act 3 synthetic pulse injection side-by-side on an uploaded video."""
    ok, gen, timestamp, frame, prev_lm, landmarks, left_roi_means = worker._read_and_detect_left(760)
    if not ok or frame is None:
        return False

    with worker._analysis_lock:
        with worker._lock:
            if gen != worker._source_gen:
                return True
            view_mode = worker._view_mode
        if worker._tracker_left is None:
            return False

        worker._prev_left = landmarks
        sig_quality = evaluate_signal_quality(landmarks, prev_lm, left_roi_means)
        cfg = worker._attack_config_dict()

        display_boost = 8.0 if view_mode == "boost" else 1.0
        attacked_frame, display_right, frame_psnr = worker._live_injector.inject_frame_with_preview(
            frame, landmarks, timestamp, display_boost=display_boost
        )
        if frame_psnr is not None:
            worker._last_psnr_db = frame_psnr

        left_rgb = worker._mean_rgb(left_roi_means) if landmarks is not None else None
        right_roi_means = worker._extract_rois_for_frame(attacked_frame, landmarks)
        right_rgb = worker._mean_rgb(right_roi_means) if landmarks is not None else None

        left_state = worker._tracker_left.update(timestamp, left_rgb)
        min_buf = round(float(worker._tracker_left.min_seconds), 1)
        right_state = (
            worker._tracker_right.update(timestamp, right_rgb)
            if worker._tracker_right is not None
            else {}
        )
        left_det = worker._clip_detector_left.update(
            timestamp, left_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
        )
        right_det = worker._clip_detector_right.update(
            timestamp, right_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
        )

        if view_mode == "delta":
            canvas = compose_delta_comparison(
                frame, attacked_frame, landmarks, worker.width, worker.height, gain=25.0
            )
        else:
            canvas = compose_comparison(
                frame, display_right, landmarks, landmarks, worker.width, worker.height
            )

        left_m, right_m, status = apply_dual_clip_hold(
            worker._clip_held,
            extract_tracker_metrics(left_state),
            extract_tracker_metrics(right_state),
            combined_status(left_state, landmarks is not None),
        )
        bypassed = bool(
            left_det.get("status") == "ready"
            and right_det.get("status") == "ready"
            and left_det.get("verdict") == "FAKE"
            and right_det.get("verdict") == "REAL"
        )
        spec = dict(worker._spec) if worker._spec else {}
        psnr_val = worker._last_psnr_db
        method_name = worker._method
        paused_flag = worker._paused

    worker._record_session_metrics(
        mode="uploaded_attack",
        method_name=method_name,
        sig_quality=sig_quality,
        clean_bpm=left_m["bpm"],
        clean_snr=left_m["snr_db"],
        clean_det=left_det,
        right_bpm=right_m["bpm"],
        right_snr=right_m["snr_db"],
        right_det=right_det,
        attack_cfg=cfg,
        psnr_db=psnr_val,
        bypassed=bypassed,
    )

    state = build_frame_state(
        worker._idle_state(),
        mode="uploaded_attack",
        status=status,
        min_buffer_sec=min_buf,
        source_title=spec.get("title", "Uploaded clip"),
        source_detail=f"Uploaded clip → Var {cfg['variant'].upper()} +{int(round(cfg['target_bpm']))} BPM",
        method=method_name,
        paused=paused_flag,
        face=landmarks is not None,
        error=worker._landmarker_error,
        signal_quality=sig_quality,
        frame_size=[worker.width, worker.height],
        left=left_m,
        right=right_m,
        detector_state=left_det,
        extra={
            "live_attack": build_attack_payload(
                cfg,
                active=True,
                psnr_db=psnr_val,
                clean_bpm=left_m["bpm"],
                attacked_bpm=right_m["bpm"],
                clean_snr_db=left_m["snr_db"],
                attacked_snr_db=right_m["snr_db"],
                clean_detector=left_det,
                attacked_detector=right_det,
                bypassed=bypassed,
            )
        },
    )
    worker._publish(canvas, state, expected_gen=gen)
    return True


def process_uploaded_stress(
    worker: PreviewWorker,
    *,
    compress: Callable[[np.ndarray, str], tuple[np.ndarray, float | None]],
) -> bool:
    """Run Act 4 JPEG or H.264 compression comparison on an uploaded video."""
    with worker._analysis_lock:
        using_h264 = worker._stress_codec == "h264" and worker._stress_preset != "clean"
        if using_h264:
            worker._request_h264_encode()
            encoded = worker._h264_encoder.snapshot()
            if encoded["encode_status"] != "ready":
                scfg = worker._stress_config_dict()
                worker._publish_state_only(
                    status="error" if encoded["encode_status"] == "error" else "encoding",
                    error=encoded.get("encode_error"),
                    live_stress=build_stress_payload(scfg, active=False),
                )
                return True
            if worker._h264_capture is None:
                worker._h264_capture, _ = worker._open_video(encoded["output_path"])
                if worker._h264_capture is None:
                    worker._fail("Could not open the encoded H.264 clip. Select Fast JPEG Sim to retry.")
                    return True
                worker._reset_clip_stress()
        expected_codec_gen = worker._source_gen
    ok, gen, timestamp, frame, prev_lm, landmarks, raw_roi_means = worker._read_and_detect_left(760)
    if not ok or frame is None:
        return False

    with worker._analysis_lock:
        with worker._lock:
            if gen != worker._source_gen or gen != expected_codec_gen:
                return True
            stress_preset = worker._stress_preset
            stress_input = worker._stress_input
        if worker._tracker_left is None:
            return False

        worker._prev_left = landmarks
        sig_quality = evaluate_signal_quality(landmarks, prev_lm, raw_roi_means)
        scfg = worker._stress_config_dict()

        if stress_input == "injected" and landmarks is not None:
            left_frame, _, _ = worker._live_injector.inject_frame_with_preview(
                frame, landmarks, timestamp, display_boost=1.0
            )
            left_roi_means = worker._extract_rois_for_frame(left_frame, landmarks)
        else:
            left_frame = frame
            left_roi_means = raw_roi_means

        if using_h264:
            ok_right, stressed_frame = worker._h264_capture.read()
            if not ok_right or stressed_frame is None:
                return False
            if stressed_frame.shape != left_frame.shape:
                stressed_frame = cv2.resize(stressed_frame, (left_frame.shape[1], left_frame.shape[0]))
            stress_psnr = round(float(cv2.PSNR(left_frame, stressed_frame)), 2)
        else:
            stressed_frame, stress_psnr = compress(left_frame, stress_preset)
        worker._last_stress_psnr_db = stress_psnr

        left_rgb = worker._mean_rgb(left_roi_means) if landmarks is not None else None
        right_roi_means = worker._extract_rois_for_frame(stressed_frame, landmarks)
        right_rgb = worker._mean_rgb(right_roi_means) if landmarks is not None else None

        left_state = worker._tracker_left.update(timestamp, left_rgb)
        min_buf = round(float(worker._tracker_left.min_seconds), 1)
        right_state = (
            worker._tracker_right.update(timestamp, right_rgb)
            if worker._tracker_right is not None
            else {}
        )
        left_det = worker._clip_detector_left.update(
            timestamp, left_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
        )
        right_det = worker._clip_detector_right.update(
            timestamp, right_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
        )
        canvas = compose_comparison(
            left_frame, stressed_frame, landmarks, landmarks, worker.width, worker.height
        )

        left_m, right_m, status = apply_dual_clip_hold(
            worker._clip_held,
            extract_tracker_metrics(left_state),
            extract_tracker_metrics(right_state),
            combined_status(left_state, landmarks is not None),
        )
        spec = dict(worker._spec) if worker._spec else {}
        method_name = worker._method
        paused_flag = worker._paused

    snr_drop = (
        round(left_m["snr_db"] - right_m["snr_db"], 2)
        if (left_m["snr_db"] is not None and right_m["snr_db"] is not None)
        else None
    )
    worker._record_session_metrics(
        mode="uploaded_stress",
        method_name=method_name,
        sig_quality=sig_quality,
        clean_bpm=left_m["bpm"],
        clean_snr=left_m["snr_db"],
        clean_det=left_det,
        right_bpm=right_m["bpm"],
        right_snr=right_m["snr_db"],
        right_det=right_det,
        stress_cfg=scfg,
        stress_psnr_db=stress_psnr,
    )

    state = build_frame_state(
        worker._idle_state(),
        mode="uploaded_stress",
        status=status,
        min_buffer_sec=min_buf,
        source_title=spec.get("title", "Uploaded clip"),
        source_detail=f"Uploaded clip → {scfg['label']} · {int(scfg['window_sec'])}s window",
        method=method_name,
        paused=paused_flag,
        face=landmarks is not None,
        error=worker._landmarker_error,
        signal_quality=sig_quality,
        frame_size=[worker.width, worker.height],
        left=left_m,
        right=right_m,
        detector_state=left_det,
        extra={
            "live_stress": build_stress_payload(
                scfg,
                active=True,
                psnr_db=stress_psnr,
                clean_bpm=left_m["bpm"],
                stressed_bpm=right_m["bpm"],
                clean_snr_db=left_m["snr_db"],
                stressed_snr_db=right_m["snr_db"],
                snr_drop_db=snr_drop,
                clean_detector=left_det,
                stressed_detector=right_det,
            )
        },
    )
    worker._publish(canvas, state, expected_gen=gen)
    return True


def process_compare(worker: PreviewWorker, *, roi_extractor_available: bool) -> bool:
    """Analyze both sides of a prepared original/attacked comparison pair."""
    with worker._analysis_lock:
        if worker._cap_left is None or worker._cap_right is None:
            return False
        with worker._lock:
            gen = worker._source_gen
        ok_left, left_frame = worker._cap_left.read()
        ok_right, right_frame = worker._cap_right.read()
        if not ok_left or not ok_right or left_frame is None or right_frame is None:
            return False
        worker._frame_index += 1
        timestamp = worker._clip_time()
        prev_lm = worker._prev_left

    left_frame = worker._resize_for_detection(left_frame, 760)
    right_frame = worker._resize_for_detection(right_frame, 760)
    landmarks, roi_means = worker._detect(left_frame, prev_lm)

    with worker._analysis_lock:
        with worker._lock:
            if gen != worker._source_gen:
                return True
        if worker._tracker_left is None:
            return False

        sig_quality = evaluate_signal_quality(landmarks, prev_lm, roi_means)
        left_rgb = worker._mean_rgb(roi_means) if landmarks is not None else None
        if landmarks is not None:
            worker._prev_left = landmarks

        right_rgb = None
        right_roi = None
        if landmarks is not None and roi_extractor_available:
            try:
                right_roi = worker._extract_rois_for_frame(right_frame, landmarks)
                right_rgb = worker._mean_rgb(right_roi)
                worker._prev_right = landmarks
            except Exception:
                right_rgb = None
        elif landmarks is None:
            worker._prev_left = None
            worker._prev_right = None

        left_state = worker._tracker_left.update(timestamp, left_rgb)
        right_state = (
            worker._tracker_right.update(timestamp, right_rgb)
            if worker._tracker_right is not None
            else {}
        )
        left_det, right_det = None, None
        if worker._scoring_mode == "trained_dfd":
            left_det = worker._clip_detector_left.update(
                timestamp, roi_means if landmarks is not None else None,
                signal_quality=sig_quality["level"],
            )
            right_det = worker._clip_detector_right.update(
                timestamp, right_roi, signal_quality=sig_quality["level"],
            )
        canvas = compose_comparison(
            left_frame,
            right_frame,
            worker._prev_left,
            worker._prev_right,
            worker.width,
            worker.height,
        )
        spec = dict(worker._spec) if worker._spec else {}
        method_name = worker._method
        paused_flag = worker._paused

    state = build_frame_state(
        worker._idle_state(),
        mode="compare",
        status=combined_status(left_state, landmarks is not None),
        min_buffer_sec=6.0,
        source_title=spec.get("title", ""),
        source_detail=spec.get("detail", ""),
        method=method_name,
        paused=paused_flag,
        face=landmarks is not None,
        error=worker._landmarker_error,
        signal_quality=sig_quality,
        frame_size=[worker.width, worker.height],
        left=extract_tracker_metrics(left_state),
        right=extract_tracker_metrics(right_state),
        detector_state=left_det,
        extra={
            "variant": spec.get("variant"),
            "live_attack": build_attack_payload(
                worker._attack_config_dict(), active=left_det is not None,
                clean_detector=left_det, attacked_detector=right_det,
                clean_bpm=left_state.get("bpm"), attacked_bpm=right_state.get("bpm"),
                bypassed=bool(left_det and right_det and left_det.get("verdict") == "FAKE" and right_det.get("verdict") == "REAL"),
            ),
        },
    )
    worker._publish(canvas, state, expected_gen=gen)
    return True
