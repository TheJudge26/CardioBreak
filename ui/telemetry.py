"""Telemetry formatting, EOF clip-hold helpers, and state payloads for CardioBreak UI."""

from __future__ import annotations

from typing import Any

import numpy as np

from .live_analysis import compute_cardiac_spectrum


def clean_number(value: Any, digits: int = 3) -> float | None:
    """Coerce a metric value to a rounded finite float, or None if missing/non-finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def tail(values: Any, max_points: int = 96) -> list[float]:
    """Downsample a 1D waveform array into a JSON-safe sparkline list."""
    if values is None:
        return []
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return []
    if arr.size > max_points:
        idx = np.linspace(0, arr.size - 1, max_points).astype(np.int64)
        arr = arr[idx]
    return [round(float(v), 5) for v in arr]


def combined_status(tracker_state: dict[str, Any], face: bool) -> str:
    """Combine tracker state and face detection status into a UI status string."""
    raw = tracker_state.get("status", "buffering")
    if not face:
        return "no_face"
    if raw in ("ready", "stale_face"):
        return raw
    return "buffering"


def tracker_spectrum(tracker_state: dict[str, Any]) -> dict[str, Any]:
    """Read cached full-window spectrum from a tracker dict, falling back to pulse_tail."""
    spec = tracker_state.get("spectrum")
    if isinstance(spec, dict) and "power" in spec:
        return spec
    return compute_cardiac_spectrum(tracker_state.get("pulse_tail"), fs=30.0)


def extract_tracker_metrics(tracker_state: dict[str, Any]) -> dict[str, Any]:
    """Normalize raw tracker output fields into rounded UI telemetry values."""
    return {
        "bpm": clean_number(tracker_state.get("bpm"), 2),
        "snr_db": clean_number(tracker_state.get("snr_db"), 2),
        "pulse_tail": tail(tracker_state.get("pulse_tail")),
        "spectrum": tracker_spectrum(tracker_state),
        "buffer_sec": clean_number(tracker_state.get("buffer_sec"), 2) or 0.0,
        "fps": clean_number(tracker_state.get("fps"), 1) or 0.0,
    }


def apply_single_clip_hold(
    clip_held: dict[str, Any],
    metrics: dict[str, Any],
    status: str,
    *,
    is_uploaded: bool,
) -> tuple[dict[str, Any], str]:
    """Hold the last loop's telemetry across EOF tracker resets on uploaded clips."""
    out = dict(metrics)
    if out["bpm"] is not None:
        clip_held.update({
            "bpm": out["bpm"],
            "snr_db": out["snr_db"],
            "pulse_tail": out["pulse_tail"],
            "spectrum": out["spectrum"],
        })
    elif is_uploaded and "bpm" in clip_held:
        out["bpm"] = clip_held["bpm"]
        out["snr_db"] = clip_held["snr_db"]
        out["pulse_tail"] = clip_held["pulse_tail"]
        out["spectrum"] = clip_held["spectrum"]
        if status == "buffering":
            status = "ready"
    return out, status


def apply_dual_clip_hold(
    clip_held: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    status: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Hold paired left/right clip telemetry across EOF resets."""
    l_out = dict(left)
    r_out = dict(right)
    if l_out["bpm"] is not None or r_out["bpm"] is not None:
        clip_held.update({
            "left_bpm": l_out["bpm"],
            "right_bpm": r_out["bpm"],
            "left_snr_db": l_out["snr_db"],
            "right_snr_db": r_out["snr_db"],
            "left_pulse": l_out["pulse_tail"],
            "right_pulse": r_out["pulse_tail"],
            "left_spectrum": l_out["spectrum"],
            "right_spectrum": r_out["spectrum"],
        })
    elif "left_bpm" in clip_held:
        l_out["bpm"] = clip_held["left_bpm"]
        r_out["bpm"] = clip_held["right_bpm"]
        l_out["snr_db"] = clip_held["left_snr_db"]
        r_out["snr_db"] = clip_held["right_snr_db"]
        l_out["pulse_tail"] = clip_held["left_pulse"]
        r_out["pulse_tail"] = clip_held["right_pulse"]
        l_out["spectrum"] = clip_held["left_spectrum"]
        r_out["spectrum"] = clip_held["right_spectrum"]
        if status == "buffering":
            status = "ready"
    return l_out, r_out, status


def build_attack_payload(
    attack_cfg: dict[str, Any],
    *,
    active: bool,
    psnr_db: float | None = None,
    clean_bpm: float | None = None,
    attacked_bpm: float | None = None,
    clean_snr_db: float | None = None,
    attacked_snr_db: float | None = None,
    clean_detector: dict[str, Any] | None = None,
    attacked_detector: dict[str, Any] | None = None,
    bypassed: bool = False,
) -> dict[str, Any]:
    """Build the Act 3 live/uploaded attack telemetry block."""
    return {
        **attack_cfg,
        "psnr_db": psnr_db,
        "clean_bpm": clean_bpm if active else None,
        "attacked_bpm": attacked_bpm if active else None,
        "clean_snr_db": clean_snr_db if active else None,
        "attacked_snr_db": attacked_snr_db if active else None,
        "clean_detector": clean_detector if active else None,
        "attacked_detector": attacked_detector if active else None,
        "bypassed": bypassed,
    }


def build_stress_payload(
    stress_cfg: dict[str, Any],
    *,
    active: bool,
    psnr_db: float | None = None,
    clean_bpm: float | None = None,
    stressed_bpm: float | None = None,
    clean_snr_db: float | None = None,
    stressed_snr_db: float | None = None,
    snr_drop_db: float | None = None,
    clean_detector: dict[str, Any] | None = None,
    stressed_detector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Act 4 live/uploaded compression stress telemetry block."""
    return {
        **stress_cfg,
        "psnr_db": psnr_db if active else None,
        "clean_bpm": clean_bpm if active else None,
        "stressed_bpm": stressed_bpm if active else None,
        "clean_snr_db": clean_snr_db if active else None,
        "stressed_snr_db": stressed_snr_db if active else None,
        "snr_drop_db": snr_drop_db if active else None,
        "clean_detector": clean_detector if active else None,
        "stressed_detector": stressed_detector if active else None,
    }


def build_idle_state(
    *,
    seq: int,
    active_act: int,
    pulse_window_sec: float,
    method: str,
    camera_source: str,
    camera_started: bool,
    simulate_deepfake: bool,
    uploaded_clip: dict[str, Any] | None,
    attack_config: dict[str, Any],
    stress_config: dict[str, Any],
    session_log: dict[str, Any],
) -> dict[str, Any]:
    """Construct the canonical baseline UI state schema for idle and non-camera states."""
    empty_spec = compute_cardiac_spectrum(None)
    return {
        "seq": seq,
        "mode": "idle",
        "active_act": active_act,
        "min_buffer_sec": 6.0,
        "pulse_window_sec": pulse_window_sec,
        "status": "idle",
        "source_title": "No source",
        "source_detail": "Start your laptop camera or upload a local video",
        "bpm": None,
        "snr_db": None,
        "buffer_sec": 0.0,
        "fps": 0.0,
        "method": method,
        "paused": False,
        "face": False,
        "error": None,
        "pulse_tail": [],
        "spectrum": empty_spec,
        "left_bpm": None,
        "right_bpm": None,
        "left_snr_db": None,
        "right_snr_db": None,
        "left_pulse": [],
        "right_pulse": [],
        "left_spectrum": empty_spec,
        "right_spectrum": empty_spec,
        "signal_quality": {
            "level": "low",
            "motion": 0.0,
            "luminance": None,
            "rois": {"forehead": False, "left_cheek": False, "right_cheek": False},
            "reason": None,
        },
        "camera_source": camera_source,
        "camera_started": camera_started,
        "camera_bpm": None,
        "camera_snr_db": None,
        "camera_buffer_sec": 0.0,
        "camera_fps": 0.0,
        "camera_pulse_tail": [],
        "camera_status": "idle",
        "camera_face": False,
        "simulate_deepfake": simulate_deepfake,
        "uploaded_clip": uploaded_clip,
        "detector_features": None,
        "detector_score": None,
        "detector_verdict": None,
        "attack_config": attack_config,
        "stress_config": stress_config,
        "session_log": session_log,
        "live_attack": build_attack_payload(attack_config, active=False),
        "live_stress": build_stress_payload(stress_config, active=False),
    }


def build_frame_state(
    idle_base: dict[str, Any],
    *,
    mode: str,
    status: str,
    min_buffer_sec: float,
    source_title: str,
    source_detail: str,
    method: str,
    paused: bool,
    face: bool,
    error: str | None,
    signal_quality: dict[str, Any],
    frame_size: list[int],
    left: dict[str, Any],
    right: dict[str, Any] | None = None,
    simulate_deepfake: bool = False,
    detector_state: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a complete per-frame state snapshot on top of ``idle_base``."""
    empty_spec = compute_cardiac_spectrum(None)
    r = right or {
        "bpm": None,
        "snr_db": None,
        "pulse_tail": [],
        "spectrum": empty_spec,
    }
    state = {
        **idle_base,
        "mode": mode,
        "min_buffer_sec": min_buffer_sec,
        "status": status,
        "source_title": source_title,
        "source_detail": source_detail,
        "bpm": left["bpm"],
        "snr_db": left["snr_db"],
        "buffer_sec": left["buffer_sec"],
        "fps": left["fps"],
        "method": method,
        "paused": paused,
        "face": face,
        "error": error,
        "simulate_deepfake": simulate_deepfake,
        "pulse_tail": left["pulse_tail"],
        "spectrum": left["spectrum"],
        "left_bpm": left["bpm"],
        "right_bpm": r["bpm"],
        "left_snr_db": left["snr_db"],
        "right_snr_db": r["snr_db"],
        "left_pulse": left["pulse_tail"],
        "right_pulse": r["pulse_tail"],
        "left_spectrum": left["spectrum"],
        "right_spectrum": r["spectrum"],
        "signal_quality": signal_quality,
        "detector_features": detector_state,
        "detector_score": detector_state.get("score") if detector_state else None,
        "detector_verdict": detector_state.get("verdict") if detector_state else None,
        "frame_size": frame_size,
    }
    if extra:
        state.update(extra)
    return state
