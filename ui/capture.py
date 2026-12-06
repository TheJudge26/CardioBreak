"""Background capture, live forensic analysis, and upload worker for CardioBreak UI."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
import traceback
from typing import Any
import uuid

import cv2
import numpy as np

from . import config
from .annotate import (
    compose_comparison,
    compose_delta_comparison,
    placeholder_frame,
    render_preview,
)
from .live_analysis import (
    STRESS_PRESETS,
    LiveDeepfakeSimulator,
    LiveDetectorAnalyzer,
    LivePulseInjector,
    LiveRPPGTracker,
    apply_compression_stress,
    compute_cardiac_spectrum,
    compute_live_skin_alpha_maps,
    evaluate_signal_quality,
)
from .manifest import DemoManifest

try:  # mediapipe is optional at import time so the UI can still explain failures
    import mediapipe as mp
except Exception:  # pragma: no cover - exercised only on unsupported installs
    mp = None

try:
    from rppg_core import (
        _extract_roi_rgb_means,
        create_face_landmarker,
        smooth_landmark_coordinates,
    )
except Exception:  # pragma: no cover
    _extract_roi_rgb_means = None
    create_face_landmarker = None
    smooth_landmark_coordinates = None

ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MB


class UploadValidationError(ValueError):
    """Typed upload validation failure with HTTP status mapping."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _clean_number(value: Any, digits: int = 3) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _tail(values: Any, max_points: int = 96) -> list[float]:
    if values is None:
        return []
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return []
    if arr.size > max_points:
        idx = np.linspace(0, arr.size - 1, max_points).astype(np.int64)
        arr = arr[idx]
    return [round(float(v), 5) for v in arr]


class PreviewWorker:
    """Owns live browser/OpenCV camera streams, uploaded/demo clip playback, and MJPEG output."""

    def __init__(
        self,
        manifest: DemoManifest,
        *,
        camera_index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        target_fps: int | None = None,
    ) -> None:
        self.manifest = manifest
        self.camera_index = config.CAMERA_INDEX if camera_index is None else camera_index
        self.width = config.PREVIEW_WIDTH if width is None else width
        self.height = config.PREVIEW_HEIGHT if height is None else height
        self.target_fps = config.PREVIEW_FPS if target_fps is None else target_fps
        self._period = 1.0 / max(self.target_fps, 1)

        self._lock = threading.Lock()
        self._analysis_lock = threading.RLock()
        self._mp_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._seq = 0
        self._source_gen = 0
        self._blank: bytes | None = None

        self._pending_source: dict[str, Any] | None = None
        self._pending_method: str | None = None
        self._pending_pause: bool | None = None
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None

        self._active_act = 1
        self._spec: dict[str, Any] | None = None
        self._cap_left: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._fps_left = 25.0
        self._fps_right = 25.0
        self._frame_index = 0
        self._started_at = time.monotonic()
        self._method = "pos"
        self._paused = False

        self._tracker_left: RealtimeRPPGTracker | None = None
        self._tracker_right: RealtimeRPPGTracker | None = None
        self._clip_detector_left = LiveDetectorAnalyzer(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=0.8, gate=0.50
        )
        self._clip_detector_right = LiveDetectorAnalyzer(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=0.8, gate=0.50
        )
        self._clip_held: dict[str, Any] = {}
        self._landmarker = None
        self._landmarker_error: str | None = None
        self._prev_left: np.ndarray | None = None
        self._prev_right: np.ndarray | None = None
        self._mp_ts = 0

        # Act 1-3 pulse tracker window (15s matches M1 gate; 6s warmup unchanged)
        # decoupled from Act 2-4 M2 detector window (10s calibrated M2 window).
        self._pulse_window_sec = 15.0

        # Act 4 live compression & window stress configuration + session scorecard
        self._stress_preset = "500k"
        self._stress_input = "raw"
        self._stress_window_sec = 10.0
        self._last_stress_psnr_db: float | None = None
        self._session_log: dict[str, Any] = self._empty_session_log()

        # Live camera state (browser WebSocket or server OpenCV)
        self._cap_camera: cv2.VideoCapture | None = None
        self._camera_source: str = "browser"
        self._camera_started = False
        self._camera_started_at = time.monotonic()
        self._camera_stopped_at = 0.0
        self._tracker_camera: LiveRPPGTracker = self._new_tracker()
        self._tracker_attacked: LiveRPPGTracker = self._new_tracker()
        self._prev_camera: np.ndarray | None = None

        # Act 2 & Act 3 forensic analysis & attack configuration
        self._simulate_deepfake = False
        self._left_mode = "simulated_fake"
        self._view_mode = "split"
        self._deepfake_sim = LiveDeepfakeSimulator(seed=101)
        self._live_detector = LiveDetectorAnalyzer(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
        )
        self._live_detector_attacked = LiveDetectorAnalyzer(
            window_sec=10.0, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
        )
        self._live_injector = LivePulseInjector(
            variant="b", target_bpm=105.0, amplitude=1.8, visual_boost=1.0, seed=42
        )
        self._last_psnr_db: float | None = None

        # Sticky uploaded clip storage (cleaned up in stop())
        self._upload_tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._uploaded_clip: dict[str, Any] | None = None

        self._state: dict[str, Any] = self._idle_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown.clear()
        self._thread = threading.Thread(target=self._run, name="cardiobreak-preview", daemon=True)
        self._thread.start()

    def is_shutting_down(self) -> bool:
        return self._shutdown.is_set()

    def wait_tick(self, timeout: float = 0.03) -> bool:
        """Wait up to ``timeout`` seconds, waking immediately on worker shutdown."""
        return self._shutdown.wait(timeout)

    def stop(self) -> None:
        self._shutdown.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._close_captures()
        self._close_camera()
        self._cleanup_upload_dir()
        with self._mp_lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None

    def _cleanup_upload_dir(self) -> None:
        with self._lock:
            self._uploaded_clip = None
            tempdir = self._upload_tempdir
            self._upload_tempdir = None
        if tempdir is not None:
            try:
                tempdir.cleanup()
            except Exception:
                pass

    def uploaded_clip_spec(self, act: int) -> dict[str, Any] | None:
        """Return a thread-safe source spec for the active uploaded clip, if any."""
        with self._lock:
            if self._uploaded_clip is None:
                return None
            uploaded = dict(self._uploaded_clip)
        return self._build_uploaded_spec(uploaded, act)

    def _attack_config_dict(self) -> dict[str, Any]:
        return {
            **self._live_injector.config_dict(),
            "left_mode": self._left_mode,
            "view_mode": self._view_mode,
        }

    def _uploaded_public(self) -> dict[str, Any] | None:
        if self._uploaded_clip is None:
            return None
        return {
            "name": self._uploaded_clip["name"],
            "duration_sec": self._uploaded_clip["duration_sec"],
            "fps": self._uploaded_clip["fps"],
            "short_warning": self._uploaded_clip.get("short_warning"),
        }

    @staticmethod
    def _empty_session_log() -> dict[str, Any]:
        return {
            "act1": None,
            "act2_real": None,
            "act2_sim_fake": None,
            "act2_uploaded": None,
            "act3": None,
            "act4_sweep": {},
            "act4_sweep_by_input": {"raw": {}, "injected": {}},
        }

    def _stress_config_dict(self) -> dict[str, Any]:
        meta = STRESS_PRESETS[self._stress_preset]
        return {
            "preset": self._stress_preset,
            "kbps": meta["kbps"],
            "label": meta["label"],
            "input_mode": self._stress_input,
            "window_sec": self._stress_window_sec,
        }

    def _session_log_snapshot(self) -> dict[str, Any]:
        by_input = self._session_log.get("act4_sweep_by_input") or {"raw": {}, "injected": {}}
        return {
            "act1": dict(self._session_log["act1"]) if self._session_log["act1"] else None,
            "act2_real": dict(self._session_log["act2_real"]) if self._session_log["act2_real"] else None,
            "act2_sim_fake": (
                dict(self._session_log["act2_sim_fake"]) if self._session_log["act2_sim_fake"] else None
            ),
            "act2_uploaded": (
                dict(self._session_log["act2_uploaded"]) if self._session_log.get("act2_uploaded") else None
            ),
            "act3": dict(self._session_log["act3"]) if self._session_log["act3"] else None,
            "act4_sweep": {k: dict(v) for k, v in self._session_log["act4_sweep"].items()},
            "act4_sweep_by_input": {
                "raw": {k: dict(v) for k, v in (by_input.get("raw") or {}).items()},
                "injected": {k: dict(v) for k, v in (by_input.get("injected") or {}).items()},
            },
        }

    def _effective_tracker_window(self, mode: str | None = None) -> float:
        """Return the active pulse window (Act 4 stress uses _stress_window_sec; Acts 1-3 use _pulse_window_sec)."""
        active_mode = mode if mode is not None else (self._spec or {}).get("mode")
        if active_mode in ("live_stress", "uploaded_stress"):
            return self._stress_window_sec
        return self._pulse_window_sec

    def set_pulse_window(self, window_sec: float) -> dict[str, Any]:
        """Update the Acts 1-3 rolling rPPG pulse window (6, 10, or 15 s) without altering Act 4 settings."""
        w_val = float(window_sec)
        if w_val not in (6.0, 10.0, 15.0):
            raise ValueError(f"pulse window_sec must be 6, 10, or 15 (got {window_sec})")

        with self._analysis_lock:
            with self._lock:
                prev_win = self._pulse_window_sec
                self._pulse_window_sec = w_val
                active_mode = (self._spec or {}).get("mode")
                if w_val != prev_win and active_mode not in ("live_stress", "uploaded_stress"):
                    self._tracker_camera = self._new_tracker(window_sec=w_val)
                    self._tracker_attacked = self._new_tracker(window_sec=w_val)
                    if self._tracker_left is not None:
                        min_s = self._tracker_left.min_seconds
                        self._tracker_left = self._new_tracker(min_seconds=min_s, window_sec=w_val)
                    if self._tracker_right is not None:
                        min_s = self._tracker_right.min_seconds
                        self._tracker_right = self._new_tracker(min_seconds=min_s, window_sec=w_val)
                    self._clip_held.clear()
                self._state["pulse_window_sec"] = self._pulse_window_sec
                return dict(self._state)

    def set_stress_config(
        self,
        *,
        preset: str | None = None,
        input_mode: str | None = None,
        window_sec: float | None = None,
    ) -> dict[str, Any]:
        """Update Act 4 live compression stress preset, input source, or analysis window."""
        if preset is not None and preset not in STRESS_PRESETS:
            raise ValueError(f"Unsupported stress preset: {preset}")
        if input_mode is not None and input_mode not in ("raw", "injected"):
            raise ValueError(f"Unsupported stress input_mode: {input_mode}")
        if window_sec is not None:
            w_val = float(window_sec)
            if w_val not in (6.0, 10.0, 15.0):
                raise ValueError(f"window_sec must be 6, 10, or 15 (got {window_sec})")
        else:
            w_val = None

        with self._analysis_lock:
            with self._lock:
                prev_preset = self._stress_preset
                prev_input = self._stress_input
                prev_window = self._stress_window_sec

                if preset is not None:
                    self._stress_preset = preset
                if input_mode is not None:
                    self._stress_input = input_mode
                if w_val is not None:
                    self._stress_window_sec = w_val

                active_mode = (self._spec or {}).get("mode")
                in_stress = active_mode in ("live_stress", "uploaded_stress")

                if self._stress_window_sec != prev_window:
                    win = self._stress_window_sec
                    if in_stress:
                        self._tracker_camera = self._new_tracker(window_sec=win)
                        self._tracker_attacked = self._new_tracker(window_sec=win)
                        if self._tracker_left is not None:
                            min_s = self._tracker_left.min_seconds
                            self._tracker_left = self._new_tracker(min_seconds=min_s, window_sec=win)
                        if self._tracker_right is not None:
                            min_s = self._tracker_right.min_seconds
                            self._tracker_right = self._new_tracker(min_seconds=min_s, window_sec=win)
                    self._live_detector = LiveDetectorAnalyzer(
                        window_sec=win, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
                    )
                    self._live_detector_attacked = LiveDetectorAnalyzer(
                        window_sec=win, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
                    )
                    self._clip_detector_left = LiveDetectorAnalyzer(
                        window_sec=win,
                        min_seconds=self._clip_detector_left.min_seconds,
                        update_interval_sec=0.8,
                        gate=0.50,
                    )
                    self._clip_detector_right = LiveDetectorAnalyzer(
                        window_sec=win,
                        min_seconds=self._clip_detector_right.min_seconds,
                        update_interval_sec=0.8,
                        gate=0.50,
                    )
                    self._clip_held.clear()
                    self._last_stress_psnr_db = None
                elif self._stress_input != prev_input:
                    self._tracker_camera.reset()
                    self._tracker_attacked.reset()
                    self._live_detector.reset()
                    self._live_detector_attacked.reset()
                    if self._tracker_left is not None:
                        self._tracker_left.reset()
                    if self._tracker_right is not None:
                        self._tracker_right.reset()
                    self._clip_detector_left.reset()
                    self._clip_detector_right.reset()
                    self._live_injector.reset()
                    self._clip_held.clear()
                    self._last_stress_psnr_db = None
                elif self._stress_preset != prev_preset:
                    self._tracker_attacked.reset()
                    self._live_detector_attacked.reset()
                    if self._tracker_right is not None:
                        self._tracker_right.reset()
                    self._clip_detector_right.reset()
                    self._clip_held.clear()
                    self._last_stress_psnr_db = None

                scfg = self._stress_config_dict()
                self._state["stress_config"] = scfg
                self._state["pulse_window_sec"] = self._pulse_window_sec
                if isinstance(self._state.get("live_stress"), dict):
                    self._state["live_stress"] = {**self._state["live_stress"], **scfg}
                return dict(self._state)

    def clear_session_log(self) -> dict[str, Any]:
        """Reset recorded live session scorecard metrics."""
        with self._lock:
            self._session_log = self._empty_session_log()
            self._state["session_log"] = self._session_log_snapshot()
            return dict(self._state)

    def session_report(self) -> dict[str, Any]:
        """Return a JSON-exportable snapshot of this live session vs published metrics."""
        with self._lock:
            return {
                "exported_at_unix": round(time.time(), 1),
                "method": self._method,
                "pulse_window_sec": self._pulse_window_sec,
                "attack_config": self._attack_config_dict(),
                "stress_config": self._stress_config_dict(),
                "session_log": self._session_log_snapshot(),
                "published_metrics": self.manifest.data.get("metrics", {}),
            }

    def set_act(self, act: int) -> dict[str, Any]:
        """Track active UI act and resolve sticky uploaded clip, live camera, or demo clip."""
        act_clamped = max(1, min(int(act), 4))
        with self._analysis_lock:
            with self._lock:
                prev_act = self._active_act
                self._active_act = act_clamped
                if act_clamped != 2 and self._simulate_deepfake:
                    self._simulate_deepfake = False
                    self._deepfake_sim.reset()
                    self._live_detector.reset()
                    self._tracker_camera.reset()
                    self._state["simulate_deepfake"] = False
                uploaded = self._uploaded_clip
                cam_started = self._camera_started
                cam_source = self._camera_source
                variant = self._live_injector.variant

        selected: dict[str, Any] | None = None
        if uploaded is not None:
            selected = self._build_uploaded_spec(uploaded, act_clamped)
        elif act_clamped == 1:
            selected = (
                {**(self.manifest.resolve(None, "camera") or {}), "camera_source": cam_source}
                if cam_started
                else None
            )
        elif act_clamped == 2:
            selected = (
                {**(self.manifest.resolve(None, "camera") or {}), "camera_source": cam_source}
                if cam_started
                else self.manifest.resolve(None, "fake")
            )
        elif act_clamped == 3:
            selected = (
                {
                    **(self.manifest.resolve(None, "live_attack", variant) or {}),
                    "camera_source": cam_source,
                }
                if cam_started
                else self.manifest.resolve(None, "compare", variant)
            )
        elif act_clamped == 4:
            selected = (
                {
                    **(self.manifest.resolve(None, "live_stress") or {}),
                    "camera_source": cam_source,
                }
                if cam_started
                else None
            )
        self.set_source(selected)
        return {
            "act": act_clamped,
            "available": selected is not None or act_clamped == 4,
            "state": self.state(),
        }

    def _build_uploaded_spec(self, uploaded: dict[str, Any], act: int) -> dict[str, Any]:
        if act == 4:
            mode = "uploaded_stress"
            detail = f"Uploaded clip · M4 compression stress ({STRESS_PRESETS[self._stress_preset]['label']})"
        elif act == 3:
            mode = "uploaded_attack"
            detail = f"Uploaded clip · live Variant {self._live_injector.variant.upper()} injection"
        else:
            mode = "uploaded_clip"
            detail = f"Uploaded clip · {uploaded['duration_sec']:.1f}s @ {uploaded['fps']:.0f} fps"
        return {
            "mode": mode,
            "title": uploaded["name"],
            "detail": detail,
            "path": uploaded["path"],
            "duration_sec": uploaded["duration_sec"],
            "variant": self._live_injector.variant,
        }

    @staticmethod
    def validate_upload_filename(filename: str) -> tuple[str, str]:
        """Validate upload filename extension and return (clean_name, lowercase_suffix)."""
        clean_name = Path(filename or "").name.strip()
        suffix = Path(clean_name).suffix.lower()
        if not clean_name or suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise UploadValidationError(
                415,
                f"Unsupported video format '{suffix or 'unknown'}'. Use .mp4, .avi, .mkv, or .mov.",
            )
        return clean_name, suffix

    def allocate_upload_path(self, suffix: str) -> Path:
        """Allocate a safe UUID file path inside the worker's upload temp directory."""
        with self._lock:
            if self._upload_tempdir is None:
                self._upload_tempdir = tempfile.TemporaryDirectory(prefix="cardiobreak_ui_")
            tempdir_name = self._upload_tempdir.name
        return Path(tempdir_name) / f"{uuid.uuid4().hex}{suffix}"

    def activate_upload_file(
        self,
        dest: Path,
        clean_name: str,
        *,
        act: int | None = None,
    ) -> dict[str, Any]:
        """Verify an already-written video file via OpenCV and activate it as the stage source."""
        cap = cv2.VideoCapture(str(dest))
        try:
            if not cap.isOpened():
                raise UploadValidationError(422, f"Could not decode video file: {clean_name}")
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise UploadValidationError(422, f"Video contains no readable frames: {clean_name}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 0 or fps > 240:
                fps = 25.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                frame_count = 1
                while True:
                    more, _ = cap.read()
                    if not more:
                        break
                    frame_count += 1
            duration_sec = float(frame_count / fps)
        except UploadValidationError:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            cap.release()

        short_warning = (
            f"Short clip ({duration_sec:.1f}s) — needs ≥ 4.0s for reliable BPM & M2 scoring."
            if duration_sec < 4.0
            else None
        )

        uploaded_info = {
            "path": str(dest),
            "name": clean_name,
            "duration_sec": round(duration_sec, 1),
            "fps": round(fps, 1),
            "short_warning": short_warning,
        }
        with self._lock:
            old = self._uploaded_clip
            self._uploaded_clip = uploaded_info
            target_act = max(1, min(int(act), 4)) if act is not None else self._active_act
            self._active_act = target_act

        if old is not None:
            try:
                Path(old["path"]).unlink(missing_ok=True)
            except OSError:
                pass

        spec = self._build_uploaded_spec(uploaded_info, target_act)
        return self.set_source(spec)

    def save_and_activate_upload(
        self,
        raw_bytes: bytes,
        filename: str,
        *,
        act: int | None = None,
    ) -> dict[str, Any]:
        """Validate, store, and activate an uploaded local video clip from memory bytes."""
        clean_name, suffix = self.validate_upload_filename(filename)
        if not raw_bytes:
            raise UploadValidationError(400, "Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise UploadValidationError(413, "Uploaded video exceeds the 150 MB local limit.")
        dest = self.allocate_upload_path(suffix)
        dest.write_bytes(raw_bytes)
        return self.activate_upload_file(dest, clean_name, act=act)

    def clear_uploaded_video(self) -> dict[str, Any]:
        """Remove sticky uploaded clip and return to laptop camera or idle."""
        with self._lock:
            old = self._uploaded_clip
            self._uploaded_clip = None
            cam_started = self._camera_started
            cam_source = self._camera_source
            act = self._active_act
            variant = self._live_injector.variant
        if old is not None:
            try:
                Path(old["path"]).unlink(missing_ok=True)
            except OSError:
                pass
        if cam_started:
            kind = "live_stress" if act == 4 else ("live_attack" if act == 3 else "camera")
            spec = self.manifest.resolve(None, kind, variant)
            if spec is not None:
                spec["camera_source"] = cam_source
            return self.set_source(spec)
        return self.set_source(None)

    def set_detector_config(self, *, simulate_deepfake: bool | None = None) -> dict[str, Any]:
        """Toggle Act 2 live deepfake simulation cleanly."""
        with self._analysis_lock:
            with self._lock:
                if simulate_deepfake is not None:
                    new_val = bool(simulate_deepfake)
                    if new_val != self._simulate_deepfake:
                        self._simulate_deepfake = new_val
                        self._deepfake_sim.reset()
                        self._live_detector.reset()
                        self._tracker_camera.reset()
                        self._clip_detector_left.reset()
                        self._clip_held.clear()
                self._state["simulate_deepfake"] = self._simulate_deepfake
                return dict(self._state)

    def set_attack_config(
        self,
        *,
        variant: str | None = None,
        target_bpm: float | None = None,
        amplitude: float | None = None,
        visual_boost: float | None = None,
        left_mode: str | None = None,
        view_mode: str | None = None,
    ) -> dict[str, Any]:
        """Update real-time Act 3 synthetic pulse injector and view settings.

        Changing ``view_mode`` (``split`` / ``delta`` / ``boost``) is display-only
        and never resets measurement buffers or alters measured PSNR/verdicts.
        """
        if left_mode is not None and left_mode not in ("simulated_fake", "original"):
            raise ValueError(f"Unsupported left_mode: {left_mode}")
        if view_mode is not None and view_mode not in ("split", "delta", "boost"):
            raise ValueError(f"Unsupported view_mode: {view_mode}")

        with self._analysis_lock:
            with self._lock:
                prev_cfg = self._live_injector.config_dict()
                prev_left_mode = self._left_mode
                cfg = self._live_injector.configure(
                    variant=variant,
                    target_bpm=target_bpm,
                    amplitude=amplitude,
                    visual_boost=visual_boost,
                )
                if left_mode is not None:
                    self._left_mode = left_mode
                if view_mode is not None:
                    self._view_mode = view_mode

                if self._left_mode != prev_left_mode:
                    self._deepfake_sim.reset()
                    self._tracker_camera.reset()
                    self._tracker_attacked.reset()
                    self._live_detector.reset()
                    self._live_detector_attacked.reset()
                    self._live_injector.reset()
                    self._clip_held.clear()
                    self._last_psnr_db = None
                elif (
                    cfg["variant"] != prev_cfg["variant"]
                    or cfg["target_bpm"] != prev_cfg["target_bpm"]
                    or cfg["amplitude"] != prev_cfg["amplitude"]
                ):
                    self._tracker_attacked.reset()
                    self._live_detector_attacked.reset()
                    self._clip_detector_right.reset()
                    if self._tracker_right is not None:
                        self._tracker_right.reset()
                    self._live_injector.reset()
                    self._clip_held.clear()

                full_cfg = self._attack_config_dict()
                self._state["attack_config"] = full_cfg
                if isinstance(self._state.get("live_attack"), dict):
                    self._state["live_attack"] = {**self._state["live_attack"], **full_cfg}
                return dict(self._state)

    def restart(self) -> dict[str, Any]:
        """Reset all UI modes, trackers, buffers, and uploaded clips cleanly to Act 1 defaults."""
        with self._analysis_lock:
            with self._lock:
                old_upload = self._uploaded_clip
                self._uploaded_clip = None
                self._active_act = 1
                self._method = "pos"
                self._pending_method = None
                self._paused = False
                self._pending_pause = None
                self._simulate_deepfake = False
                self._left_mode = "simulated_fake"
                self._view_mode = "split"
                self._live_injector.configure(
                    variant="b", target_bpm=105.0, amplitude=1.8, visual_boost=1.0
                )
                self._live_injector.reset()
                self._deepfake_sim.reset()
                self._stress_preset = "500k"
                self._stress_input = "raw"
                self._stress_window_sec = 10.0
                self._pulse_window_sec = 15.0
                self._tracker_camera = self._new_tracker("pos", window_sec=15.0)
                self._tracker_attacked = self._new_tracker("pos", window_sec=15.0)
                self._live_detector = LiveDetectorAnalyzer(
                    window_sec=10.0, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
                )
                self._live_detector_attacked = LiveDetectorAnalyzer(
                    window_sec=10.0, min_seconds=6.0, update_interval_sec=1.0, gate=0.50
                )
                self._last_psnr_db = None
                self._last_stress_psnr_db = None
                self._session_log = self._empty_session_log()
                self._clip_held.clear()
                cam_started = self._camera_started
                cam_source = self._camera_source

            if old_upload is not None:
                try:
                    Path(old_upload["path"]).unlink(missing_ok=True)
                except OSError:
                    pass

            selected = self.manifest.resolve(None, "camera") if cam_started else None
            if selected is not None and cam_source:
                selected["camera_source"] = cam_source
            return self.set_source(selected)

    def set_source(self, spec: dict[str, Any] | None) -> dict[str, Any]:
        with self._analysis_lock:
            with self._lock:
                self._source_gen += 1
                normalized = dict(spec) if spec is not None else {"mode": "idle"}
                mode = normalized.get("mode", "idle")
                if mode in ("camera", "live_attack", "live_stress"):
                    prev_mode = (self._spec or {}).get("mode")
                    cam_src = normalized.get("camera_source") or self._camera_source or "browser"
                    normalized["camera_source"] = cam_src
                    self._camera_source = cam_src
                    if mode == "live_attack" and normalized.get("variant") in ("a", "b", "c"):
                        self._live_injector.configure(variant=normalized["variant"])
                    if mode != "camera" and self._simulate_deepfake:
                        self._simulate_deepfake = False
                    if prev_mode != mode:
                        target_win = self._effective_tracker_window(mode)
                        self._deepfake_sim.reset()
                        self._tracker_camera = self._new_tracker(window_sec=target_win)
                        self._tracker_attacked = self._new_tracker(window_sec=target_win)
                        self._live_detector = LiveDetectorAnalyzer(
                            window_sec=self._stress_window_sec,
                            min_seconds=6.0,
                            update_interval_sec=1.0,
                            gate=0.50,
                        )
                        self._live_detector_attacked = LiveDetectorAnalyzer(
                            window_sec=self._stress_window_sec,
                            min_seconds=6.0,
                            update_interval_sec=1.0,
                            gate=0.50,
                        )
                        self._live_injector.reset()
                        self._last_psnr_db = None
                        self._last_stress_psnr_db = None
                    if cam_src == "browser":
                        # Release any open clip or OpenCV camera captures immediately for browser webcam.
                        self._close_captures()
                        self._close_camera()
                        self._camera_stopped_at = 0.0
                        self._spec = normalized
                        self._paused = False
                        self._pending_source = None
                        self._clip_held.clear()
                        default_title = (
                            "Live camera · M4 compression stress"
                            if mode == "live_stress"
                            else ("Live camera · pulse injection" if mode == "live_attack" else "Laptop camera")
                        )
                        self._state = {
                            **self._state,
                            "mode": mode,
                            "active_act": self._active_act,
                            "min_buffer_sec": 6.0,
                            "pulse_window_sec": self._pulse_window_sec,
                            "camera_source": "browser",
                            "source_title": normalized.get("title", default_title),
                            "source_detail": normalized.get("detail", ""),
                            "status": self._state.get("camera_status") if self._camera_started else "opening",
                            "error": None,
                            "paused": False,
                            "simulate_deepfake": self._simulate_deepfake,
                            "uploaded_clip": self._uploaded_public(),
                            "attack_config": self._attack_config_dict(),
                            "stress_config": self._stress_config_dict(),
                            "session_log": self._session_log_snapshot(),
                            "seq": self._seq,
                        }
                        return dict(self._state)

                self._pending_source = normalized
                if spec is None or mode == "idle":
                    self._close_captures()
                    self._spec = None
                    self._state = self._idle_state()
                else:
                    self._state = {
                        **self._idle_state(),
                        "mode": mode,
                        "active_act": self._active_act,
                        "camera_source": self._camera_source,
                        "source_title": normalized.get("title", ""),
                        "source_detail": normalized.get("detail", ""),
                        "status": "opening",
                        "error": None,
                        "paused": False,
                        "simulate_deepfake": self._simulate_deepfake if mode == "camera" else False,
                        "uploaded_clip": self._uploaded_public(),
                        "attack_config": self._attack_config_dict(),
                        "stress_config": self._stress_config_dict(),
                        "session_log": self._session_log_snapshot(),
                    }
                self._state["seq"] = self._seq
                return dict(self._state)

    def stop_camera(self) -> dict[str, Any]:
        """Release camera capture and reset live trackers cleanly."""
        with self._analysis_lock:
            self._close_camera()
            with self._lock:
                self._source_gen += 1
                self._camera_stopped_at = time.monotonic()
                self._camera_started = False
                self._prev_camera = None
                self._tracker_camera.reset()
                self._tracker_attacked.reset()
                self._live_detector.reset()
                self._live_detector_attacked.reset()
                self._live_injector.reset()
                self._deepfake_sim.reset()
                self._last_psnr_db = None
                self._last_stress_psnr_db = None
                if (self._spec or {}).get("mode") in ("camera", "live_attack", "live_stress"):
                    self._spec = None
                    self._pending_source = {"mode": "idle"}
                    self._latest_jpeg = None
                    self._state = self._idle_state()
                else:
                    self._state["camera_started"] = False
                    self._state["camera_status"] = "idle"
                    self._state["camera_face"] = False
                return dict(self._state)

    def set_method(self, method: str) -> dict[str, Any]:
        method = method.lower()
        if method not in ("pos", "chrom"):
            raise ValueError("method must be 'pos' or 'chrom'")
        with self._analysis_lock:
            with self._lock:
                self._pending_method = method
                self._method = method
                active_win = self._effective_tracker_window()
                self._tracker_camera = self._new_tracker(method, window_sec=active_win)
                self._tracker_attacked = self._new_tracker(method, window_sec=active_win)
                self._state["method"] = method
                if self._paused:
                    empty_spec = compute_cardiac_spectrum(None)
                    self._state.update({
                        "bpm": None,
                        "snr_db": None,
                        "buffer_sec": 0.0,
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
                    })
                return dict(self._state)

    def set_paused(self, paused: bool) -> dict[str, Any]:
        with self._lock:
            self._pending_pause = bool(paused)
            self._paused = bool(paused)
            self._state["paused"] = bool(paused)
            return dict(self._state)

    def snapshot(self) -> tuple[bytes | None, dict[str, Any], int]:
        with self._lock:
            return self._latest_jpeg, dict(self._state), self._seq

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def blank_jpeg(self) -> bytes:
        with self._lock:
            if self._blank is None:
                frame = placeholder_frame(self.width, self.height)
                ok, encoded = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                if not ok:
                    raise RuntimeError("Could not encode placeholder frame")
                self._blank = encoded.tobytes()
            return self._blank

    def ingest_browser_frame(
        self,
        jpeg_bytes: bytes,
        timestamp_sec: float | None = None,
    ) -> dict[str, Any]:
        """Decode and process a webcam frame streamed from the browser over WebSocket."""
        arrived_at = time.monotonic()
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Invalid JPEG camera frame")

        with self._lock:
            if arrived_at < self._camera_stopped_at:
                return dict(self._state)
            if not self._camera_started:
                self._camera_started_at = arrived_at
            self._camera_started = True
            self._camera_source = "browser"
            if self._spec is None or self._spec.get("mode") == "idle":
                self._spec = {
                    "mode": "camera",
                    "camera_source": "browser",
                    "title": "Laptop camera",
                    "detail": "Browser webcam · MediaPipe Face Landmarker",
                }
            active_mode = (self._spec or {}).get("mode", "camera")
            paused = self._paused
            expected_gen = self._source_gen

        # Do not run MediaPipe or mutate trackers while an uploaded/demo clip owns the stage.
        if active_mode not in ("camera", "live_attack", "live_stress"):
            return self.state()

        if paused:
            return self.state()

        ts = (
            float(timestamp_sec)
            if timestamp_sec is not None and np.isfinite(timestamp_sec)
            else time.monotonic() - self._camera_started_at
        )
        return self._process_live_camera_frame(
            frame,
            ts,
            source="browser",
            publish_to_stage=True,
            live_attack=active_mode == "live_attack",
            live_stress=active_mode == "live_stress",
            expected_gen=expected_gen,
        )

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _idle_state(self) -> dict[str, Any]:
        cfg = self._attack_config_dict()
        empty_spec = compute_cardiac_spectrum(None)
        return {
            "seq": self._seq,
            "mode": "idle",
            "active_act": self._active_act,
            "min_buffer_sec": 6.0,
            "pulse_window_sec": self._pulse_window_sec,
            "status": "idle",
            "source_title": "No source",
            "source_detail": "Start your laptop camera or upload a local video",
            "bpm": None,
            "snr_db": None,
            "buffer_sec": 0.0,
            "fps": 0.0,
            "method": self._method,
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
            "camera_source": self._camera_source,
            "camera_started": self._camera_started,
            "camera_bpm": None,
            "camera_snr_db": None,
            "camera_buffer_sec": 0.0,
            "camera_fps": 0.0,
            "camera_pulse_tail": [],
            "camera_status": "idle",
            "camera_face": False,
            "simulate_deepfake": self._simulate_deepfake,
            "uploaded_clip": self._uploaded_public(),
            "detector_features": None,
            "detector_score": None,
            "detector_verdict": None,
            "attack_config": cfg,
            "stress_config": self._stress_config_dict(),
            "session_log": self._session_log_snapshot(),
            "live_attack": {
                **cfg,
                "psnr_db": None,
                "clean_bpm": None,
                "attacked_bpm": None,
                "clean_snr_db": None,
                "attacked_snr_db": None,
                "clean_detector": None,
                "attacked_detector": None,
                "bypassed": False,
            },
            "live_stress": {
                **self._stress_config_dict(),
                "psnr_db": None,
                "clean_bpm": None,
                "stressed_bpm": None,
                "clean_snr_db": None,
                "stressed_snr_db": None,
                "snr_drop_db": None,
                "clean_detector": None,
                "stressed_detector": None,
            },
        }

    def _publish(
        self,
        frame: np.ndarray,
        state: dict[str, Any],
        *,
        expected_gen: int | None = None,
    ) -> dict[str, Any]:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        with self._lock:
            if expected_gen is not None and expected_gen != self._source_gen:
                return dict(self._state)
            self._latest_jpeg = encoded.tobytes()
            self._seq += 1
            published = dict(state)
            published["seq"] = self._seq
            published["active_act"] = self._active_act
            published["pulse_window_sec"] = self._pulse_window_sec
            published["camera_started"] = self._camera_started
            published["camera_source"] = self._camera_source
            published["uploaded_clip"] = self._uploaded_public()
            published["attack_config"] = self._attack_config_dict()
            published["stress_config"] = self._stress_config_dict()
            published["session_log"] = self._session_log_snapshot()
            if published.get("mode") == "camera":
                published["simulate_deepfake"] = self._simulate_deepfake
            self._state = published
            return dict(published)

    # ------------------------------------------------------------------
    # Capture lifecycle
    # ------------------------------------------------------------------
    def _open_video(self, path: str) -> tuple[cv2.VideoCapture | None, float]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            return None, 25.0
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0 or fps > 240:
            fps = 25.0
        return capture, fps

    def _open_camera(self) -> cv2.VideoCapture | None:
        backends = []
        if os.name == "nt":
            backends.append(cv2.CAP_DSHOW)
        backends.append(cv2.CAP_ANY)
        for backend in backends:
            capture = cv2.VideoCapture(self.camera_index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return capture
            capture.release()
        return None

    def _close_captures(self) -> None:
        for capture in (self._cap_left, self._cap_right):
            if capture is not None:
                capture.release()
        self._cap_left = None
        self._cap_right = None

    def _close_camera(self) -> None:
        if self._cap_camera is not None:
            self._cap_camera.release()
            self._cap_camera = None

    def _ensure_opencv_camera(self) -> bool:
        if self._cap_camera is not None and self._cap_camera.isOpened():
            return True
        self._close_camera()
        capture = self._open_camera()
        if capture is None:
            return False
        self._cap_camera = capture
        self._camera_started = True
        self._camera_source = "opencv"
        self._camera_started_at = time.monotonic()
        self._tracker_camera.reset()
        self._tracker_attacked.reset()
        self._live_detector.reset()
        self._live_detector_attacked.reset()
        self._deepfake_sim.reset()
        self._prev_camera = None
        return True

    def _new_tracker(
        self,
        method: str | None = None,
        *,
        min_seconds: float = 6.0,
        window_sec: float | None = None,
    ) -> LiveRPPGTracker:
        win = float(window_sec if window_sec is not None else self._effective_tracker_window())
        win = max(6.0, win)
        return LiveRPPGTracker(
            window_sec=win,
            min_seconds=min(min_seconds, win),
            update_interval_sec=0.5,
            method=method or self._method,
        )

    @staticmethod
    def _tracker_spectrum(tracker_state: dict[str, Any]) -> dict[str, Any]:
        spec = tracker_state.get("spectrum")
        if isinstance(spec, dict) and "power" in spec:
            return spec
        return compute_cardiac_spectrum(tracker_state.get("pulse_tail"), fs=30.0)

    def _ensure_landmarker(self) -> None:
        with self._mp_lock:
            if self._landmarker is not None or self._landmarker_error is not None:
                return
            if mp is None or create_face_landmarker is None:
                self._landmarker_error = "MediaPipe is not installed in this environment."
                return
            try:
                self._landmarker = create_face_landmarker(
                    str(self.manifest.model_path),
                    auto_download=True,
                    min_detection_confidence=0.35,
                )
            except Exception as exc:
                self._landmarker_error = f"Face Landmarker unavailable: {exc}"

    def _apply_pending(self) -> None:
        with self._analysis_lock:
            with self._lock:
                source = self._pending_source
                method = self._pending_method
                paused = self._pending_pause
                self._pending_source = None
                self._pending_method = None
                self._pending_pause = None

            if method is not None:
                self._method = method
                self._clip_held.clear()
                if self._tracker_left is not None:
                    min_s = self._tracker_left.min_seconds
                    active_win = self._effective_tracker_window()
                    self._tracker_left = self._new_tracker(method, min_seconds=min_s, window_sec=active_win)
                    self._tracker_right = (
                        self._new_tracker(method, min_seconds=min_s, window_sec=active_win)
                        if self._tracker_right is not None
                        else None
                    )
                    self._prev_left = None
                    self._prev_right = None

            if paused is not None:
                self._paused = paused

            if source is None:
                return

            self._close_captures()
            mode = source.get("mode")
            if mode == "idle":
                self._spec = None
                self._close_camera()
                with self._lock:
                    self._state = self._idle_state()
                return

            self._spec = source
            self._frame_index = 0
            self._started_at = time.monotonic()
            self._prev_left = None
            self._prev_right = None
            self._tracker_left = None
            self._tracker_right = None
            self._clip_held.clear()
            self._landmarker_error = None
            self._paused = False

            self._ensure_landmarker()

            if mode in ("camera", "live_attack", "live_stress"):
                cam_src = source.get("camera_source", "browser")
                self._camera_source = cam_src
                if cam_src == "opencv":
                    if not self._ensure_opencv_camera():
                        self._fail(
                            f"Could not open server OpenCV camera index {self.camera_index}. "
                            "Use Browser webcam mode instead (works on WSL2, Windows, Linux, and macOS)."
                        )
                        return
                    self._publish_state_only(
                        status="buffering",
                        error=None,
                        min_buffer_sec=6.0,
                        source_title=source.get("title", "Live camera"),
                        source_detail=source.get("detail", ""),
                    )
                else:
                    self._close_camera()
                    self._publish_state_only(
                        status="buffering" if self._camera_started else "opening",
                        error=None,
                        min_buffer_sec=6.0,
                        source_title=source.get("title", "Laptop camera"),
                        source_detail=source.get("detail", ""),
                    )
                return

            duration = float(source.get("duration_sec") or 10.0)
            is_short_upload = mode in ("uploaded_clip", "uploaded_attack", "uploaded_stress") and duration < 6.5
            tracker_min_sec = 4.0 if is_short_upload else 6.0
            det_min_sec = max(3.5, min(4.0, duration - 0.35)) if is_short_upload else 6.0
            clip_win = self._effective_tracker_window(mode)
            self._tracker_left = self._new_tracker(min_seconds=tracker_min_sec, window_sec=clip_win)
            self._clip_detector_left = LiveDetectorAnalyzer(
                window_sec=self._stress_window_sec,
                min_seconds=det_min_sec,
                update_interval_sec=0.8,
                gate=0.50,
            )
            self._clip_detector_right = LiveDetectorAnalyzer(
                window_sec=self._stress_window_sec,
                min_seconds=det_min_sec,
                update_interval_sec=0.8,
                gate=0.50,
            )

            if mode in ("clip", "uploaded_clip", "uploaded_attack", "uploaded_stress"):
                capture, fps = self._open_video(source["path"])
                if capture is None:
                    self._fail(f"Could not open clip: {Path(source['path']).name}")
                    return
                self._cap_left = capture
                self._fps_left = fps
                if mode in ("uploaded_attack", "uploaded_stress"):
                    self._tracker_right = self._new_tracker(min_seconds=tracker_min_sec, window_sec=clip_win)
                    self._live_injector.reset()
                    self._last_psnr_db = None
                    self._last_stress_psnr_db = None
                self._publish_state_only(
                    status="buffering",
                    error=None,
                    min_buffer_sec=round(tracker_min_sec, 1),
                    source_title=source.get("title", "Video clip"),
                    source_detail=source.get("detail", ""),
                    clip_kind=source.get("clip_kind"),
                    clip_score=source.get("score"),
                )
            elif mode == "compare":
                left, left_fps = self._open_video(source["left_path"])
                right, right_fps = self._open_video(source["right_path"])
                if left is None or right is None:
                    if left is not None:
                        left.release()
                    if right is not None:
                        right.release()
                    self._fail("Could not open both sides of the comparison pair.")
                    return
                self._cap_left = left
                self._cap_right = right
                self._fps_left = left_fps
                self._fps_right = right_fps
                self._tracker_right = self._new_tracker()
                self._publish_state_only(
                    status="buffering",
                    error=None,
                    min_buffer_sec=6.0,
                    source_title=source.get("title", "Attack comparison"),
                    source_detail=source.get("detail", ""),
                    variant=source.get("variant"),
                )
            else:
                self._fail(f"Unknown preview mode: {mode}")

    def _publish_state_only(self, **changes: Any) -> None:
        with self._lock:
            self._state.update(changes)
            self._state["mode"] = (self._spec or {}).get("mode", "idle")
            self._state["paused"] = self._paused
            self._state["method"] = self._method
            self._state["pulse_window_sec"] = self._pulse_window_sec
            self._state["seq"] = self._seq
            self._state["camera_started"] = self._camera_started
            self._state["camera_source"] = self._camera_source
            self._state["simulate_deepfake"] = self._simulate_deepfake
            self._state["uploaded_clip"] = self._uploaded_public()
            self._state["attack_config"] = self._attack_config_dict()
            self._state["stress_config"] = self._stress_config_dict()
            self._state["session_log"] = self._session_log_snapshot()

    def _fail(self, message: str) -> None:
        mode = (self._spec or {}).get("mode", "idle")
        self._spec = None
        self._close_captures()
        if mode in ("camera", "live_attack", "live_stress"):
            self._close_camera()
            self._camera_started = False
        with self._lock:
            self._state.update({
                "status": "error",
                "error": message,
                "paused": False,
                "mode": mode,
                "camera_started": self._camera_started,
                "seq": self._seq,
            })
            self._latest_jpeg = None

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------
    def _detect(
        self, frame_bgr: np.ndarray, previous: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
        self._ensure_landmarker()
        with self._mp_lock:
            if self._landmarker is None or mp is None or _extract_roi_rgb_means is None:
                return None, {}
            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            height, width = rgb.shape[:2]
            self._mp_ts += max(1, int(1000 / max(self.target_fps, 1)))
            result = self._landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                self._mp_ts,
            )
            if not result.face_landmarks:
                return None, {}
            landmarks = smooth_landmark_coordinates(
                result.face_landmarks[0], previous, smoothing_factor=0.7
            )
            roi_means = _extract_roi_rgb_means(
                rgb,
                landmarks,
                width,
                height,
                include_forehead=True,
                allow_partial=True,
            )
            return landmarks, roi_means

    @staticmethod
    def _extract_rois_for_frame(
        frame_bgr: np.ndarray, landmarks: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        if landmarks is None or _extract_roi_rgb_means is None:
            return {}
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        return _extract_roi_rgb_means(
            rgb,
            landmarks,
            w,
            h,
            include_forehead=True,
            allow_partial=True,
        )

    @staticmethod
    def _mean_rgb(roi_means: dict[str, np.ndarray]) -> np.ndarray | None:
        valid = [vec for vec in roi_means.values() if np.all(np.isfinite(vec))]
        if not valid:
            return None
        return np.mean(np.asarray(valid, dtype=np.float64), axis=0)

    @staticmethod
    def _resize_for_detection(frame: np.ndarray, target_w: int) -> np.ndarray:
        height, width = frame.shape[:2]
        if width <= target_w:
            return frame
        scale = target_w / float(width)
        return cv2.resize(
            frame,
            (target_w, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def _clip_time(self) -> float:
        fps = self._fps_left if np.isfinite(self._fps_left) and self._fps_left > 0 else 25.0
        return self._frame_index / fps

    def _record_session_metrics(
        self,
        *,
        mode: str,
        method_name: str,
        sig_quality: dict[str, Any],
        simulate_fake: bool = False,
        clean_bpm: float | None = None,
        clean_snr: float | None = None,
        clean_det: dict[str, Any] | None = None,
        right_bpm: float | None = None,
        right_snr: float | None = None,
        right_det: dict[str, Any] | None = None,
        attack_cfg: dict[str, Any] | None = None,
        psnr_db: float | None = None,
        bypassed: bool = False,
        stress_cfg: dict[str, Any] | None = None,
        stress_psnr_db: float | None = None,
    ) -> None:
        """Record live session telemetry into the Act 4 scorecard under lock."""
        with self._lock:
            if mode in ("camera", "uploaded_clip"):
                if (
                    clean_bpm is not None
                    and not simulate_fake
                    and (self._active_act == 1 or self._session_log["act1"] is None)
                ):
                    self._session_log["act1"] = {
                        "bpm": clean_bpm,
                        "snr_db": clean_snr,
                        "method": method_name,
                        "signal_quality": sig_quality.get("level"),
                        "source": "uploaded" if mode == "uploaded_clip" else "camera",
                    }
                if clean_det and clean_det.get("status") == "ready":
                    entry = {
                        "score": clean_det.get("score"),
                        "verdict": clean_det.get("verdict"),
                        "coherence": clean_det.get("coherence"),
                        "plv": clean_det.get("plv"),
                        "snr_db": clean_det.get("snr_db"),
                    }
                    if simulate_fake:
                        self._session_log["act2_sim_fake"] = entry
                    elif mode == "uploaded_clip":
                        self._session_log["act2_uploaded"] = entry
                    else:
                        self._session_log["act2_real"] = entry
            elif mode in ("live_attack", "uploaded_attack"):
                if (
                    clean_det
                    and right_det
                    and clean_det.get("status") == "ready"
                    and right_det.get("status") == "ready"
                ):
                    cfg = attack_cfg or self._attack_config_dict()
                    self._session_log["act3"] = {
                        "variant": cfg.get("variant"),
                        "amplitude": cfg.get("amplitude"),
                        "target_bpm": cfg.get("target_bpm"),
                        "left_score": clean_det.get("score"),
                        "left_verdict": clean_det.get("verdict"),
                        "right_score": right_det.get("score"),
                        "right_verdict": right_det.get("verdict"),
                        "right_bpm": right_bpm,
                        "psnr_db": psnr_db,
                        "bypassed": bypassed,
                    }
            elif mode in ("live_stress", "uploaded_stress"):
                scfg = stress_cfg or self._stress_config_dict()
                if right_bpm is not None or (right_det and right_det.get("status") == "ready"):
                    snr_drop = (
                        round(clean_snr - right_snr, 2)
                        if (clean_snr is not None and right_snr is not None)
                        else None
                    )
                    row = {
                        "preset": scfg["preset"],
                        "kbps": scfg["kbps"],
                        "label": scfg["label"],
                        "clean_bpm": clean_bpm,
                        "stressed_bpm": right_bpm,
                        "clean_snr_db": clean_snr,
                        "stressed_snr_db": right_snr,
                        "snr_drop_db": snr_drop,
                        "clean_score": clean_det.get("score") if clean_det and clean_det.get("status") == "ready" else None,
                        "stressed_score": (
                            right_det.get("score") if right_det and right_det.get("status") == "ready" else None
                        ),
                        "stressed_verdict": (
                            right_det.get("verdict") if right_det and right_det.get("status") == "ready" else None
                        ),
                        "psnr_db": stress_psnr_db,
                        "window_sec": scfg["window_sec"],
                        "input_mode": scfg["input_mode"],
                    }
                    input_key = "injected" if scfg["input_mode"] == "injected" else "raw"
                    by_input = self._session_log.setdefault("act4_sweep_by_input", {"raw": {}, "injected": {}})
                    by_input.setdefault(input_key, {})[scfg["preset"]] = row
                    existing = self._session_log["act4_sweep"].get(scfg["preset"])
                    if input_key == "raw" or not existing or existing.get("input_mode") != "raw":
                        self._session_log["act4_sweep"][scfg["preset"]] = row
            self._state["session_log"] = self._session_log_snapshot()

    def _process_live_camera_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        *,
        source: str,
        publish_to_stage: bool,
        live_attack: bool,
        live_stress: bool = False,
        expected_gen: int | None = None,
    ) -> dict[str, Any]:
        """Run Face Landmarker, signal quality, M2 detector, FFT spectrum, and Act 3/4 modes."""
        frame = self._resize_for_detection(frame_bgr, self.width)
        with self._analysis_lock:
            prev_lm = self._prev_camera
        landmarks, raw_roi_means = self._detect(frame, prev_lm)

        with self._analysis_lock:
            with self._lock:
                if expected_gen is not None and expected_gen != self._source_gen:
                    return dict(self._state)
                simulate_fake = self._simulate_deepfake
                left_mode = self._left_mode
                view_mode = self._view_mode
                stress_preset = self._stress_preset
                stress_input = self._stress_input

            self._prev_camera = landmarks
            # Measure tracking/exposure quality strictly on the raw capture frame.
            sig_quality = evaluate_signal_quality(landmarks, prev_lm, raw_roi_means)
            quality_level = sig_quality["level"]

            cfg = self._attack_config_dict()
            scfg = self._stress_config_dict()
            attacked_state: dict[str, Any] = {}
            attacked_detector: dict[str, Any] | None = None
            psnr_db = self._last_psnr_db
            stress_psnr_db = self._last_stress_psnr_db

            if live_stress:
                if stress_input == "injected" and landmarks is not None:
                    left_frame, _, _ = self._live_injector.inject_frame_with_preview(
                        frame, landmarks, timestamp_sec, display_boost=1.0
                    )
                    left_roi_means = self._extract_rois_for_frame(left_frame, landmarks)
                else:
                    left_frame = frame
                    left_roi_means = raw_roi_means

                left_mean_rgb = self._mean_rgb(left_roi_means) if landmarks is not None else None
                tracker_state = self._tracker_camera.update(timestamp_sec, left_mean_rgb)
                detector_state = self._live_detector.update(
                    timestamp_sec,
                    left_roi_means if landmarks is not None else None,
                    signal_quality=quality_level,
                )

                stressed_frame, frame_stress_psnr = apply_compression_stress(left_frame, stress_preset)
                stress_psnr_db = frame_stress_psnr
                self._last_stress_psnr_db = frame_stress_psnr

                stressed_roi_means = self._extract_rois_for_frame(stressed_frame, landmarks)
                stressed_mean_rgb = self._mean_rgb(stressed_roi_means) if landmarks is not None else None
                attacked_state = self._tracker_attacked.update(timestamp_sec, stressed_mean_rgb)
                attacked_detector = self._live_detector_attacked.update(
                    timestamp_sec,
                    stressed_roi_means if landmarks is not None else None,
                    signal_quality=quality_level,
                )
                canvas = compose_comparison(
                    left_frame, stressed_frame, landmarks, landmarks, self.width, self.height
                )
            elif live_attack:
                shared_alpha = compute_live_skin_alpha_maps(frame, landmarks) if landmarks is not None else None
                left_frame = (
                    self._deepfake_sim.corrupt_frame(
                        frame, landmarks, timestamp_sec, alpha_maps=shared_alpha
                    )
                    if (left_mode == "simulated_fake" and landmarks is not None)
                    else frame
                )
                left_roi_means = (
                    self._extract_rois_for_frame(left_frame, landmarks)
                    if left_mode == "simulated_fake"
                    else raw_roi_means
                )
                left_mean_rgb = self._mean_rgb(left_roi_means) if landmarks is not None else None
                tracker_state = self._tracker_camera.update(timestamp_sec, left_mean_rgb)
                detector_state = self._live_detector.update(
                    timestamp_sec,
                    left_roi_means if landmarks is not None else None,
                    signal_quality=quality_level,
                )

                display_boost = 8.0 if view_mode == "boost" else 1.0
                attacked_frame, display_right, frame_psnr = self._live_injector.inject_frame_with_preview(
                    left_frame,
                    landmarks,
                    timestamp_sec,
                    display_boost=display_boost,
                    alpha_maps=shared_alpha,
                )
                if frame_psnr is not None:
                    psnr_db = frame_psnr
                    self._last_psnr_db = frame_psnr

                attacked_roi_means = self._extract_rois_for_frame(attacked_frame, landmarks)
                attacked_mean_rgb = self._mean_rgb(attacked_roi_means) if landmarks is not None else None
                attacked_state = self._tracker_attacked.update(timestamp_sec, attacked_mean_rgb)
                attacked_detector = self._live_detector_attacked.update(
                    timestamp_sec,
                    attacked_roi_means if landmarks is not None else None,
                    signal_quality=quality_level,
                )

                if view_mode == "delta":
                    canvas = compose_delta_comparison(
                        left_frame, attacked_frame, landmarks, self.width, self.height, gain=25.0
                    )
                else:
                    canvas = compose_comparison(
                        left_frame, display_right, landmarks, landmarks, self.width, self.height
                    )
            else:
                active_frame = (
                    self._deepfake_sim.corrupt_frame(frame, landmarks, timestamp_sec)
                    if (simulate_fake and landmarks is not None)
                    else frame
                )
                active_roi_means = (
                    self._extract_rois_for_frame(active_frame, landmarks)
                    if simulate_fake
                    else raw_roi_means
                )
                mean_rgb = self._mean_rgb(active_roi_means) if landmarks is not None else None
                tracker_state = self._tracker_camera.update(timestamp_sec, mean_rgb)
                detector_state = self._live_detector.update(
                    timestamp_sec,
                    active_roi_means if landmarks is not None else None,
                    signal_quality=quality_level,
                )
                canvas = render_preview(active_frame, landmarks, self.width, self.height, show_roi=True)

            method_name = self._method
            paused_flag = self._paused
            spec = dict(self._spec) if self._spec else {}

        face = landmarks is not None
        status = self._combined_status(tracker_state, face)

        clean_bpm = _clean_number(tracker_state.get("bpm"), 2)
        clean_snr = _clean_number(tracker_state.get("snr_db"), 2)
        clean_tail = _tail(tracker_state.get("pulse_tail"))
        clean_spec = self._tracker_spectrum(tracker_state)

        dual_mode = live_attack or live_stress
        attacked_bpm = _clean_number(attacked_state.get("bpm"), 2) if dual_mode else None
        attacked_snr = _clean_number(attacked_state.get("snr_db"), 2) if dual_mode else None
        attacked_tail = _tail(attacked_state.get("pulse_tail")) if dual_mode else []
        attacked_spec = (
            self._tracker_spectrum(attacked_state)
            if dual_mode
            else compute_cardiac_spectrum(None)
        )

        bypassed = bool(
            live_attack
            and detector_state.get("status") == "ready"
            and (attacked_detector or {}).get("status") == "ready"
            and detector_state.get("verdict") == "FAKE"
            and (attacked_detector or {}).get("verdict") == "REAL"
        )

        snr_drop_db = (
            round(clean_snr - attacked_snr, 2)
            if (live_stress and clean_snr is not None and attacked_snr is not None)
            else None
        )

        live_attack_payload = {
            **cfg,
            "psnr_db": psnr_db,
            "clean_bpm": clean_bpm if live_attack else None,
            "attacked_bpm": attacked_bpm if live_attack else None,
            "clean_snr_db": clean_snr if live_attack else None,
            "attacked_snr_db": attacked_snr if live_attack else None,
            "clean_detector": detector_state if live_attack else None,
            "attacked_detector": attacked_detector if live_attack else None,
            "bypassed": bypassed,
        }

        live_stress_payload = {
            **scfg,
            "psnr_db": stress_psnr_db if live_stress else None,
            "clean_bpm": clean_bpm if live_stress else None,
            "stressed_bpm": attacked_bpm if live_stress else None,
            "clean_snr_db": clean_snr if live_stress else None,
            "stressed_snr_db": attacked_snr if live_stress else None,
            "snr_drop_db": snr_drop_db,
            "clean_detector": detector_state if live_stress else None,
            "stressed_detector": attacked_detector if live_stress else None,
        }

        mode = "live_stress" if live_stress else ("live_attack" if live_attack else "camera")
        self._record_session_metrics(
            mode=mode,
            method_name=method_name,
            sig_quality=sig_quality,
            simulate_fake=simulate_fake,
            clean_bpm=clean_bpm,
            clean_snr=clean_snr,
            clean_det=detector_state,
            right_bpm=attacked_bpm,
            right_snr=attacked_snr,
            right_det=attacked_detector,
            attack_cfg=cfg,
            psnr_db=psnr_db,
            bypassed=bypassed,
            stress_cfg=scfg,
            stress_psnr_db=stress_psnr_db,
        )

        if not publish_to_stage:
            with self._lock:
                self._state.update({
                    "camera_started": True,
                    "camera_source": source,
                    "camera_bpm": clean_bpm,
                    "camera_snr_db": clean_snr,
                    "camera_buffer_sec": _clean_number(tracker_state.get("buffer_sec"), 2) or 0.0,
                    "camera_fps": _clean_number(tracker_state.get("fps"), 1) or 0.0,
                    "camera_pulse_tail": clean_tail,
                    "camera_status": status,
                    "camera_face": face,
                })
                return dict(self._state)

        state = {
            "seq": self._seq,
            "mode": mode,
            "min_buffer_sec": 6.0,
            "status": status,
            "source_title": spec.get(
                "title",
                "Live camera · M4 compression stress"
                if live_stress
                else ("Live camera · pulse injection" if live_attack else "Laptop camera"),
            ),
            "source_detail": (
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
            ),
            "bpm": clean_bpm,
            "snr_db": clean_snr,
            "buffer_sec": _clean_number(tracker_state.get("buffer_sec"), 2) or 0.0,
            "fps": _clean_number(tracker_state.get("fps"), 1) or 0.0,
            "method": method_name,
            "paused": paused_flag,
            "face": face,
            "error": self._landmarker_error,
            "pulse_tail": clean_tail,
            "spectrum": clean_spec,
            "left_bpm": clean_bpm,
            "right_bpm": attacked_bpm,
            "left_snr_db": clean_snr,
            "right_snr_db": attacked_snr,
            "left_pulse": clean_tail,
            "right_pulse": attacked_tail,
            "left_spectrum": clean_spec,
            "right_spectrum": attacked_spec,
            "signal_quality": sig_quality,
            "frame_size": [self.width, self.height],
            "camera_source": source,
            "camera_started": True,
            "camera_bpm": clean_bpm,
            "camera_snr_db": clean_snr,
            "camera_buffer_sec": _clean_number(tracker_state.get("buffer_sec"), 2) or 0.0,
            "camera_fps": _clean_number(tracker_state.get("fps"), 1) or 0.0,
            "camera_pulse_tail": clean_tail,
            "camera_status": status,
            "camera_face": face,
            "simulate_deepfake": simulate_fake,
            "uploaded_clip": self._uploaded_public(),
            "detector_features": detector_state,
            "detector_score": detector_state.get("score"),
            "detector_verdict": detector_state.get("verdict"),
            "attack_config": cfg,
            "stress_config": scfg,
            "live_attack": live_attack_payload,
            "live_stress": live_stress_payload,
        }
        return self._publish(canvas, state, expected_gen=expected_gen)

    def _process_single(self) -> bool:
        """Process one frame of a prepared demo clip or uploaded video clip."""
        with self._analysis_lock:
            if self._cap_left is None:
                return False
            with self._lock:
                gen = self._source_gen
            ok, frame = self._cap_left.read()
            if not ok or frame is None:
                return False
            self._frame_index += 1
            timestamp = self._clip_time()
            prev_lm = self._prev_left

        frame = self._resize_for_detection(frame, self.width)
        landmarks, roi_means = self._detect(frame, prev_lm)

        with self._analysis_lock:
            with self._lock:
                if gen != self._source_gen:
                    return True
            if self._tracker_left is None:
                return False
            self._prev_left = landmarks
            sig_quality = evaluate_signal_quality(landmarks, prev_lm, roi_means)
            mean_rgb = self._mean_rgb(roi_means) if landmarks is not None else None
            tracker_state = self._tracker_left.update(timestamp, mean_rgb)
            min_buf = round(float(self._tracker_left.min_seconds), 1)

            spec = dict(self._spec) if self._spec else {}
            mode = spec.get("mode", "clip")
            is_uploaded = mode == "uploaded_clip"
            detector_state = (
                self._clip_detector_left.update(
                    timestamp,
                    roi_means if landmarks is not None else None,
                    signal_quality=sig_quality["level"],
                )
                if is_uploaded
                else None
            )

            bpm = _clean_number(tracker_state.get("bpm"), 2)
            snr = _clean_number(tracker_state.get("snr_db"), 2)
            tail = _tail(tracker_state.get("pulse_tail"))
            spectrum = self._tracker_spectrum(tracker_state)

            # Hold last loop's telemetry on screen across short-clip EOF resets
            if bpm is not None:
                self._clip_held["bpm"] = bpm
                self._clip_held["snr_db"] = snr
                self._clip_held["pulse_tail"] = tail
                self._clip_held["spectrum"] = spectrum
            elif is_uploaded and "bpm" in self._clip_held:
                bpm = self._clip_held["bpm"]
                snr = self._clip_held["snr_db"]
                tail = self._clip_held["pulse_tail"]
                spectrum = self._clip_held["spectrum"]

            canvas = render_preview(frame, landmarks, self.width, self.height, show_roi=True)
            status = self._combined_status(tracker_state, landmarks is not None)
            if status == "buffering" and is_uploaded and "bpm" in self._clip_held:
                status = "ready"
            method_name = self._method
            paused_flag = self._paused

        if is_uploaded:
            self._record_session_metrics(
                mode="uploaded_clip",
                method_name=method_name,
                sig_quality=sig_quality,
                clean_bpm=bpm,
                clean_snr=snr,
                clean_det=detector_state,
            )

        state = {
            **self._idle_state(),
            "mode": mode,
            "min_buffer_sec": min_buf,
            "status": status,
            "source_title": spec.get("title", ""),
            "source_detail": spec.get("detail", ""),
            "clip_kind": spec.get("clip_kind"),
            "clip_score": spec.get("score"),
            "bpm": bpm,
            "snr_db": snr,
            "buffer_sec": _clean_number(tracker_state.get("buffer_sec"), 2) or 0.0,
            "fps": _clean_number(tracker_state.get("fps"), 1) or 0.0,
            "method": method_name,
            "paused": paused_flag,
            "face": landmarks is not None,
            "error": self._landmarker_error,
            "simulate_deepfake": False,
            "pulse_tail": tail,
            "spectrum": spectrum,
            "left_bpm": bpm,
            "left_snr_db": snr,
            "left_pulse": tail,
            "left_spectrum": spectrum,
            "signal_quality": sig_quality,
            "detector_features": detector_state,
            "detector_score": detector_state.get("score") if detector_state else None,
            "detector_verdict": detector_state.get("verdict") if detector_state else None,
            "frame_size": [self.width, self.height],
        }
        self._publish(canvas, state, expected_gen=gen)
        return True

    def _process_uploaded_attack(self) -> bool:
        """Run live Act 3 synthetic pulse injection side-by-side on an uploaded video."""
        with self._analysis_lock:
            if self._cap_left is None:
                return False
            with self._lock:
                gen = self._source_gen
            ok, frame = self._cap_left.read()
            if not ok or frame is None:
                return False
            self._frame_index += 1
            timestamp = self._clip_time()
            prev_lm = self._prev_left

        frame = self._resize_for_detection(frame, 760)
        landmarks, left_roi_means = self._detect(frame, prev_lm)

        with self._analysis_lock:
            with self._lock:
                if gen != self._source_gen:
                    return True
                view_mode = self._view_mode
            if self._tracker_left is None:
                return False

            self._prev_left = landmarks
            sig_quality = evaluate_signal_quality(landmarks, prev_lm, left_roi_means)
            cfg = self._attack_config_dict()

            display_boost = 8.0 if view_mode == "boost" else 1.0
            attacked_frame, display_right, frame_psnr = self._live_injector.inject_frame_with_preview(
                frame, landmarks, timestamp, display_boost=display_boost
            )
            if frame_psnr is not None:
                self._last_psnr_db = frame_psnr

            left_rgb = self._mean_rgb(left_roi_means) if landmarks is not None else None
            right_roi_means = self._extract_rois_for_frame(attacked_frame, landmarks)
            right_rgb = self._mean_rgb(right_roi_means) if landmarks is not None else None

            left_state = self._tracker_left.update(timestamp, left_rgb)
            min_buf = round(float(self._tracker_left.min_seconds), 1)
            right_state = (
                self._tracker_right.update(timestamp, right_rgb)
                if self._tracker_right is not None
                else {}
            )
            left_det = self._clip_detector_left.update(
                timestamp, left_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
            )
            right_det = self._clip_detector_right.update(
                timestamp, right_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
            )

            if view_mode == "delta":
                canvas = compose_delta_comparison(
                    frame, attacked_frame, landmarks, self.width, self.height, gain=25.0
                )
            else:
                canvas = compose_comparison(
                    frame, display_right, landmarks, landmarks, self.width, self.height
                )

            clean_bpm = _clean_number(left_state.get("bpm"), 2)
            attacked_bpm = _clean_number(right_state.get("bpm"), 2)
            clean_tail = _tail(left_state.get("pulse_tail"))
            attacked_tail = _tail(right_state.get("pulse_tail"))
            clean_spec = self._tracker_spectrum(left_state)
            attacked_spec = self._tracker_spectrum(right_state)

            if clean_bpm is not None or attacked_bpm is not None:
                self._clip_held.update({
                    "clean_bpm": clean_bpm,
                    "attacked_bpm": attacked_bpm,
                    "clean_tail": clean_tail,
                    "attacked_tail": attacked_tail,
                    "clean_spec": clean_spec,
                    "attacked_spec": attacked_spec,
                })
            elif "clean_bpm" in self._clip_held:
                clean_bpm = self._clip_held["clean_bpm"]
                attacked_bpm = self._clip_held["attacked_bpm"]
                clean_tail = self._clip_held["clean_tail"]
                attacked_tail = self._clip_held["attacked_tail"]
                clean_spec = self._clip_held["clean_spec"]
                attacked_spec = self._clip_held["attacked_spec"]

            status = self._combined_status(left_state, landmarks is not None)
            if status == "buffering" and "clean_bpm" in self._clip_held:
                status = "ready"

            bypassed = bool(
                left_det.get("status") == "ready"
                and right_det.get("status") == "ready"
                and left_det.get("verdict") == "FAKE"
                and right_det.get("verdict") == "REAL"
            )
            spec = dict(self._spec) if self._spec else {}
            psnr_val = self._last_psnr_db
            method_name = self._method
            paused_flag = self._paused

        self._record_session_metrics(
            mode="uploaded_attack",
            method_name=method_name,
            sig_quality=sig_quality,
            clean_bpm=clean_bpm,
            clean_snr=_clean_number(left_state.get("snr_db"), 2),
            clean_det=left_det,
            right_bpm=attacked_bpm,
            right_snr=_clean_number(right_state.get("snr_db"), 2),
            right_det=right_det,
            attack_cfg=cfg,
            psnr_db=psnr_val,
            bypassed=bypassed,
        )

        state = {
            **self._idle_state(),
            "mode": "uploaded_attack",
            "min_buffer_sec": min_buf,
            "status": status,
            "source_title": spec.get("title", "Uploaded clip"),
            "source_detail": f"Uploaded clip → Var {cfg['variant'].upper()} +{int(round(cfg['target_bpm']))} BPM",
            "bpm": clean_bpm,
            "snr_db": _clean_number(left_state.get("snr_db"), 2),
            "buffer_sec": _clean_number(left_state.get("buffer_sec"), 2) or 0.0,
            "fps": _clean_number(left_state.get("fps"), 1) or 0.0,
            "method": method_name,
            "paused": paused_flag,
            "face": landmarks is not None,
            "error": self._landmarker_error,
            "simulate_deepfake": False,
            "pulse_tail": clean_tail,
            "spectrum": clean_spec,
            "left_bpm": clean_bpm,
            "right_bpm": attacked_bpm,
            "left_snr_db": _clean_number(left_state.get("snr_db"), 2),
            "right_snr_db": _clean_number(right_state.get("snr_db"), 2),
            "left_pulse": clean_tail,
            "right_pulse": attacked_tail,
            "left_spectrum": clean_spec,
            "right_spectrum": attacked_spec,
            "signal_quality": sig_quality,
            "detector_features": left_det,
            "detector_score": left_det.get("score"),
            "detector_verdict": left_det.get("verdict"),
            "live_attack": {
                **cfg,
                "psnr_db": psnr_val,
                "clean_bpm": clean_bpm,
                "attacked_bpm": attacked_bpm,
                "clean_snr_db": _clean_number(left_state.get("snr_db"), 2),
                "attacked_snr_db": _clean_number(right_state.get("snr_db"), 2),
                "clean_detector": left_det,
                "attacked_detector": right_det,
                "bypassed": bypassed,
            },
            "frame_size": [self.width, self.height],
        }
        self._publish(canvas, state, expected_gen=gen)
        return True

    def _process_uploaded_stress(self) -> bool:
        """Run Act 4 live compression stress comparison on an uploaded video clip."""
        with self._analysis_lock:
            if self._cap_left is None:
                return False
            with self._lock:
                gen = self._source_gen
            ok, frame = self._cap_left.read()
            if not ok or frame is None:
                return False
            self._frame_index += 1
            timestamp = self._clip_time()
            prev_lm = self._prev_left

        frame = self._resize_for_detection(frame, 760)
        landmarks, raw_roi_means = self._detect(frame, prev_lm)

        with self._analysis_lock:
            with self._lock:
                if gen != self._source_gen:
                    return True
                stress_preset = self._stress_preset
                stress_input = self._stress_input
            if self._tracker_left is None:
                return False

            self._prev_left = landmarks
            sig_quality = evaluate_signal_quality(landmarks, prev_lm, raw_roi_means)
            scfg = self._stress_config_dict()

            if stress_input == "injected" and landmarks is not None:
                left_frame, _, _ = self._live_injector.inject_frame_with_preview(
                    frame, landmarks, timestamp, display_boost=1.0
                )
                left_roi_means = self._extract_rois_for_frame(left_frame, landmarks)
            else:
                left_frame = frame
                left_roi_means = raw_roi_means

            stressed_frame, stress_psnr = apply_compression_stress(left_frame, stress_preset)
            self._last_stress_psnr_db = stress_psnr

            left_rgb = self._mean_rgb(left_roi_means) if landmarks is not None else None
            right_roi_means = self._extract_rois_for_frame(stressed_frame, landmarks)
            right_rgb = self._mean_rgb(right_roi_means) if landmarks is not None else None

            left_state = self._tracker_left.update(timestamp, left_rgb)
            min_buf = round(float(self._tracker_left.min_seconds), 1)
            right_state = (
                self._tracker_right.update(timestamp, right_rgb)
                if self._tracker_right is not None
                else {}
            )
            left_det = self._clip_detector_left.update(
                timestamp, left_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
            )
            right_det = self._clip_detector_right.update(
                timestamp, right_roi_means if landmarks is not None else None, signal_quality=sig_quality["level"]
            )
            canvas = compose_comparison(
                left_frame, stressed_frame, landmarks, landmarks, self.width, self.height
            )

            clean_bpm = _clean_number(left_state.get("bpm"), 2)
            stressed_bpm = _clean_number(right_state.get("bpm"), 2)
            clean_snr = _clean_number(left_state.get("snr_db"), 2)
            stressed_snr = _clean_number(right_state.get("snr_db"), 2)
            clean_tail = _tail(left_state.get("pulse_tail"))
            stressed_tail = _tail(right_state.get("pulse_tail"))
            clean_spec = self._tracker_spectrum(left_state)
            stressed_spec = self._tracker_spectrum(right_state)

            if clean_bpm is not None or stressed_bpm is not None:
                self._clip_held.update({
                    "clean_bpm": clean_bpm,
                    "stressed_bpm": stressed_bpm,
                    "clean_snr": clean_snr,
                    "stressed_snr": stressed_snr,
                    "clean_tail": clean_tail,
                    "stressed_tail": stressed_tail,
                    "clean_spec": clean_spec,
                    "stressed_spec": stressed_spec,
                })
            elif "clean_bpm" in self._clip_held:
                clean_bpm = self._clip_held["clean_bpm"]
                stressed_bpm = self._clip_held["stressed_bpm"]
                clean_snr = self._clip_held["clean_snr"]
                stressed_snr = self._clip_held["stressed_snr"]
                clean_tail = self._clip_held["clean_tail"]
                stressed_tail = self._clip_held["stressed_tail"]
                clean_spec = self._clip_held["clean_spec"]
                stressed_spec = self._clip_held["stressed_spec"]

            status = self._combined_status(left_state, landmarks is not None)
            if status == "buffering" and "clean_bpm" in self._clip_held:
                status = "ready"

            spec = dict(self._spec) if self._spec else {}
            method_name = self._method
            paused_flag = self._paused

        snr_drop = (
            round(clean_snr - stressed_snr, 2)
            if (clean_snr is not None and stressed_snr is not None)
            else None
        )
        self._record_session_metrics(
            mode="uploaded_stress",
            method_name=method_name,
            sig_quality=sig_quality,
            clean_bpm=clean_bpm,
            clean_snr=clean_snr,
            clean_det=left_det,
            right_bpm=stressed_bpm,
            right_snr=stressed_snr,
            right_det=right_det,
            stress_cfg=scfg,
            stress_psnr_db=stress_psnr,
        )

        state = {
            **self._idle_state(),
            "mode": "uploaded_stress",
            "min_buffer_sec": min_buf,
            "status": status,
            "source_title": spec.get("title", "Uploaded clip"),
            "source_detail": f"Uploaded clip → {scfg['label']} · {int(scfg['window_sec'])}s window",
            "bpm": clean_bpm,
            "snr_db": clean_snr,
            "buffer_sec": _clean_number(left_state.get("buffer_sec"), 2) or 0.0,
            "fps": _clean_number(left_state.get("fps"), 1) or 0.0,
            "method": method_name,
            "paused": paused_flag,
            "face": landmarks is not None,
            "error": self._landmarker_error,
            "simulate_deepfake": False,
            "pulse_tail": clean_tail,
            "spectrum": clean_spec,
            "left_bpm": clean_bpm,
            "right_bpm": stressed_bpm,
            "left_snr_db": clean_snr,
            "right_snr_db": stressed_snr,
            "left_pulse": clean_tail,
            "right_pulse": stressed_tail,
            "left_spectrum": clean_spec,
            "right_spectrum": stressed_spec,
            "signal_quality": sig_quality,
            "detector_features": left_det,
            "detector_score": left_det.get("score"),
            "detector_verdict": left_det.get("verdict"),
            "stress_config": scfg,
            "live_stress": {
                **scfg,
                "psnr_db": stress_psnr,
                "clean_bpm": clean_bpm,
                "stressed_bpm": stressed_bpm,
                "clean_snr_db": clean_snr,
                "stressed_snr_db": stressed_snr,
                "snr_drop_db": snr_drop,
                "clean_detector": left_det,
                "stressed_detector": right_det,
            },
            "frame_size": [self.width, self.height],
        }
        self._publish(canvas, state, expected_gen=gen)
        return True

    def _process_compare(self) -> bool:
        with self._analysis_lock:
            if self._cap_left is None or self._cap_right is None:
                return False
            with self._lock:
                gen = self._source_gen
            ok_left, left_frame = self._cap_left.read()
            ok_right, right_frame = self._cap_right.read()
            if not ok_left or not ok_right or left_frame is None or right_frame is None:
                return False
            self._frame_index += 1
            timestamp = self._clip_time()
            prev_lm = self._prev_left

        left_frame = self._resize_for_detection(left_frame, 760)
        right_frame = self._resize_for_detection(right_frame, 760)
        landmarks, roi_means = self._detect(left_frame, prev_lm)

        with self._analysis_lock:
            with self._lock:
                if gen != self._source_gen:
                    return True
            if self._tracker_left is None:
                return False

            sig_quality = evaluate_signal_quality(landmarks, prev_lm, roi_means)
            left_rgb = self._mean_rgb(roi_means) if landmarks is not None else None
            if landmarks is not None:
                self._prev_left = landmarks

            right_rgb = None
            if landmarks is not None and _extract_roi_rgb_means is not None:
                try:
                    right_roi = self._extract_rois_for_frame(right_frame, landmarks)
                    right_rgb = self._mean_rgb(right_roi)
                    self._prev_right = landmarks
                except Exception:
                    right_rgb = None
            elif landmarks is None:
                self._prev_left = None
                self._prev_right = None

            left_state = self._tracker_left.update(timestamp, left_rgb)
            right_state = (
                self._tracker_right.update(timestamp, right_rgb)
                if self._tracker_right is not None
                else {}
            )
            canvas = compose_comparison(
                left_frame,
                right_frame,
                self._prev_left,
                self._prev_right,
                self.width,
                self.height,
            )
            spec = dict(self._spec) if self._spec else {}
            method_name = self._method
            paused_flag = self._paused

        left_spec = self._tracker_spectrum(left_state)
        right_spec = self._tracker_spectrum(right_state)
        state = {
            **self._idle_state(),
            "mode": "compare",
            "min_buffer_sec": 6.0,
            "status": self._combined_status(left_state, landmarks is not None),
            "source_title": spec.get("title", ""),
            "source_detail": spec.get("detail", ""),
            "variant": spec.get("variant"),
            "bpm": _clean_number(left_state.get("bpm"), 2),
            "snr_db": _clean_number(left_state.get("snr_db"), 2),
            "buffer_sec": _clean_number(left_state.get("buffer_sec"), 2) or 0.0,
            "fps": _clean_number(left_state.get("fps"), 1) or 0.0,
            "method": method_name,
            "paused": paused_flag,
            "face": landmarks is not None,
            "error": self._landmarker_error,
            "simulate_deepfake": False,
            "left_bpm": _clean_number(left_state.get("bpm"), 2),
            "right_bpm": _clean_number(right_state.get("bpm"), 2),
            "left_snr_db": _clean_number(left_state.get("snr_db"), 2),
            "right_snr_db": _clean_number(right_state.get("snr_db"), 2),
            "pulse_tail": _tail(left_state.get("pulse_tail")),
            "spectrum": left_spec,
            "left_pulse": _tail(left_state.get("pulse_tail")),
            "right_pulse": _tail(right_state.get("pulse_tail")),
            "left_spectrum": left_spec,
            "right_spectrum": right_spec,
            "signal_quality": sig_quality,
            "frame_size": [self.width, self.height],
        }
        self._publish(canvas, state, expected_gen=gen)
        return True

    @staticmethod
    def _combined_status(tracker_state: dict[str, Any], face: bool) -> str:
        raw = tracker_state.get("status", "buffering")
        if not face:
            return "no_face"
        if raw == "ready":
            return "ready"
        if raw == "stale_face":
            return "stale_face"
        return "buffering"

    # ------------------------------------------------------------------
    # Main loop (handles server OpenCV camera and local/uploaded clip playback)
    # ------------------------------------------------------------------
    def _loop_clip(self, expected_mode: str | None = None) -> None:
        with self._analysis_lock:
            with self._lock:
                cur_spec = dict(self._spec) if self._spec else None
            cur_mode = (cur_spec or {}).get("mode")
            if expected_mode is not None and cur_mode != expected_mode:
                return
            for capture in (self._cap_left, self._cap_right):
                if capture is not None:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._started_at = time.monotonic()
            clip_duration = float((cur_spec or {}).get("duration_sec") or 10.0)
            min_s = float(self._tracker_left.min_seconds) if self._tracker_left is not None else 6.0
            # Short uploaded clips (< min_seconds + margin) keep monotonic timestamps across loops
            # so BPM/detectors continuously update on method/target/preset changes instead of freezing.
            keep_short_buffer = (
                cur_mode in ("uploaded_clip", "uploaded_attack", "uploaded_stress")
                and self._tracker_left is not None
                and (clip_duration < min_s + 0.35 or (self._tracker_left.current_bpm is None and not self._clip_held))
            )
            if not keep_short_buffer:
                self._frame_index = 0
                if self._tracker_left is not None:
                    self._tracker_left.reset()
                if self._tracker_right is not None:
                    self._tracker_right.reset()
                self._clip_detector_left.reset(keep_last_result=True)
                self._clip_detector_right.reset(keep_last_result=True)
            self._prev_left = None
            self._prev_right = None
            if not self._clip_held and not keep_short_buffer:
                self._publish_state_only(status="buffering", error=None)

    def _run(self) -> None:
        try:
            while not self._shutdown.is_set():
                self._apply_pending()
                with self._lock:
                    spec = dict(self._spec) if self._spec else None
                    paused = self._paused
                if spec is None:
                    time.sleep(0.05)
                    continue

                mode = spec.get("mode")
                if mode in ("camera", "live_attack", "live_stress") and spec.get("camera_source", "browser") == "browser":
                    time.sleep(0.05)
                    continue

                if paused:
                    time.sleep(0.05)
                    continue

                started = time.monotonic()
                try:
                    if mode == "compare":
                        ok = self._process_compare()
                    elif mode == "uploaded_attack":
                        ok = self._process_uploaded_attack()
                    elif mode == "uploaded_stress":
                        ok = self._process_uploaded_stress()
                    elif mode in ("camera", "live_attack", "live_stress"):
                        ok = self._step_opencv_camera(
                            live_attack=(mode == "live_attack"),
                            live_stress=(mode == "live_stress"),
                        )
                    else:
                        ok = self._process_single()
                except Exception as exc:
                    traceback.print_exc()
                    self._fail(f"Preview error: {exc}")
                    time.sleep(0.4)
                    continue

                if not ok:
                    if mode in ("camera", "live_attack", "live_stress"):
                        self._fail("Camera stopped returning frames.")
                        time.sleep(0.4)
                        continue
                    self._loop_clip(expected_mode=mode)
                    continue

                elapsed = time.monotonic() - started
                remaining = self._period - elapsed
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            self._close_captures()
            self._close_camera()
            self._cleanup_upload_dir()
            with self._mp_lock:
                if self._landmarker is not None:
                    try:
                        self._landmarker.close()
                    except Exception:
                        pass
                    self._landmarker = None

    def _step_opencv_camera(self, *, live_attack: bool, live_stress: bool = False) -> bool:
        if self._cap_camera is None or not self._cap_camera.isOpened():
            if not self._ensure_opencv_camera():
                return False
        assert self._cap_camera is not None
        ok, frame = self._cap_camera.read()
        if not ok or frame is None:
            return False
        ts = time.monotonic() - self._camera_started_at
        self._process_live_camera_frame(
            frame,
            ts,
            source="opencv",
            publish_to_stage=True,
            live_attack=live_attack,
            live_stress=live_stress,
        )
        return True
