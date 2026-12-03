"""Live Real-Time Webcam rPPG Extractor (Section 7 Live Demo).

Implements:
- Monotonic webcam/video capture with MediaPipe Face Landmarker tracking
- Forehead + cheek skin ROI RGB extraction using Milestone 1 primitives
- Uniform timestamp resampling (handles variable USB webcam FPS cleanly)
- Real-time sliding-window POS / CHROM pulse extraction + 0.5s FFT BPM readout
- Clean HUD overlay with ROI contours, BPM display, SNR indicator, and pulse sparkline
"""

from __future__ import annotations

import argparse
from collections import deque
import time

import cv2
import numpy as np

from rppg_core import (
    _extract_roi_rgb_means,
    create_face_landmarker,
    estimate_bpm_fft,
    extract_chrom,
    extract_pos,
    face_oval_indices,
    smooth_landmark_coordinates,
)


class RealtimeRPPGTracker:
    """Sliding-window real-time rPPG estimator with uniform timestamp resampling."""

    def __init__(
        self,
        window_sec: float = 10.0,
        min_seconds: float = 6.0,
        update_interval_sec: float = 0.5,
        target_fs: float = 30.0,
        method: str = "pos",
        bpm_ema_alpha: float = 0.35,
    ) -> None:
        if window_sec < 6.0:
            raise ValueError(f"window_sec must be >= 6.0s (got {window_sec})")
        if not (4.0 <= min_seconds <= window_sec):
            raise ValueError(f"min_seconds must lie in [4.0, {window_sec}] (got {min_seconds})")
        if method.lower() not in ("pos", "chrom"):
            raise ValueError(f"Unsupported rPPG method: {method} (expected 'pos' or 'chrom')")

        self.window_sec = float(window_sec)
        self.min_seconds = float(min_seconds)
        self.update_interval_sec = float(update_interval_sec)
        self.target_fs = float(target_fs)
        self.method = method.lower()
        self.bpm_ema_alpha = float(bpm_ema_alpha)

        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self._last_eval_ts: float | None = None
        self.current_bpm: float | None = None
        self.raw_bpm: float | None = None
        self.snr_db: float | None = None
        self.pulse_tail = np.zeros(0, dtype=np.float64)

    def reset(self) -> None:
        """Clear accumulated samples and smoothed heart-rate estimates."""
        self._buffer.clear()
        self._last_eval_ts = None
        self.current_bpm = None
        self.raw_bpm = None
        self.snr_db = None
        self.pulse_tail = np.zeros(0, dtype=np.float64)

    def _compute_spectral_snr_db(self, pulse: np.ndarray, peak_bpm: float) -> float:
        """Estimate in-band harmonic peak-to-noise ratio (dB) over 0.7-3.0 Hz."""
        n = len(pulse)
        n_fft = max(2048, 1 << (n - 1).bit_length() + 2)
        win = np.hanning(n)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.target_fs)
        power = np.abs(np.fft.rfft(pulse * win, n=n_fft)) ** 2
        inband = (freqs >= 0.7) & (freqs <= 3.0)
        if not np.any(inband):
            return 0.0
        f0 = peak_bpm / 60.0
        sig_mask = inband & (
            (np.abs(freqs - f0) <= 0.15) | (np.abs(freqs - 2.0 * f0) <= 0.20)
        )
        noise_mask = inband & (~sig_mask)
        sig_pow = float(np.sum(power[sig_mask]))
        noise_pow = float(np.sum(power[noise_mask])) if np.any(noise_mask) else 1e-12
        return float(10.0 * np.log10(max(sig_pow, 1e-12) / max(noise_pow, 1e-12)))

    def update(self, timestamp_sec: float, mean_rgb: np.ndarray | None) -> dict:
        """Ingest one frame's RGB mean vector and recompute BPM every update_interval_sec."""
        ts = float(timestamp_sec)
        cutoff = ts - self.window_sec
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

        face_detected = mean_rgb is not None and np.all(np.isfinite(mean_rgb))
        if face_detected:
            rgb_arr = np.asarray(mean_rgb, dtype=np.float64)
            if self._buffer and ts <= self._buffer[-1][0]:
                ts = self._buffer[-1][0] + 1e-4
            self._buffer.append((ts, rgb_arr))

        if len(self._buffer) < 2:
            return {
                "status": "no_face" if not face_detected else "buffering",
                "bpm": self.current_bpm,
                "raw_bpm": self.raw_bpm,
                "snr_db": self.snr_db,
                "buffer_sec": 0.0,
                "fps": 0.0,
                "pulse_tail": self.pulse_tail,
            }

        t_arr = np.asarray([item[0] for item in self._buffer], dtype=np.float64)
        rgb_mat = np.asarray([item[1] for item in self._buffer], dtype=np.float64)
        span_sec = float(t_arr[-1] - t_arr[0])
        est_fps = float((len(t_arr) - 1) / max(span_sec, 1e-6))

        if span_sec < self.min_seconds or len(t_arr) < 32:
            return {
                "status": "buffering" if face_detected else "no_face",
                "bpm": self.current_bpm,
                "raw_bpm": self.raw_bpm,
                "snr_db": self.snr_db,
                "buffer_sec": span_sec,
                "fps": est_fps,
                "pulse_tail": self.pulse_tail,
            }

        should_eval = (
            self._last_eval_ts is None
            or (ts - self._last_eval_ts) >= self.update_interval_sec
        )
        if should_eval:
            n_uniform = max(int(round(span_sec * self.target_fs)), 64)
            t_uniform = np.linspace(t_arr[0], t_arr[-1], n_uniform, dtype=np.float64)
            uniform_rgb = np.column_stack([
                np.interp(t_uniform, t_arr, rgb_mat[:, c]) for c in range(3)
            ])

            if self.method == "pos":
                pulse = extract_pos(uniform_rgb, fs=self.target_fs)
            else:
                pulse = extract_chrom(uniform_rgb, fs=self.target_fs)

            bpm = float(estimate_bpm_fft(pulse, fs=self.target_fs))
            self.raw_bpm = bpm
            self.current_bpm = (
                bpm
                if self.current_bpm is None
                else (1.0 - self.bpm_ema_alpha) * self.current_bpm + self.bpm_ema_alpha * bpm
            )
            self.snr_db = self._compute_spectral_snr_db(pulse, bpm)
            self.pulse_tail = pulse[-min(150, len(pulse)):].copy()
            self._last_eval_ts = ts

        return {
            "status": "ready" if face_detected else "stale_face",
            "bpm": self.current_bpm,
            "raw_bpm": self.raw_bpm,
            "snr_db": self.snr_db,
            "buffer_sec": span_sec,
            "fps": est_fps,
            "pulse_tail": self.pulse_tail,
        }


def annotate_demo_frame(
    frame_bgr: np.ndarray,
    landmarks_norm: np.ndarray | None,
    tracker_state: dict,
    method: str = "pos",
    min_seconds: float = 6.0,
) -> np.ndarray:
    """Render facial outline, BPM HUD, and live pulse sparkline onto display frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if landmarks_norm is not None and len(landmarks_norm) > max(face_oval_indices):
        oval_pts = np.column_stack([
            landmarks_norm[face_oval_indices, 0] * w,
            landmarks_norm[face_oval_indices, 1] * h,
        ]).astype(np.int32)
        cv2.polylines(canvas, [oval_pts], isClosed=True, color=(80, 220, 120), thickness=1)

    status = tracker_state["status"]
    bpm = tracker_state["bpm"]
    fps = tracker_state["fps"]
    buf_sec = tracker_state["buffer_sec"]
    snr_db = tracker_state["snr_db"]

    cv2.rectangle(canvas, (12, 12), (min(w - 12, 410), 104), (20, 24, 30), thickness=-1)
    if bpm is not None and status in ("ready", "stale_face"):
        color = (70, 235, 130) if status == "ready" else (0, 200, 255)
        headline = f"HR: {bpm:.1f} BPM  [{method.upper()}]"
    elif status == "no_face":
        color = (70, 80, 245)
        headline = "No face detected"
    else:
        color = (0, 210, 255)
        headline = f"Buffering {buf_sec:.1f} / {min_seconds:.1f}s..."

    cv2.putText(canvas, headline, (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    snr_str = f" | SNR: {snr_db:+.1f} dB" if snr_db is not None else ""
    sub = f"FPS: {fps:.1f}{snr_str}  (Press 'q' / [X] to quit)"
    cv2.putText(canvas, sub, (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 215, 220), 1, cv2.LINE_AA)

    tail = tracker_state.get("pulse_tail")
    if tail is not None and len(tail) >= 8 and h > 160 and w > 220:
        box_w, box_h = min(260, w - 32), 64
        x0, y0 = 16, h - box_h - 16
        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (20, 24, 30), thickness=-1)
        norm_tail = tail - np.mean(tail)
        scale = max(float(np.max(np.abs(norm_tail))), 1e-6)
        norm_tail = norm_tail / scale
        xs = np.linspace(x0 + 6, x0 + box_w - 6, len(norm_tail))
        ys = (y0 + box_h / 2.0) - norm_tail * (box_h * 0.38)
        pts = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(canvas, [pts], isClosed=False, color=(70, 235, 130), thickness=2, lineType=cv2.LINE_AA)

    return canvas


DEMO_WINDOW_NAME = "CardioBreak Live rPPG"


def _check_window_state(window_name: str, seen_visible: bool) -> tuple[bool, bool]:
    """Track window visibility and detect user clicks on the window [X] close button."""
    try:
        visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return seen_visible, seen_visible
    if visible >= 1.0:
        return True, False
    return seen_visible, seen_visible


def run_webcam_demo(
    camera_id: int = 0,
    video_path: str | None = None,
    model_path: str = "models/face_landmarker.task",
    method: str = "pos",
    window_sec: float = 10.0,
) -> None:
    """Run interactive real-time rPPG BPM extractor on webcam or recorded video file."""
    import mediapipe as mp

    source = str(video_path) if video_path is not None else camera_id
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    tracker = RealtimeRPPGTracker(window_sec=window_sec, method=method)
    landmarker = None
    prev_coords = None
    start_time = time.monotonic()
    last_ts_ms = -1
    frame_idx = 0
    window_seen_visible = False
    file_fps = float(cap.get(cv2.CAP_PROP_FPS)) if video_path is not None else 0.0

    try:
        landmarker = create_face_landmarker(
            model_path, auto_download=True, min_detection_confidence=0.35
        )
        print(
            f"CardioBreak live rPPG demo running ({method.upper()}). "
            "Press 'q', ESC, or click [X] to quit."
        )
        while True:
            ret, bgr = cap.read()
            if not ret:
                break

            if video_path is not None and np.isfinite(file_fps) and file_fps > 0:
                t_sec = frame_idx / file_fps
            else:
                t_sec = time.monotonic() - start_time
            frame_idx += 1

            ts_ms = max(int(round(t_sec * 1000.0)), last_ts_ms + 1)
            last_ts_ms = ts_ms

            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
            )

            mean_rgb = None
            smoothed = None
            if res.face_landmarks:
                smoothed = smooth_landmark_coordinates(
                    res.face_landmarks[0], prev_coords, smoothing_factor=0.7
                )
                prev_coords = smoothed
                h, w, _ = rgb.shape
                roi_means = _extract_roi_rgb_means(
                    rgb,
                    smoothed,
                    w,
                    h,
                    include_forehead=True,
                    allow_partial=True,
                )
                valid_vecs = [
                    vec for vec in roi_means.values() if np.all(np.isfinite(vec))
                ]
                if valid_vecs:
                    mean_rgb = np.mean(np.asarray(valid_vecs, dtype=np.float64), axis=0)
            else:
                prev_coords = None

            state = tracker.update(t_sec, mean_rgb)
            display = annotate_demo_frame(
                bgr, smoothed, state, method=tracker.method, min_seconds=tracker.min_seconds
            )
            if window_seen_visible:
                window_seen_visible, should_exit = _check_window_state(
                    DEMO_WINDOW_NAME, window_seen_visible
                )
                if should_exit:
                    break

            cv2.imshow(DEMO_WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            window_seen_visible, should_exit = _check_window_state(
                DEMO_WINDOW_NAME, window_seen_visible
            )
            if should_exit:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CardioBreak Live Real-Time Webcam rPPG Demo")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file instead of webcam")
    parser.add_argument("--model", type=str, default="models/face_landmarker.task", help="MediaPipe task model path")
    parser.add_argument("--method", choices=["pos", "chrom"], default="pos", help="rPPG algorithm (pos or chrom)")
    parser.add_argument("--window", type=float, default=10.0, help="Sliding window seconds (default: 10.0)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_webcam_demo(
        camera_id=args.camera,
        video_path=args.video,
        model_path=args.model,
        method=args.method,
        window_sec=args.window,
    )
