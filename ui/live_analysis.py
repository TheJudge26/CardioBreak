"""Real-time multi-ROI M2 detector analyzer, spectrum, quality, and pulse injector.

Pure signal-processing components used by the presenter console's live laptop
camera pipeline.  All components reuse the exact mathematical primitives from
``rppg_core``, ``deepfake_detector``, and ``pulse_attacker``.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from scipy import signal as sp_signal

from deepfake_detector import (
    CARDIAC_BAND_HZ,
    RESIDUAL_BAND_HIGH_HZ,
    ROI_NAMES,
    ROI_PAIRS,
    _resolve_welch_params,
    compute_coherence_features,
    compute_cross_roi_sync_features,
    compute_spectral_pivot_features,
    extract_video_window_features,
    load_detector_weights,
    score_detector_weights,
)
from pulse_attacker import (
    DEFAULT_HEMOGLOBIN_WEIGHTS,
    ModulationMode,
    SKIN_ROI_PATCHES,
    apply_tpdf_dithering,
    build_feathered_skin_alpha_maps,
    scale_pulse_delta,
    validate_modulation_mode,
    variant_d_sample,
)
from rppg_core import estimate_bpm_fft, extract_chrom, extract_green, extract_pos, face_oval_indices
from webcam_demo import RealtimeRPPGTracker


def compute_cardiac_spectrum(
    pulse: np.ndarray | None,
    fs: float = 30.0,
    n_bins: int = 64,
) -> dict[str, Any]:
    """Compute a normalized cardiac-band (42-180 BPM) FFT power spectrum and SNR."""
    empty_axis = [
        round(float(v), 1)
        for v in np.linspace(CARDIAC_BAND_HZ[0] * 60.0, CARDIAC_BAND_HZ[1] * 60.0, n_bins)
    ]
    if pulse is None or not np.isfinite(fs) or fs <= 7.0:
        return {
            "bpm_axis": empty_axis,
            "power": [0.0] * n_bins,
            "peak_bpm": None,
            "snr_db": None,
        }

    arr = np.asarray(pulse, dtype=np.float64).reshape(-1)
    if arr.size < 32 or not np.all(np.isfinite(arr)) or float(np.std(arr)) < 1e-12:
        return {
            "bpm_axis": empty_axis,
            "power": [0.0] * n_bins,
            "peak_bpm": None,
            "snr_db": None,
        }

    n = arr.size
    n_fft = max(2048, 1 << (n - 1).bit_length() + 2)
    centered = arr - float(np.mean(arr))
    win = np.hanning(n)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    power = np.abs(np.fft.rfft(centered * win, n=n_fft)) ** 2

    inband = (freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1])
    if not np.any(inband):
        return {
            "bpm_axis": empty_axis,
            "power": [0.0] * n_bins,
            "peak_bpm": None,
            "snr_db": None,
        }

    band_freqs = freqs[inband]
    band_power = power[inband]
    peak_idx = int(np.argmax(band_power))
    f0 = float(band_freqs[peak_idx])
    peak_bpm = f0 * 60.0

    sig_mask = inband & (
        (np.abs(freqs - f0) <= 0.15) | (np.abs(freqs - 2.0 * f0) <= 0.20)
    )
    noise_mask = inband & (~sig_mask)
    sig_pow = float(np.sum(power[sig_mask]))
    noise_pow = float(np.sum(power[noise_mask])) if np.any(noise_mask) else 1e-12
    snr_db = float(10.0 * np.log10(max(sig_pow, 1e-12) / max(noise_pow, 1e-12)))

    target_freqs = np.linspace(CARDIAC_BAND_HZ[0], CARDIAC_BAND_HZ[1], n_bins, dtype=np.float64)
    interp_pow = np.interp(target_freqs, band_freqs, band_power)
    max_pow = float(np.max(interp_pow))
    norm_pow = interp_pow / max_pow if max_pow > 1e-15 else np.zeros(n_bins, dtype=np.float64)

    return {
        "bpm_axis": [round(float(f * 60.0), 1) for f in target_freqs],
        "power": [round(float(v), 4) for v in np.clip(norm_pow, 0.0, 1.0)],
        "peak_bpm": round(peak_bpm, 2),
        "snr_db": round(snr_db, 2),
    }


class LiveRPPGTracker(RealtimeRPPGTracker):
    """RealtimeRPPGTracker extension that preserves full-window FFT spectra."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_spectrum: dict[str, Any] = compute_cardiac_spectrum(None)

    def reset(self) -> None:
        """Reset sample buffers, BPM state, and cached full-window spectrum."""
        super().reset()
        self.last_spectrum = compute_cardiac_spectrum(None)

    def update(self, timestamp_sec: float, mean_rgb: np.ndarray | None) -> dict[str, Any]:
        """Update pulse tracker and attach the full-window cardiac FFT spectrum."""
        prev_eval_ts = self._last_eval_ts
        state = super().update(timestamp_sec, mean_rgb)
        if self._last_eval_ts != prev_eval_ts and len(self._buffer) >= 32:
            t_arr = np.asarray([item[0] for item in self._buffer], dtype=np.float64)
            rgb_mat = np.asarray([item[1] for item in self._buffer], dtype=np.float64)
            span_sec = float(t_arr[-1] - t_arr[0])
            n_uniform = max(int(round(span_sec * self.target_fs)), 64)
            t_uniform = np.linspace(t_arr[0], t_arr[-1], n_uniform, dtype=np.float64)
            uniform_rgb = np.column_stack([
                np.interp(t_uniform, t_arr, rgb_mat[:, c]) for c in range(3)
            ])
            try:
                if self.method == "pos":
                    full_pulse = extract_pos(uniform_rgb, fs=self.target_fs)
                elif self.method == "chrom":
                    full_pulse = extract_chrom(uniform_rgb, fs=self.target_fs)
                else:
                    full_pulse = extract_green(uniform_rgb, fs=self.target_fs)
                self.last_spectrum = compute_cardiac_spectrum(full_pulse, fs=self.target_fs)
            except ValueError:
                pass
        state["spectrum"] = dict(self.last_spectrum)
        return state


def compute_live_skin_alpha_maps(
    frame_bgr: np.ndarray,
    landmarks_norm: np.ndarray | None,
) -> dict[str, np.ndarray] | None:
    """Build feathered facial skin alpha maps once per frame for live simulation/injection."""
    if landmarks_norm is None:
        return None
    h, w = frame_bgr.shape[:2]
    lm = np.asarray(landmarks_norm, dtype=np.float64)
    face_h = float(np.max(lm[:, 1]) - np.min(lm[:, 1])) * h if lm.ndim == 2 and len(lm) else float(h)
    feather_sigma = max(1.5, min(5.0, face_h / 45.0))
    return build_feathered_skin_alpha_maps(landmarks_norm, w, h, feather_sigma=feather_sigma)


def evaluate_signal_quality(
    landmarks_norm: np.ndarray | None,
    prev_landmarks_norm: np.ndarray | None,
    roi_means: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Assess capture/tracking quality decoupled from cardiac SNR.

    Measures face presence, valid ROI count, inter-frame landmark motion, and
    mean skin luminance so stationary deepfakes (low cardiac SNR) are still
    classified by the detector while moving/unlit users get a low-signal prompt.
    """
    roi_flags = {roi: False for roi in ROI_NAMES}
    valid_vecs: list[np.ndarray] = []
    if roi_means:
        for roi in ROI_NAMES:
            vec = roi_means.get(roi)
            if vec is not None:
                arr = np.asarray(vec, dtype=np.float64).reshape(-1)
                if arr.shape == (3,) and np.all(np.isfinite(arr)):
                    roi_flags[roi] = True
                    valid_vecs.append(arr)

    if landmarks_norm is None:
        return {
            "level": "low",
            "motion": 0.0,
            "luminance": None,
            "rois": roi_flags,
            "reason": "No face detected",
        }

    motion = 0.0
    if (
        prev_landmarks_norm is not None
        and prev_landmarks_norm.shape == landmarks_norm.shape
        and len(landmarks_norm) > max(face_oval_indices)
    ):
        delta = landmarks_norm[face_oval_indices] - prev_landmarks_norm[face_oval_indices]
        motion = float(np.mean(np.linalg.norm(delta, axis=1)))

    luminance: float | None = None
    if valid_vecs:
        mean_rgb = np.mean(np.asarray(valid_vecs, dtype=np.float64), axis=0)
        luminance = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])

    valid_count = sum(1 for ok in roi_flags.values() if ok)
    if valid_count < 2:
        level, reason = "low", "Need at least 2 visible skin regions"
    elif motion > 0.028:
        level, reason = "low", "Too much head motion — hold steady"
    elif luminance is None or luminance < 35.0:
        level, reason = "low", "Lighting too dark — face a light source"
    elif luminance > 240.0:
        level, reason = "low", "Face overexposed — reduce direct glare"
    elif motion > 0.014 or luminance < 55.0:
        level, reason = "fair", "Hold steady for best accuracy"
    else:
        level, reason = "good", None

    return {
        "level": level,
        "motion": round(motion, 5),
        "luminance": round(luminance, 1) if luminance is not None else None,
        "rois": roi_flags,
        "reason": reason,
    }


def _narrowband_filter(sig: np.ndarray, fs: float, center_hz: float, half_bw_hz: float = 0.28) -> np.ndarray:
    """Zero-phase narrowband Butterworth filter around the consensus pulse frequency."""
    nyq = 0.5 * fs
    lo = max(CARDIAC_BAND_HZ[0], center_hz - half_bw_hz)
    hi = min(CARDIAC_BAND_HZ[1], center_hz + half_bw_hz, 0.92 * nyq)
    if hi - lo < 0.20 or len(sig) < 48:
        return sig
    sos = sp_signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    try:
        return np.asarray(sp_signal.sosfiltfilt(sos, sig), dtype=np.float64)
    except ValueError:
        return sig


class LiveDetectorAnalyzer:
    """Selectable webcam proxy or exported 51-feature DFD LogisticRegression.

    Proxy scoring uses a 0.50 gate and EMA. Trained scoring reports the raw
    classifier probability with a 0.65 presentation threshold; the offline
    benchmark's 0.65 ROC-AUC gate and 0.50 voting threshold are separate.
    """

    def __init__(
        self,
        window_sec: float = 10.0,
        min_seconds: float = 6.0,
        target_fs: float = 30.0,
        update_interval_sec: float = 1.0,
        gate: float = 0.50,
        score_ema_alpha: float = 0.35,
        scoring_mode: Literal["proxy", "trained_dfd"] = "proxy",
        detector_weights: dict[str, Any] | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        if window_sec < 4.0:
            raise ValueError(f"window_sec must be >= 4.0 (got {window_sec})")
        if not (3.5 <= min_seconds <= window_sec):
            raise ValueError(f"min_seconds must lie in [3.5, {window_sec}] (got {min_seconds})")
        if target_fs <= 7.0:
            raise ValueError(f"target_fs must be > 7.0 Hz (got {target_fs})")

        self.window_sec = float(window_sec)
        self.min_seconds = float(min_seconds)
        self.target_fs = float(target_fs)
        self.update_interval_sec = float(update_interval_sec)
        self.gate = float(gate)
        self.score_ema_alpha = float(score_ema_alpha)
        self._proxy_gate = self.gate
        self.scoring_mode = "proxy"
        self._detector_weights = detector_weights
        self._weights_path = Path(weights_path) if weights_path is not None else None

        self._buffer: deque[tuple[float, dict[str, np.ndarray]]] = deque()
        self._last_eval_ts: float | None = None
        self._last_result: dict[str, Any] | None = None
        self._ema_score: float | None = None
        self.set_scoring_mode(scoring_mode)

    def set_scoring_mode(self, scoring_mode: str) -> None:
        """Validate the selected model before resetting buffered scores."""
        if scoring_mode not in ("proxy", "trained_dfd"):
            raise ValueError(f"Unsupported scoring_mode: {scoring_mode}")
        if scoring_mode == "trained_dfd":
            weights = self._detector_weights
            if weights is None:
                if self._weights_path is None or not self._weights_path.is_file():
                    raise ValueError("Trained DFD weights are unavailable. Prepare models/dfd_detector.json first.")
                weights = load_detector_weights(self._weights_path)
            # Validate the full schema even while the analyzer is still buffering.
            score_detector_weights(np.empty((0, 51)), weights)
            self._detector_weights = weights
        if scoring_mode != self.scoring_mode:
            self.scoring_mode = scoring_mode
            self.reset()
        self.gate = 0.65 if scoring_mode == "trained_dfd" else self._proxy_gate

    def model_info(self) -> dict[str, Any]:
        """Telemetry shared by buffering, held, and ready model states."""
        return {
            "scoring_mode": self.scoring_mode,
            "model": "DFD LogisticRegression · 51 features" if self.scoring_mode == "trained_dfd" else "Live physiology proxy",
            "gate": self.gate,
        }

    def reset(self, *, keep_last_result: bool = False) -> None:
        """Clear accumulated multi-ROI buffers (optionally holding last verdict across loops)."""
        self._buffer.clear()
        self._last_eval_ts = None
        if not keep_last_result:
            self._last_result = None
            self._ema_score = None

    def _buffering_payload(self, progress: float, num_rois: int = 0) -> dict[str, Any]:
        if self._last_result is not None and self._last_result.get("status") == "ready":
            held = dict(self._last_result)
            held["progress"] = round(float(np.clip(progress, 0.0, 0.99)), 3)
            return held
        return {
            "status": "buffering",
            "progress": round(float(np.clip(progress, 0.0, 0.99)), 3),
            "score": None,
            "verdict": None,
            **self.model_info(),
            "coherence": None,
            "coherence_contrast": None,
            "plv": None,
            "entropy": None,
            "papr": None,
            "bpm_spread": None,
            "snr_db": None,
            "roi_bpms": {},
            "num_rois": int(num_rois),
        }

    def update(
        self,
        timestamp_sec: float,
        roi_means: dict[str, np.ndarray] | None,
        *,
        signal_quality: str = "good",
    ) -> dict[str, Any]:
        """Ingest one frame's per-ROI RGB means and return latest M2 live telemetry."""
        ts = float(timestamp_sec)
        cutoff = ts - self.window_sec
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

        if signal_quality == "low":
            if self._last_result is not None:
                held = dict(self._last_result)
                held["status"] = "low_signal"
                return held
            span = float(self._buffer[-1][0] - self._buffer[0][0]) if len(self._buffer) >= 2 else 0.0
            payload = self._buffering_payload(min(span / self.min_seconds, 0.99), num_rois=0)
            payload["status"] = "low_signal"
            return payload

        if roi_means:
            cleaned_entry: dict[str, np.ndarray] = {}
            for roi in ROI_NAMES:
                vec = roi_means.get(roi)
                if vec is not None:
                    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
                    if arr.shape == (3,) and np.all(np.isfinite(arr)):
                        cleaned_entry[roi] = arr.copy()
            if cleaned_entry:
                if self._buffer and ts <= self._buffer[-1][0]:
                    ts = self._buffer[-1][0] + 1e-4
                self._buffer.append((ts, cleaned_entry))

        if len(self._buffer) < 2:
            return self._buffering_payload(0.0, num_rois=0)

        t_start = self._buffer[0][0]
        t_end = self._buffer[-1][0]
        span_sec = float(t_end - t_start)
        progress = min(span_sec / self.min_seconds, 1.0)
        if span_sec < self.min_seconds or len(self._buffer) < 36:
            return self._buffering_payload(progress, num_rois=0)

        should_eval = (
            self._last_eval_ts is None
            or self._last_result is None
            or (ts - self._last_eval_ts) >= self.update_interval_sec
        )
        if not should_eval and self._last_result is not None:
            return dict(self._last_result)

        result = self._evaluate(t_start, t_end, span_sec)
        self._last_eval_ts = ts
        if result["status"] == "ready":
            self._last_result = result
        return dict(result)

    def _evaluate(self, t_start: float, t_end: float, span_sec: float) -> dict[str, Any]:
        n_uniform = max(int(round(span_sec * self.target_fs)), 96)
        t_uniform = np.linspace(t_start, t_end, n_uniform, dtype=np.float64)
        broadband_hi = min(RESIDUAL_BAND_HIGH_HZ, 0.45 * self.target_fs)

        cardiac_pulses: dict[str, np.ndarray] = {}
        broadband_pulses: dict[str, np.ndarray] = {}
        roi_bpms: dict[str, float] = {}
        roi_snrs: list[float] = []
        uniform_rois: dict[str, np.ndarray] = {}

        for roi in ROI_NAMES:
            roi_ts = [item[0] for item in self._buffer if roi in item[1]]
            roi_vals = [item[1][roi] for item in self._buffer if roi in item[1]]
            if len(roi_ts) < max(32, int(0.55 * len(self._buffer))):
                continue
            t_arr = np.asarray(roi_ts, dtype=np.float64)
            rgb_mat = np.asarray(roi_vals, dtype=np.float64)
            uniform_rgb = np.column_stack([
                np.interp(t_uniform, t_arr, rgb_mat[:, c]) for c in range(3)
            ])
            if np.any(np.mean(uniform_rgb, axis=0) <= 1e-6):
                continue
            uniform_rois[roi] = uniform_rgb
            try:
                cardiac = extract_pos(
                    uniform_rgb,
                    fs=self.target_fs,
                    win_sec=1.6,
                    low_hz=CARDIAC_BAND_HZ[0],
                    high_hz=CARDIAC_BAND_HZ[1],
                )
                broadband = extract_chrom(
                    uniform_rgb,
                    fs=self.target_fs,
                    win_sec=1.6,
                    low_hz=CARDIAC_BAND_HZ[0],
                    high_hz=broadband_hi,
                    filter_chrom_components=False,
                )
                bpm = float(estimate_bpm_fft(cardiac, fs=self.target_fs))
                spec = compute_cardiac_spectrum(cardiac, fs=self.target_fs, n_bins=32)
            except ValueError:
                continue

            cardiac_pulses[roi] = cardiac
            broadband_pulses[roi] = broadband
            if np.isfinite(bpm):
                roi_bpms[roi] = round(bpm, 1)
            if spec["snr_db"] is not None:
                roi_snrs.append(float(spec["snr_db"]))

        if len(cardiac_pulses) < 2:
            return self._buffering_payload(0.95, num_rois=len(cardiac_pulses))

        consensus_hz = (
            float(np.median(list(roi_bpms.values()))) / 60.0
            if roi_bpms
            else 1.25
        )
        narrow_pulses = {
            roi: _narrowband_filter(sig, self.target_fs, consensus_hz, half_bw_hz=0.28)
            for roi, sig in cardiac_pulses.items()
        }

        peak_coh_vals: list[float] = []
        contrast_vals: list[float] = []
        plv_vals: list[float] = []
        for r1, r2 in ROI_PAIRS:
            if r1 in broadband_pulses and r2 in broadband_pulses:
                coh_feats = compute_coherence_features(
                    broadband_pulses[r1], broadband_pulses[r2], fs=self.target_fs
                )
                sync_feats = compute_cross_roi_sync_features(
                    narrow_pulses[r1], narrow_pulses[r2], fs=self.target_fs
                )
                peak_coh_vals.append(float(coh_feats[2]))
                contrast_vals.append(float(coh_feats[5]))
                plv_vals.append(float(sync_feats[0]))

        entropy_vals: list[float] = []
        papr_vals: list[float] = []
        nperseg, _ = _resolve_welch_params(n_uniform, self.target_fs)
        welch_freqs = np.fft.rfftfreq(nperseg, d=1.0 / self.target_fs)
        n_cardiac_bins = int(np.sum((welch_freqs >= CARDIAC_BAND_HZ[0]) & (welch_freqs <= CARDIAC_BAND_HZ[1])))
        max_papr = math.log1p(max(n_cardiac_bins, 2))

        for roi, broadband in broadband_pulses.items():
            piv_feats = compute_spectral_pivot_features(broadband, fs=self.target_fs)
            entropy_vals.append(float(piv_feats[4]))
            papr_vals.append(float(piv_feats[5]))

        if not peak_coh_vals or not entropy_vals:
            return self._buffering_payload(0.95, num_rois=len(cardiac_pulses))

        mean_coh = float(np.mean(peak_coh_vals))
        mean_contrast = float(np.mean(contrast_vals))
        mean_plv = float(np.mean(plv_vals))
        mean_entropy = float(np.mean(entropy_vals))
        mean_papr = float(np.mean(papr_vals))
        mean_snr = float(np.mean(roi_snrs)) if roi_snrs else -5.0
        bpm_spread = (
            float(max(roi_bpms.values()) - min(roi_bpms.values()))
            if len(roi_bpms) >= 2
            else 40.0
        )

        # Calibrated real-webcam physiology sub-scores in [0, 1]
        coh_score = float(np.clip((mean_coh - 0.22) / 0.50, 0.0, 1.0))
        contrast_score = float(np.clip((mean_contrast + 0.05) / 0.30, 0.0, 1.0))
        plv_score = float(np.clip((mean_plv - 0.30) / 0.48, 0.0, 1.0))
        bpm_agreement = float(math.exp(-bpm_spread / 14.0))
        snr_score = float(1.0 / (1.0 + math.exp(-(mean_snr + 1.5) / 2.2)))
        norm_papr = float(np.clip(mean_papr / max(max_papr, 1e-6), 0.0, 1.0))
        spectral_sharpness = 0.55 * norm_papr + 0.45 * (1.0 - float(np.clip(mean_entropy, 0.0, 1.0)))

        realness = (
            0.22 * coh_score
            + 0.12 * contrast_score
            + 0.24 * plv_score
            + 0.22 * bpm_agreement
            + 0.12 * snr_score
            + 0.08 * spectral_sharpness
        )
        raw_fake_score = float(np.clip(1.0 - realness, 0.0, 1.0))
        if self.scoring_mode == "trained_dfd":
            if len(uniform_rois) != len(ROI_NAMES):
                return self._buffering_payload(0.95, num_rois=len(uniform_rois))
            coh, pivot = extract_video_window_features(
                {**uniform_rois, "fps": self.target_fs},
                window_sec=self.window_sec,
                step_sec=self.window_sec,
            )
            if len(coh) == 0:
                return self._buffering_payload(0.95, num_rois=len(uniform_rois))
            smoothed_score = float(np.mean(score_detector_weights(
                np.hstack([coh, pivot]), self._detector_weights
            )))
        elif self._ema_score is None:
            smoothed_score = raw_fake_score
        else:
            smoothed_score = (
                (1.0 - self.score_ema_alpha) * self._ema_score
                + self.score_ema_alpha * raw_fake_score
            )
        self._ema_score = smoothed_score
        verdict = "FAKE" if smoothed_score >= self.gate else "REAL"

        return {
            "status": "ready",
            "progress": 1.0,
            "score": round(smoothed_score, 4),
            "verdict": verdict,
            **self.model_info(),
            "coherence": round(mean_coh, 4),
            "coherence_contrast": round(mean_contrast, 4),
            "plv": round(mean_plv, 4),
            "entropy": round(mean_entropy, 4),
            "papr": round(mean_papr, 4),
            "bpm_spread": round(bpm_spread, 1),
            "snr_db": round(mean_snr, 2),
            "roi_bpms": roi_bpms,
            "num_rois": len(cardiac_pulses),
        }


class LivePulseInjector:
    """Real-time synthetic pulse injector over a feathered facial skin matte."""

    def __init__(
        self,
        variant: str = "b",
        target_bpm: float = 105.0,
        amplitude: float = 0.8,
        visual_boost: float = 1.0,
        seed: int = 42,
        modulation_mode: ModulationMode = "additive",
    ) -> None:
        self.variant = "b"
        self.target_bpm = 105.0
        self.amplitude = 0.8
        self.visual_boost = 1.0
        self.modulation_mode: ModulationMode = "additive"
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._display_rng = np.random.default_rng(self._seed + 7919)
        self._hrv_p1 = float(self._rng.uniform(0.0, 2.0 * np.pi))
        self._hrv_p2 = float(self._rng.uniform(0.0, 2.0 * np.pi))
        # Use a dedicated stream so Variant D does not change Variant C's
        # existing per-patch random parameters for a given seed.
        self._respiratory_phase = float(
            np.random.default_rng(self._seed + 104729).uniform(0.0, 2.0 * np.pi)
        )
        self._patch_params: dict[str, tuple[float, float, float, float]] = {}
        self._init_patch_params()

        self._phase = 0.0
        self._last_ts: float | None = None
        self.configure(
            variant=variant,
            target_bpm=target_bpm,
            amplitude=amplitude,
            visual_boost=visual_boost,
            modulation_mode=modulation_mode,
        )

    def _init_patch_params(self) -> None:
        self._patch_params = {}
        for patch in SKIN_ROI_PATCHES:
            self._patch_params[patch] = (
                float(self._rng.uniform(-0.35, 0.35)),  # static phase offset
                float(self._rng.uniform(0.08, 0.22)),   # slow drift freq Hz
                float(self._rng.uniform(0.0, 2.0 * np.pi)),  # drift phase
                float(1.0 + self._rng.uniform(-0.20, 0.20)),  # amplitude jitter
            )

    def reset(self) -> None:
        """Reset phase integrator while keeping configuration intact."""
        self._phase = 0.0
        self._last_ts = None

    def configure(
        self,
        *,
        variant: str | None = None,
        target_bpm: float | None = None,
        amplitude: float | None = None,
        visual_boost: float | None = None,
        modulation_mode: ModulationMode | None = None,
    ) -> dict[str, Any]:
        """Validate and update live injection parameters."""
        if modulation_mode is not None:
            validate_modulation_mode(modulation_mode)
        if variant is not None:
            v = str(variant).lower().strip()
            if v not in ("a", "b", "c", "d"):
                raise ValueError(f"Unsupported attack variant: {variant} (expected a, b, c, or d)")
            self.variant = v
        if target_bpm is not None:
            bpm = float(target_bpm)
            if not np.isfinite(bpm) or not (42.0 <= bpm <= 180.0):
                raise ValueError(f"target_bpm must lie in [42, 180] (got {target_bpm})")
            self.target_bpm = bpm
        if amplitude is not None:
            amp = float(amplitude)
            if not np.isfinite(amp) or not (0.0 <= amp <= 10.0):
                raise ValueError(f"amplitude must lie in [0.0, 10.0] (got {amplitude})")
            self.amplitude = amp
        if visual_boost is not None:
            boost = float(visual_boost)
            if not np.isfinite(boost) or not (1.0 <= boost <= 20.0):
                raise ValueError(f"visual_boost must lie in [1.0, 20.0] (got {visual_boost})")
            self.visual_boost = boost
        if modulation_mode is not None:
            self.modulation_mode = modulation_mode
        return self.config_dict()

    def config_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "target_bpm": round(self.target_bpm, 1),
            "amplitude": round(self.amplitude, 2),
            "visual_boost": round(self.visual_boost, 1),
            "modulation_mode": self.modulation_mode,
        }

    def _advance_phase(self, timestamp_sec: float) -> float:
        ts = float(timestamp_sec)
        f0 = self.target_bpm / 60.0
        if self.variant == "a":
            self._last_ts = ts
            self._phase = 2.0 * np.pi * f0 * ts
            return self._phase

        if self._last_ts is None:
            dt = 0.0
            self._phase = 2.0 * np.pi * f0 * ts
        else:
            dt = max(0.0, min(ts - self._last_ts, 0.5))
            drift = 0.06 * (
                0.65 * np.sin(2.0 * np.pi * 0.10 * ts + self._hrv_p1)
                + 0.35 * np.sin(2.0 * np.pi * 0.24 * ts + self._hrv_p2)
            )
            inst_freq = float(np.clip(f0 + drift, 0.70, 3.0))
            self._phase += 2.0 * np.pi * inst_freq * dt
        self._last_ts = ts
        return self._phase

    def inject_frame_with_preview(
        self,
        frame_bgr: np.ndarray,
        landmarks_norm: np.ndarray | None,
        timestamp_sec: float,
        *,
        display_boost: float = 1.0,
        alpha_maps: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float | None]:
        """Inject synthetic pulse into measured frame and optionally boost a separate display preview."""
        if landmarks_norm is None:
            copied = frame_bgr.copy()
            return copied, copied.copy(), None

        h, w = frame_bgr.shape[:2]
        if alpha_maps is None:
            alpha_maps = build_feathered_skin_alpha_maps(
                landmarks_norm, w, h, feather_sigma=5.0
            )
        skin_alpha = alpha_maps["skin_alpha"]
        # Exclude near-zero feathered halo & eye/mouth exclusion zones from TPDF dither noise.
        active_mask = skin_alpha > 0.08
        if not np.any(active_mask):
            copied = frame_bgr.copy()
            return copied, copied.copy(), None

        phase = self._advance_phase(timestamp_sec)
        eff_amp = self.amplitude * self.visual_boost

        if self.variant == "c":
            scalar_field = np.zeros((h, w), dtype=np.float32)
            ts = float(timestamp_sec)
            for patch in SKIN_ROI_PATCHES:
                static_off, drift_hz, drift_phi, amp_scale = self._patch_params[patch]
                drift_term = 0.25 * 0.35 * np.sin(2.0 * np.pi * drift_hz * ts + drift_phi)
                val = float((eff_amp * amp_scale) * np.sin(phase + static_off + drift_term))
                scalar_field += alpha_maps[patch] * val
        elif self.variant == "d":
            # The live path is causal, so it uses the conservative bound from
            # ``variant_d_sample`` rather than peeking at the complete window
            # to normalize future samples.
            val = float(variant_d_sample(
                phase, timestamp_sec, amplitude=eff_amp,
                respiratory_phase=self._respiratory_phase,
            ))
            scalar_field = skin_alpha * val
        else:
            val = float(eff_amp * np.sin(phase))
            scalar_field = skin_alpha * val

        # DEFAULT_HEMOGLOBIN_WEIGHTS = (0.3, 1.0, 0.3) is symmetric for RGB and BGR.
        weights = np.asarray(DEFAULT_HEMOGLOBIN_WEIGHTS, dtype=np.float32)
        measured = frame_bgr.copy()
        skin_pixels = frame_bgr[active_mask].astype(np.float64)
        deltas = scalar_field[active_mask, None].astype(np.float64) * weights[None, :]
        deltas = scale_pulse_delta(deltas, skin_pixels, self.modulation_mode)
        measured[active_mask] = apply_tpdf_dithering(skin_pixels + deltas, rng=self._rng)

        diff = measured.astype(np.float64) - frame_bgr.astype(np.float64)
        mse = float(np.mean(diff * diff))
        psnr_db = 99.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

        boost = max(1.0, float(display_boost))
        if boost <= 1.0 + 1e-6:
            display = measured
        else:
            display = frame_bgr.copy()
            display[active_mask] = apply_tpdf_dithering(
                skin_pixels + deltas * boost, rng=self._display_rng
            )
        return measured, display, round(psnr_db, 2)

    def inject_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks_norm: np.ndarray | None,
        timestamp_sec: float,
    ) -> tuple[np.ndarray, float | None]:
        """Apply synthetic hemoglobin pulse across feathered skin ROIs using TPDF dithering."""
        measured, _, psnr_db = self.inject_frame_with_preview(
            frame_bgr, landmarks_norm, timestamp_sec, display_boost=1.0
        )
        return measured, psnr_db


class LiveDeepfakeSimulator:
    """Suppresses live biological cardiac pulse and adds decorrelated skin jitter.

    Used in Act 2 (optional Simulate Deepfake toggle) and as Act 3's default
    left-pane deepfake proxy so the live detector genuinely scores it FAKE
    before ``LivePulseInjector`` repairs the pulse and flips it back to REAL.
    """

    _PATCH_CARDIAC_HZ = {
        "forehead": 0.92,
        "left_cheek": 1.88,
        "right_cheek": 2.58,
        "skin_rest": 1.38,
    }
    _PATCH_RESIDUAL_HZ = {
        "forehead": 4.1,
        "left_cheek": 5.3,
        "right_cheek": 6.4,
        "skin_rest": 4.8,
    }

    def __init__(
        self,
        *,
        cardiac_jitter_amp: float = 0.55,
        residual_flicker_amp: float = 1.1,
        seed: int = 101,
    ) -> None:
        self.cardiac_jitter_amp = float(cardiac_jitter_amp)
        self.residual_flicker_amp = float(residual_flicker_amp)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._phases = {
            patch: (
                float(self._rng.uniform(0.0, 2.0 * np.pi)),
                float(self._rng.uniform(0.0, 2.0 * np.pi)),
            )
            for patch in SKIN_ROI_PATCHES
        }
        self._slow_means: dict[str, np.ndarray] = {}
        self._last_ts: float | None = None

    def reset(self) -> None:
        """Reset per-patch baseline EMAs cleanly on source change."""
        self._slow_means.clear()
        self._last_ts = None

    def corrupt_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks_norm: np.ndarray | None,
        timestamp_sec: float,
        *,
        alpha_maps: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Cancel real cardiac fluctuations on skin patches and inject decorrelated jitter."""
        if landmarks_norm is None:
            return frame_bgr.copy()

        h, w = frame_bgr.shape[:2]
        if alpha_maps is None:
            alpha_maps = compute_live_skin_alpha_maps(frame_bgr, landmarks_norm)
            if alpha_maps is None:
                return frame_bgr.copy()
        skin_alpha = alpha_maps["skin_alpha"]
        active_mask = skin_alpha > 0.08
        if not np.any(active_mask):
            return frame_bgr.copy()

        ts = float(timestamp_sec)
        dt = 0.05 if self._last_ts is None else max(1e-3, min(ts - self._last_ts, 0.5))
        self._last_ts = ts
        alpha_slow = 1.0 - math.exp(-dt / 4.0)

        delta_field = np.zeros((h, w, 3), dtype=np.float32)
        hb_weights = np.asarray(DEFAULT_HEMOGLOBIN_WEIGHTS, dtype=np.float32)

        for patch in SKIN_ROI_PATCHES:
            patch_w = alpha_maps[patch]
            patch_sel = patch_w > 0.15
            if not np.any(patch_sel):
                continue

            cur_mean = np.mean(frame_bgr[patch_sel].astype(np.float64), axis=0)
            prev_slow = self._slow_means.get(patch)
            if prev_slow is None:
                slow = cur_mean.copy()
            else:
                slow = (1.0 - alpha_slow) * prev_slow + alpha_slow * cur_mean
            self._slow_means[patch] = slow

            # Cancel real cardiac-band fluctuation relative to slow skin baseline
            cancel_vec = -(cur_mean - slow)

            # Add weak decorrelated cardiac jitter + out-of-band synthesis flicker
            p_card, p_res = self._phases[patch]
            f_card = self._PATCH_CARDIAC_HZ[patch]
            f_res = self._PATCH_RESIDUAL_HZ[patch]
            jitter_scalar = (
                self.cardiac_jitter_amp * math.sin(2.0 * math.pi * f_card * ts + p_card)
                + self.residual_flicker_amp * math.sin(2.0 * math.pi * f_res * ts + p_res)
            )
            patch_delta = cancel_vec.astype(np.float32) + jitter_scalar * hb_weights
            delta_field += patch_w[:, :, None] * patch_delta[None, None, :]

        out = frame_bgr.copy()
        skin_pixels = frame_bgr[active_mask].astype(np.float64)
        out[active_mask] = apply_tpdf_dithering(
            skin_pixels + delta_field[active_mask].astype(np.float64),
            rng=self._rng,
        )
        return out


STRESS_PRESETS: dict[str, dict[str, Any]] = {
    "clean": {"kbps": 4000, "label": "4M · Clean", "jpeg_quality": None, "scale": 1.0},
    "2000k": {"kbps": 2000, "label": "2M · HD", "jpeg_quality": 72, "scale": 0.85},
    "1000k": {"kbps": 1000, "label": "1M · WebRTC", "jpeg_quality": 48, "scale": 0.72},
    "500k": {"kbps": 500, "label": "500k · Social", "jpeg_quality": 28, "scale": 0.58},
    "250k": {"kbps": 250, "label": "250k · Heavy", "jpeg_quality": 10, "scale": 0.36},
}


def apply_compression_stress(
    frame_bgr: np.ndarray,
    preset: str = "500k",
) -> tuple[np.ndarray, float | None]:
    """Simulate real-time streaming bitrate compression via downscale + 4:2:0 JPEG quantization.

    Returns ``(compressed_bgr, psnr_db)`` matching ``frame_bgr.shape``; ``psnr_db`` is
    ``None`` for the uncompressed ``"clean"`` preset.
    """
    if preset not in STRESS_PRESETS:
        raise ValueError(
            f"Unsupported compression preset '{preset}' (expected one of {', '.join(STRESS_PRESETS)})"
        )
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"apply_compression_stress requires 3-channel BGR frame (got {frame_bgr.shape})")

    cfg = STRESS_PRESETS[preset]
    if cfg["jpeg_quality"] is None and float(cfg["scale"]) >= 1.0:
        return frame_bgr.copy(), None

    h, w = frame_bgr.shape[:2]
    scale = float(cfg["scale"])
    work = frame_bgr
    if scale < 0.999:
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        work = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])]
    )
    if not ok:
        raise RuntimeError("Compression stress JPEG encode failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Compression stress JPEG decode failed")

    if decoded.shape[:2] != (h, w):
        decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_LINEAR)

    diff = frame_bgr.astype(np.float64) - decoded.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr_db = 100.0 if mse < 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    return decoded, round(psnr_db, 2)
