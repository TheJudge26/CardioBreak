"""Live session scorecard tracking and JSON report formatting for CardioBreak UI."""

from __future__ import annotations

import time
from typing import Any


def empty_session_log() -> dict[str, Any]:
    """Return a clean initial session scorecard dictionary."""
    return {
        "act1": None,
        "act2_real": None,
        "act2_sim_fake": None,
        "act2_uploaded": None,
        "act3": None,
        "act4_sweep": {},
        "act4_sweep_by_input": {"raw": {}, "injected": {}},
    }


class SessionScorecard:
    """Accumulates isolated Acts 1-4 live measurements for the Act 4 scorecard."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = empty_session_log()

    def clear(self) -> None:
        """Reset all recorded session telemetry."""
        self._data = empty_session_log()

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe deep copy of the recorded scorecard."""
        by_input = self._data.get("act4_sweep_by_input") or {"raw": {}, "injected": {}}
        return {
            "act1": dict(self._data["act1"]) if self._data["act1"] else None,
            "act2_real": dict(self._data["act2_real"]) if self._data["act2_real"] else None,
            "act2_sim_fake": (
                dict(self._data["act2_sim_fake"]) if self._data["act2_sim_fake"] else None
            ),
            "act2_uploaded": (
                dict(self._data["act2_uploaded"]) if self._data.get("act2_uploaded") else None
            ),
            "act3": dict(self._data["act3"]) if self._data["act3"] else None,
            "act4_sweep": {k: dict(v) for k, v in self._data["act4_sweep"].items()},
            "act4_sweep_by_input": {
                "raw": {k: dict(v) for k, v in (by_input.get("raw") or {}).items()},
                "injected": {k: dict(v) for k, v in (by_input.get("injected") or {}).items()},
            },
        }

    def record(
        self,
        *,
        mode: str,
        active_act: int,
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
    ) -> dict[str, Any]:
        """Record one frame's telemetry into the matching act slot and return a snapshot."""
        if mode in ("camera", "uploaded_clip"):
            if (
                clean_bpm is not None
                and not simulate_fake
                and (active_act == 1 or self._data["act1"] is None)
            ):
                self._data["act1"] = {
                    "bpm": clean_bpm,
                    "snr_db": clean_snr,
                    "method": method_name,
                    "signal_quality": sig_quality.get("level"),
                    "source": "uploaded" if mode == "uploaded_clip" else "camera",
                }
            if clean_det and clean_det.get("status") == "ready":
                entry = {
                    "scoring_mode": clean_det.get("scoring_mode", "proxy"),
                    "model": clean_det.get("model", "Live physiology proxy"),
                    "gate": clean_det.get("gate", 0.50),
                    "score": clean_det.get("score"),
                    "verdict": clean_det.get("verdict"),
                    "coherence": clean_det.get("coherence"),
                    "plv": clean_det.get("plv"),
                    "snr_db": clean_det.get("snr_db"),
                }
                if simulate_fake:
                    self._data["act2_sim_fake"] = entry
                elif mode == "uploaded_clip":
                    self._data["act2_uploaded"] = entry
                else:
                    self._data["act2_real"] = entry
        elif mode in ("live_attack", "uploaded_attack"):
            if (
                clean_det
                and right_det
                and clean_det.get("status") == "ready"
                and right_det.get("status") == "ready"
            ):
                cfg = attack_cfg or {}
                self._data["act3"] = {
                    "scoring_mode": clean_det.get("scoring_mode", "proxy"),
                    "model": clean_det.get("model", "Live physiology proxy"),
                    "gate": clean_det.get("gate", 0.50),
                    "variant": cfg.get("variant"),
                    "amplitude": cfg.get("amplitude"),
                    "modulation_mode": cfg.get("modulation_mode", "additive"),
                    "target_bpm": cfg.get("target_bpm"),
                    "left_score": clean_det.get("score"),
                    "left_verdict": clean_det.get("verdict"),
                    "right_score": right_det.get("score"),
                    "right_verdict": right_det.get("verdict"),
                    "right_bpm": right_bpm,
                    "psnr_db": psnr_db,
                    "bypassed": bypassed,
                }
        elif mode in ("live_stress", "uploaded_stress") and stress_cfg is not None:
            if stress_cfg.get("encode_status") not in ("encoding", "error", "cancelled") and (
                right_bpm is not None or (right_det and right_det.get("status") == "ready")
            ):
                snr_drop = (
                    round(clean_snr - right_snr, 2)
                    if (clean_snr is not None and right_snr is not None)
                    else None
                )
                row = {
                    "scoring_mode": clean_det.get("scoring_mode", "proxy") if clean_det else "proxy",
                    "gate": clean_det.get("gate", 0.50) if clean_det else 0.50,
                    "preset": stress_cfg["preset"],
                    "kbps": stress_cfg["kbps"],
                    "label": stress_cfg["label"],
                    "codec": stress_cfg.get("codec", "jpeg"),
                    "codec_label": stress_cfg.get("codec_label", "Fast JPEG Sim"),
                    "pixel_format": stress_cfg.get("pixel_format"),
                    "target_bitrate_kbps": stress_cfg.get("target_bitrate_kbps"),
                    "file_bitrate_kbps": stress_cfg.get("file_bitrate_kbps"),
                    "encoded_size_bytes": stress_cfg.get("encoded_size_bytes"),
                    "encoded_duration_sec": stress_cfg.get("encoded_duration_sec"),
                    "encode_status": stress_cfg.get("encode_status", "not_required"),
                    "clean_bpm": clean_bpm,
                    "stressed_bpm": right_bpm,
                    "clean_snr_db": clean_snr,
                    "stressed_snr_db": right_snr,
                    "snr_drop_db": snr_drop,
                    "clean_score": (
                        clean_det.get("score")
                        if clean_det and clean_det.get("status") == "ready"
                        else None
                    ),
                    "stressed_score": (
                        right_det.get("score")
                        if right_det and right_det.get("status") == "ready"
                        else None
                    ),
                    "stressed_verdict": (
                        right_det.get("verdict")
                        if right_det and right_det.get("status") == "ready"
                        else None
                    ),
                    "psnr_db": stress_psnr_db,
                    "window_sec": stress_cfg["window_sec"],
                    "input_mode": stress_cfg["input_mode"],
                }
                input_key = "injected" if stress_cfg["input_mode"] == "injected" else "raw"
                by_input = self._data.setdefault(
                    "act4_sweep_by_input", {"raw": {}, "injected": {}}
                )
                by_input.setdefault(input_key, {})[stress_cfg["preset"]] = row
                existing = self._data["act4_sweep"].get(stress_cfg["preset"])
                if input_key == "raw" or not existing or existing.get("input_mode") != "raw":
                    self._data["act4_sweep"][stress_cfg["preset"]] = row

        return self.snapshot()

    def build_report(
        self,
        *,
        method: str,
        pulse_window_sec: float,
        attack_config: dict[str, Any],
        stress_config: dict[str, Any],
        published_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the JSON-exportable session report payload."""
        return {
            "exported_at_unix": round(time.time(), 1),
            "method": method,
            "pulse_window_sec": pulse_window_sec,
            "attack_config": attack_config,
            "stress_config": stress_config,
            "session_log": self.snapshot(),
            "published_metrics": published_metrics,
        }
