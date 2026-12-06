"""Local video upload validation, temporary storage, and metadata probing."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any
import uuid

import cv2
import numpy as np

from .live_analysis import STRESS_PRESETS

ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB (covers lossless FFV1 .mkv samples)
MAX_UPLOAD_MB = MAX_UPLOAD_BYTES // (1024 * 1024)


class UploadValidationError(ValueError):
    """Typed upload validation failure with HTTP status mapping."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def validate_upload_filename(filename: str) -> tuple[str, str]:
    """Validate upload filename extension and return ``(clean_name, lowercase_suffix)``."""
    clean_name = Path(filename or "").name.strip()
    suffix = Path(clean_name).suffix.lower()
    if not clean_name or suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise UploadValidationError(
            415,
            f"Unsupported video format '{suffix or 'unknown'}'. Use .mp4, .avi, .mkv, or .mov.",
        )
    return clean_name, suffix


def probe_video_metadata(path: Path, clean_name: str) -> dict[str, Any]:
    """Verify OpenCV can decode at least one frame and extract duration/fps metadata."""
    cap = cv2.VideoCapture(str(path))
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
            path.unlink(missing_ok=True)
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
    return {
        "path": str(path),
        "name": clean_name,
        "duration_sec": round(duration_sec, 1),
        "fps": round(fps, 1),
        "short_warning": short_warning,
    }


def build_uploaded_spec(
    uploaded: dict[str, Any],
    act: int,
    *,
    variant: str,
    stress_preset: str,
) -> dict[str, Any]:
    """Build a source descriptor for an active uploaded clip in Acts 1-4."""
    if act == 4:
        mode = "uploaded_stress"
        detail = f"Uploaded clip · M4 compression stress ({STRESS_PRESETS[stress_preset]['label']})"
    elif act == 3:
        mode = "uploaded_attack"
        detail = f"Uploaded clip · live Variant {variant.upper()} injection"
    else:
        mode = "uploaded_clip"
        detail = f"Uploaded clip · {uploaded['duration_sec']:.1f}s @ {uploaded['fps']:.0f} fps"
    return {
        "mode": mode,
        "title": uploaded["name"],
        "detail": detail,
        "path": uploaded["path"],
        "duration_sec": uploaded["duration_sec"],
        "variant": variant,
    }


class UploadManager:
    """Manages temporary on-disk storage for the currently active uploaded clip."""

    def __init__(self) -> None:
        self.tempdir: tempfile.TemporaryDirectory[str] | None = None
        self.active_clip: dict[str, Any] | None = None

    def allocate_path(self, suffix: str) -> Path:
        """Create a unique file path inside the manager's temporary directory."""
        if self.tempdir is None:
            self.tempdir = tempfile.TemporaryDirectory(prefix="cardiobreak_ui_")
        return Path(self.tempdir.name) / f"{uuid.uuid4().hex}{suffix}"

    def set_active(self, info: dict[str, Any]) -> dict[str, Any] | None:
        """Set the active clip metadata and return the previously active clip (if any)."""
        old = self.active_clip
        self.active_clip = info
        return old

    def clear_active(self) -> dict[str, Any] | None:
        """Clear the active clip reference and return the prior clip (if any)."""
        old = self.active_clip
        self.active_clip = None
        return old

    def public_info(self) -> dict[str, Any] | None:
        """Return a JSON-safe summary of the active uploaded clip without filesystem paths."""
        if self.active_clip is None:
            return None
        return {
            "name": self.active_clip["name"],
            "duration_sec": self.active_clip["duration_sec"],
            "fps": self.active_clip["fps"],
            "short_warning": self.active_clip.get("short_warning"),
        }

    def cleanup_dir(self) -> None:
        """Clear active clip state and remove the temporary upload directory."""
        self.active_clip = None
        tempdir = self.tempdir
        self.tempdir = None
        if tempdir is not None:
            try:
                tempdir.cleanup()
            except Exception:
                pass

    @staticmethod
    def unlink_clip(clip_info: dict[str, Any] | None) -> None:
        """Best-effort removal of a superseded uploaded file."""
        if clip_info is None:
            return
        try:
            Path(clip_info["path"]).unlink(missing_ok=True)
        except OSError:
            pass
