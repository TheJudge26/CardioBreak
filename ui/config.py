"""Paths and runtime settings for the CardioBreak presenter console."""

from __future__ import annotations

import os
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UI_DIR.parent
STATIC_DIR = UI_DIR / "static"

DEFAULT_ASSETS_DIR = PROJECT_ROOT / "demo_assets"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
DEFAULT_DETECTOR_WEIGHTS_PATH = PROJECT_ROOT / "models" / "dfd_detector.json"
DEFAULT_MANIFEST_NAME = "manifest.json"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return Path(raw).expanduser().resolve()


HOST = os.environ.get("CARDIOBREAK_HOST", "127.0.0.1")
PORT = _env_int("CARDIOBREAK_PORT", 8000)
CAMERA_INDEX = _env_int("CARDIOBREAK_CAMERA", 0)
ASSETS_DIR = _env_path("CARDIOBREAK_ASSETS", DEFAULT_ASSETS_DIR)
MODEL_PATH = _env_path("CARDIOBREAK_MODEL", DEFAULT_MODEL_PATH)
DETECTOR_WEIGHTS_PATH = _env_path("CARDIOBREAK_DETECTOR_WEIGHTS", DEFAULT_DETECTOR_WEIGHTS_PATH)

PREVIEW_WIDTH = _env_int("CARDIOBREAK_WIDTH", 960)
PREVIEW_HEIGHT = _env_int("CARDIOBREAK_HEIGHT", 540)
PREVIEW_FPS = max(8, min(_env_int("CARDIOBREAK_FPS", 24), 60))
JPEG_QUALITY = max(50, min(_env_int("CARDIOBREAK_JPEG_QUALITY", 82), 95))

DISPLAY_HOST = "localhost" if HOST in ("127.0.0.1", "0.0.0.0") else HOST
APP_URL = f"http://{DISPLAY_HOST}:{PORT}"


def data_root_candidates() -> list[Path]:
    """Return likely locations for the Google Drive experiment bundle."""
    candidates: list[Path] = []
    for env_name in ("CARDIOBREAK_DATA", "DRIVE_DATA"):
        raw = os.environ.get(env_name)
        if raw and raw.strip():
            candidates.append(Path(raw).expanduser())
    for raw in (
        "G:/My Drive/CardioBreak_Data",
        "G:\\My Drive\\CardioBreak_Data",
        "/mnt/g/My Drive/CardioBreak_Data",
        str(PROJECT_ROOT / "data"),
    ):
        candidates.append(Path(raw))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique
