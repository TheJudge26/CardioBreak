"""Cancelable H.264 pre-encoding for static Act 4 clips."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import threading
from typing import Any

import cv2


@dataclass
class _EncodeJob:
    source: Path
    bitrate_kbps: int
    directory: tempfile.TemporaryDirectory
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    cleanup_lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    @property
    def output_path(self) -> Path:
        return Path(self.directory.name) / "compressed.mp4"

    def cleanup(self) -> None:
        with self.cleanup_lock:
            self.directory.cleanup()


class H264ClipEncoder:
    """Own one background encode and its temporary files; playback owns decoding.

    Clear the playback capture before ``clear`` so Windows can unlink the MP4.
    Canceled jobs never become the current result, even if they finish late.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: _EncodeJob | None = None
        self._retired: list[_EncodeJob] = []

    def request(self, source: str | Path, bitrate_kbps: int) -> None:
        source_path = Path(source)
        with self._lock:
            if self._job is not None and self._job.source == source_path and self._job.bitrate_kbps == bitrate_kbps:
                return
        self.clear()
        job = _EncodeJob(
            source_path, int(bitrate_kbps),
            tempfile.TemporaryDirectory(prefix="cardiobreak_h264_"),
        )
        job.thread = threading.Thread(target=self._encode, args=(job,), name="cardiobreak-h264", daemon=True)
        with self._lock:
            self._job = job
        job.thread.start()

    @staticmethod
    def _encode(job: _EncodeJob) -> None:
        try:
            # Lazy import keeps the research plotting stack off the live-camera path.
            from forensics_benchmark import reencode_h264_bitrate

            info = reencode_h264_bitrate(
                job.source, job.output_path, bitrate_kbps=job.bitrate_kbps,
                preset="ultrafast", target_height=None, cancel_event=job.cancel,
            )
            if job.cancel.is_set():
                return
            capture = cv2.VideoCapture(str(job.output_path))
            try:
                ok, frame = capture.read()
                if not capture.isOpened() or not ok or frame is None:
                    raise RuntimeError("The H.264 output could not be decoded.")
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = count / fps if fps > 0 and count > 0 else None
            finally:
                capture.release()
            job.result = {
                "output_path": str(job.output_path),
                "target_bitrate_kbps": job.bitrate_kbps,
                "encoded_size_bytes": info["size_bytes"],
                "encoded_duration_sec": round(duration, 3) if duration is not None else None,
                # Container average, including MP4 overhead; distinct from the target rate.
                "file_bitrate_kbps": round(info["size_bytes"] * 8 / duration / 1000, 2) if duration else None,
            }
        except InterruptedError:
            pass
        except Exception as exc:
            job.error = str(exc)
        finally:
            job.done.set()
            if job.cancel.is_set() or job.error is not None:
                job.cleanup()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            job = self._job
            if job is None:
                return {"encode_status": "not_required", "encode_error": None}
            if not job.done.is_set():
                return {"encode_status": "encoding", "encode_error": None}
            if job.error is not None:
                return {"encode_status": "error", "encode_error": job.error}
            if job.cancel.is_set() or job.result is None:
                return {"encode_status": "cancelled", "encode_error": None}
            return {"encode_status": "ready", "encode_error": None, **job.result}

    def clear(self) -> None:
        with self._lock:
            jobs = self._retired
            self._retired = []
            if self._job is not None:
                jobs.append(self._job)
                self._job = None
            for job in jobs:
                job.cancel.set()
        for job in jobs:
            if job.thread is not None:
                job.thread.join(timeout=5.0)
            if job.done.is_set():
                job.cleanup()
            else:
                # A slow native probe still owns the directory until its finally block.
                with self._lock:
                    self._retired.append(job)
