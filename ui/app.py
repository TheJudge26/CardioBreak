"""FastAPI application for the CardioBreak live forensic lab console."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import mimetypes
from typing import Any, Literal

# Ensure .js ES modules always serve with valid MIME type on Windows systems.
mimetypes.add_type("text/javascript", ".js")

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, config
from .capture import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, PreviewWorker, UploadValidationError
from .manifest import DemoManifest


class SourceRequest(BaseModel):
    mode: Literal[
        "idle",
        "camera",
        "live_attack",
        "live_stress",
        "fake",
        "real",
        "compare",
        "uploaded_clip",
        "uploaded_attack",
        "uploaded_stress",
    ]
    pair_id: str | None = None
    variant: Literal["a", "b", "c", "d"] | None = None
    camera_source: Literal["browser", "opencv"] | None = None


class MethodRequest(BaseModel):
    method: Literal["pos", "chrom", "green"]


class PauseRequest(BaseModel):
    paused: bool


class ActRequest(BaseModel):
    act: int


class DetectorConfigRequest(BaseModel):
    simulate_deepfake: bool | None = None
    scoring_mode: Literal["proxy", "trained_dfd"] | None = None


class AttackConfigRequest(BaseModel):
    variant: Literal["a", "b", "c", "d"] | None = None
    target_bpm: float | None = Field(default=None, ge=42.0, le=180.0)
    amplitude: float | None = Field(default=None, ge=0.0, le=10.0)
    visual_boost: float | None = Field(default=None, ge=1.0, le=20.0)
    left_mode: Literal["simulated_fake", "original"] | None = None
    view_mode: Literal["split", "delta", "boost"] | None = None
    modulation_mode: Literal["additive", "multiplicative"] | None = None


class StressConfigRequest(BaseModel):
    preset: Literal["clean", "2000k", "1000k", "500k", "250k"] | None = None
    input_mode: Literal["raw", "injected"] | None = None
    window_sec: Literal[6, 10, 15, 6.0, 10.0, 15.0] | None = None
    codec: Literal["jpeg", "h264"] | None = None


class PulseWindowRequest(BaseModel):
    window_sec: Literal[6, 10, 15, 6.0, 10.0, 15.0]


def _no_store(payload: Any) -> JSONResponse:
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def create_app(
    manifest: DemoManifest | None = None,
    worker: PreviewWorker | None = None,
) -> FastAPI:
    demo_manifest = manifest or DemoManifest.load()
    preview = worker or PreviewWorker(demo_manifest)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        preview.start()
        try:
            yield
        finally:
            preview.stop()

    app = FastAPI(
        title="CardioBreak Live Forensic Lab",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.manifest = demo_manifest
    app.state.worker = preview
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(
            config.STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/manifest")
    def api_manifest() -> JSONResponse:
        return _no_store({
            "manifest": demo_manifest.public(),
            "app": {
                "version": __version__,
                "camera_index": preview.camera_index,
                "width": preview.width,
                "height": preview.height,
                "fps": preview.target_fps,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
            },
        })

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        return _no_store(preview.state())

    @app.get("/api/health")
    def api_health() -> JSONResponse:
        return _no_store({"ok": True, "version": __version__})

    @app.post("/api/source")
    def api_source(body: SourceRequest) -> JSONResponse:
        if body.mode == "idle":
            return _no_store(preview.set_source(None))
        if body.mode in ("uploaded_clip", "uploaded_attack", "uploaded_stress"):
            act = 4 if body.mode == "uploaded_stress" else (3 if body.mode == "uploaded_attack" else 1)
            uploaded_spec = preview.uploaded_clip_spec(act)
            if uploaded_spec is None:
                raise HTTPException(status_code=409, detail="No uploaded video clip is active.")
            return _no_store(preview.set_source(uploaded_spec))
        spec = demo_manifest.resolve(body.pair_id, body.mode, body.variant)
        if spec is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "That preview is not available. Run `python -m ui.prepare_demo` "
                    "to copy the demo clips into demo_assets/."
                ),
            )
        if body.camera_source is not None:
            spec["camera_source"] = body.camera_source
        return _no_store(preview.set_source(spec))

    @app.post("/api/camera/stop")
    def api_camera_stop() -> JSONResponse:
        return _no_store(preview.stop_camera())

    @app.post("/api/detector-config")
    def api_detector_config(body: DetectorConfigRequest) -> JSONResponse:
        try:
            return _no_store(preview.set_detector_config(
                simulate_deepfake=body.simulate_deepfake,
                scoring_mode=body.scoring_mode,
            ))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/attack-config")
    def api_attack_config(body: AttackConfigRequest) -> JSONResponse:
        try:
            state = preview.set_attack_config(
                variant=body.variant,
                target_bpm=body.target_bpm,
                amplitude=body.amplitude,
                visual_boost=body.visual_boost,
                left_mode=body.left_mode,
                view_mode=body.view_mode,
                modulation_mode=body.modulation_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _no_store(state)

    @app.post("/api/stress-config")
    def api_stress_config(body: StressConfigRequest) -> JSONResponse:
        try:
            state = preview.set_stress_config(
                preset=body.preset,
                input_mode=body.input_mode,
                window_sec=float(body.window_sec) if body.window_sec is not None else None,
                codec=body.codec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _no_store(state)

    @app.get("/api/session-report")
    def api_session_report() -> JSONResponse:
        return _no_store(preview.session_report())

    @app.post("/api/session-log/clear")
    def api_session_log_clear() -> JSONResponse:
        return _no_store(preview.clear_session_log())

    @app.post("/api/upload")
    async def api_upload(
        request: Request,
        filename: str = Query(..., min_length=1, max_length=255),
        act: int | None = Query(default=None, ge=1, le=4),
    ) -> JSONResponse:
        try:
            clean_name, suffix = preview.validate_upload_filename(filename)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        content_len = request.headers.get("content-length")
        if content_len is not None:
            try:
                if int(content_len) > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded video exceeds {MAX_UPLOAD_MB} MB limit.",
                    )
            except ValueError:
                pass

        dest = preview.allocate_upload_path(suffix)
        total_bytes = 0
        try:
            with dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded video exceeds {MAX_UPLOAD_MB} MB limit.",
                        )
                    fh.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            state = await asyncio.to_thread(
                preview.activate_upload_file, dest, clean_name, act=act
            )
        except UploadValidationError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        return _no_store(state)

    @app.post("/api/upload/clear")
    def api_upload_clear() -> JSONResponse:
        return _no_store(preview.clear_uploaded_video())

    @app.post("/api/act")
    def api_act(body: ActRequest) -> JSONResponse:
        return _no_store(preview.set_act(body.act))

    @app.post("/api/method")
    def api_method(body: MethodRequest) -> JSONResponse:
        return _no_store(preview.set_method(body.method))

    @app.post("/api/pulse-window")
    def api_pulse_window(body: PulseWindowRequest) -> JSONResponse:
        try:
            state = preview.set_pulse_window(float(body.window_sec))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _no_store(state)

    @app.post("/api/pause")
    def api_pause(body: PauseRequest) -> JSONResponse:
        return _no_store(preview.set_paused(body.paused))

    @app.post("/api/restart")
    def api_restart() -> JSONResponse:
        state = preview.restart()
        return _no_store({"ok": True, "state": state})

    @app.get("/api/figures/{figure_id}")
    def api_figure(figure_id: str) -> FileResponse:
        figure = next(
            (item for item in demo_manifest.data.get("figures", []) if item.get("id") == figure_id),
            None,
        )
        if figure is None or not figure.get("exists"):
            raise HTTPException(status_code=404, detail="Figure not available")
        return FileResponse(
            figure["abs_path"],
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/camera")
    async def ws_camera(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                jpeg_bytes = await websocket.receive_bytes()
                if not jpeg_bytes:
                    continue
                try:
                    state = await asyncio.to_thread(preview.ingest_browser_frame, jpeg_bytes)
                except ValueError as exc:
                    await websocket.send_json({"error": str(exc), "status": "error"})
                    continue
                await websocket.send_json(state)
        except WebSocketDisconnect:
            return

    @app.get("/stream.mjpg")
    def stream() -> StreamingResponse:
        def generate():
            last_seq = -1
            idle_ticks = 0
            jpeg: bytes | None = None
            try:
                while not preview.is_shutting_down():
                    jpeg, state, seq = preview.snapshot()
                    if seq != last_seq:
                        last_seq = seq
                        idle_ticks = 0
                        if jpeg is None:
                            jpeg = preview.blank_jpeg()
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                    else:
                        idle_ticks += 1
                        if jpeg is None and idle_ticks == 30:
                            jpeg = preview.blank_jpeg()
                            yield (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                                + jpeg
                                + b"\r\n"
                            )
                    if preview.wait_tick(0.03):
                        break
            except GeneratorExit:
                return

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    return app


app = create_app()
