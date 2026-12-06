"""Run the CardioBreak presenter console: ``python -m ui``."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CardioBreak presenter console")
    parser.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8000)")
    parser.add_argument("--camera", type=int, default=None, help="Camera device index")
    parser.add_argument("--assets", default=None, help="Demo asset directory")
    parser.add_argument("--model", default=None, help="Face Landmarker .task path")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    if args.host:
        os.environ["CARDIOBREAK_HOST"] = args.host
    if args.port:
        os.environ["CARDIOBREAK_PORT"] = str(args.port)
    if args.camera is not None:
        os.environ["CARDIOBREAK_CAMERA"] = str(args.camera)
    if args.assets:
        os.environ["CARDIOBREAK_ASSETS"] = args.assets
    if args.model:
        os.environ["CARDIOBREAK_MODEL"] = args.model

    # Import config only after the CLI overrides are in the environment; the
    # module reads its settings once at import time.
    from . import config

    try:
        import uvicorn
    except ImportError:
        print(
            "The presenter console needs FastAPI and Uvicorn.\n"
            "Install the project requirements first:\n"
            "  python -m pip install -r requirements.txt\n"
            "or with uv:\n"
            "  uv pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    host = os.environ.get("CARDIOBREAK_HOST", config.HOST)
    port = int(os.environ.get("CARDIOBREAK_PORT", str(config.PORT)))
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"

    print("\n  CardioBreak presenter console")
    print(f"  {url}")
    print("  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        uvicorn.run(
            "ui.app:app",
            host=host,
            port=port,
            log_level="info",
            access_log=False,
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
