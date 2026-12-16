#!/usr/bin/env python3
"""Cross-platform Desktop Launcher (Windows .exe / macOS .app / Linux).

Starts the local FastAPI workbench on an ephemeral localhost port and opens it inside a
native OS window (`pywebview` if installed, else default browser). When running in `--web`
mode on an internal workstation, binds `0.0.0.0:8765` so the entire team can share one GPU.
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.platform_paths import APP_NAME, APP_VERSION, write_sanitized_log


def _find_free_port(start: int = 8765) -> int:
    for p in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=f"{APP_NAME} v{APP_VERSION} Cross-Platform Launcher")
    ap.add_argument("--web", action="store_true", help="Run as LAN multi-user web server on 0.0.0.0:8765")
    ap.add_argument("--port", type=int, default=0, help="Explicit HTTP port")
    ap.add_argument("--gpkg", default=None, help="Initial reviewed GPKG to load in the workbench")
    args = ap.parse_args()

    if args.gpkg:
        import os
        os.environ["CITYDINO_DEFAULT_GPKG"] = str(Path(args.gpkg).resolve())

    host = "0.0.0.0" if args.web else "127.0.0.1"
    port = args.port or (8765 if args.web else _find_free_port(8765))
    write_sanitized_log("app_start", {"mode": "web" if args.web else "desktop", "port": port})

    if args.web:
        print(f"[{APP_NAME} v{APP_VERSION}] LAN Web Server listening at http://{host}:{port}", flush=True)
        uvicorn.run("app.server:app", host=host, port=port, log_level="info")
        return

    # Desktop mode: run uvicorn in background thread and open native window (or browser fallback)
    server = uvicorn.Server(uvicorn.Config("app.server:app", host=host, port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)

    try:
        import webview  # pywebview native OS window (WebView2 on Windows, WKWebView on macOS)
        webview.create_window(f"{APP_NAME} v{APP_VERSION}", url, width=1440, height=900, min_size=(1024, 680))
        webview.start()
        server.should_exit = True
    except ImportError:
        print(f"[{APP_NAME} v{APP_VERSION}] Opening workbench at {url} (install `pywebview` for native OS frame)", flush=True)
        webbrowser.open(url)
        try:
            th.join()
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    main()
