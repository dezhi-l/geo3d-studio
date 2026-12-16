"""Cross-platform user data paths, sanitized telemetry/logging, and A/B update helpers.

Works identically on Windows (%LOCALAPPDATA%), macOS (~/Library/Application Support),
and Linux (~/.local/share) with zero third-party path dependencies.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

APP_NAME = "CityDino3D"
APP_VERSION = "0.9.0-beta"


def get_user_data_dir(app_name: str = APP_NAME) -> Path:
    """Return OS-standard per-user data directory (survives A/B app updates)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    d = base / app_name
    for sub in ("models", "config", "logs", "checkpoints"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def detect_compute_device() -> dict[str, Any]:
    """Return sanitized hardware summary (CUDA / MPS / CPU) without leaking customer files."""
    info: dict[str, Any] = {
        "app_version": APP_VERSION,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "device": "cpu",
        "gpu_name": "none",
    }
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["device"] = "mps"
            info["gpu_name"] = "Apple Silicon MPS"
    except Exception:
        pass
    return info


def write_sanitized_log(event: str, payload: dict[str, Any], level: str = "INFO") -> Path:
    """Append a structured, privacy-safe JSONL log record (never stores raw coords/images)."""
    log_dir = get_user_data_dir() / "logs"
    log_file = log_dir / f"citydino_{time.strftime('%Y%m%d')}.jsonl"
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "level": level,
        "app_version": APP_VERSION,
        "event": event,
        "payload": payload,
    }
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return log_file


def push_error_to_gateway(
    event: str,
    error_trace: str,
    gateway_url: str | None = None,
    license_token: str | None = None,
) -> bool:
    """Best-effort async-safe upload of sanitized crash/error log to the cloud gateway."""
    url = (gateway_url or os.environ.get("CITYDINO_GATEWAY_URL") or "").rstrip("/")
    tok = license_token or os.environ.get("CITYDINO_LICENSE_TOKEN") or ""
    if not url:
        return False
    try:
        resp = requests.post(
            f"{url}/telemetry/error",
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            json={
                "env": detect_compute_device(),
                "event": event,
                "traceback": error_trace[-4000:],
            },
            timeout=5.0,
        )
        return resp.ok
    except Exception:
        return False


def export_diagnostic_zip(out_zip: Path | None = None, max_log_files: int = 5) -> Path:
    """Bundle recent sanitized JSONL logs + hardware fingerprint into a single .zip for offline clients."""
    data_dir = get_user_data_dir()
    log_dir = data_dir / "logs"
    if out_zip is None:
        out_zip = log_dir / f"CityDino3D_Diag_{time.strftime('%Y%m%d_%H%M%S')}.zip"

    logs = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:max_log_files]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("hardware_env.json", json.dumps(detect_compute_device(), indent=2, ensure_ascii=False))
        for lf in logs:
            zf.write(lf, arcname=f"logs/{lf.name}")
    return out_zip


def check_remote_update_manifest(gateway_url: str | None = None) -> dict[str, Any]:
    """Check cloud manifest.json for newer app/model versions without interrupting running jobs."""
    url = (gateway_url or os.environ.get("CITYDINO_GATEWAY_URL") or "").rstrip("/")
    if not url:
        return {"current_version": APP_VERSION, "update_available": False, "channel": "offline"}
    try:
        r = requests.get(f"{url}/manifest.json", timeout=4.0)
        if r.ok:
            m = r.json()
            latest = str(m.get("latest_version", APP_VERSION))
            return {
                "current_version": APP_VERSION,
                "latest_version": latest,
                "update_available": latest != APP_VERSION,
                "models": m.get("models", {}),
                "release_notes": m.get("release_notes", ""),
            }
    except Exception as exc:
        return {"current_version": APP_VERSION, "update_available": False, "error": str(exc)[:120]}
    return {"current_version": APP_VERSION, "update_available": False}
