"""Decoupled Model Weight Manager for CityDino3D (Solution A).

Keeps heavy `.pt` checkpoints outside the app installer so weights can be updated silently
without reinstalling the `.exe`/`.dmg`:
  - Checks user data dir (`%LOCALAPPDATA%/CityDino3D/models` on Win, `~/Library/Application Support/CityDino3D/models` on Mac);
  - Falls back to local dev `weights/` if present;
  - Downloads missing or updated weights atomically from GitHub Releases (or custom gateway URL)
    with optional SHA256 verification.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import requests

from app.platform_paths import get_user_data_dir, write_sanitized_log

REPO_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DEFAULT_RELEASE_BASE = os.environ.get(
    "CITYDINO_MODEL_BASE_URL",
    "https://github.com/dezhi-l/geo3d-studio/releases/latest/download",
).rstrip("/")

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "ezsp_partition_dales.ckpt": {
        "display_name": "Stage 1A: EZ-SP 超点划分模型 (官方 DALES 3D 稀疏 CNN)",
        "required": True,
        "expected_mb": 0.9,
    },
    "ezsp_dales_joint_city_0825.pt": {
        "display_name": "Stage 1B: EZ-SP 点云语义分割模型 (DALES + City/0825-1 联合微调)",
        "required": True,
        "expected_mb": 2.1,
    },
    "v81_slim_kippi_joint.pt": {
        "display_name": "Stage 2: v8.1 Slim-KIPPI 0.10m 双场主干 (PyTorch, City + 0825-1)",
        "required": True,
        "expected_mb": 79.5,
    },
    "v81_slim_kippi_joint.onnx": {
        "display_name": "Stage 2 (ONNX): v8.1 跨显卡通用推理模型 (DirectML/CUDA/CoreML)",
        "required": False,
        "expected_mb": 83.2,
    },
}


def get_models_dir() -> Path:
    d = get_user_data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_model_path(filename: str) -> Path | None:
    """Return existing local path for `filename` (user models dir first, then repo weights/)."""
    user_p = get_models_dir() / filename
    if user_p.exists() and user_p.stat().st_size > 1024:
        return user_p
    repo_p = REPO_WEIGHTS_DIR / filename
    if repo_p.exists() and repo_p.stat().st_size > 1024:
        return repo_p
    return None


def list_models_status() -> list[dict[str, Any]]:
    out = []
    for fname, meta in MODEL_REGISTRY.items():
        p = resolve_model_path(fname)
        out.append({
            "filename": fname,
            "display_name": meta["display_name"],
            "required": meta["required"],
            "expected_mb": meta["expected_mb"],
            "ready": p is not None,
            "path": str(p) if p else "",
            "size_mb": round(p.stat().st_size / 1e6, 2) if p else 0.0,
        })
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model_weight(
    filename: str,
    base_url: str | None = None,
    expected_sha256: str | None = None,
    timeout_s: float = 120.0,
) -> Path:
    """Atomically download a model checkpoint into user models dir with optional SHA256 check."""
    if filename not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model weight: {filename}")
    url = f"{(base_url or DEFAULT_RELEASE_BASE).rstrip('/')}/{filename}"
    dst = get_models_dir() / filename
    tmp = dst.with_suffix(".pt.tmp")

    with requests.get(url, stream=True, timeout=timeout_s) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)

    if expected_sha256:
        actual = sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {actual}")

    os.replace(tmp, dst)
    write_sanitized_log("model_downloaded", {"filename": filename, "size_mb": round(dst.stat().st_size / 1e6, 2)})
    return dst
