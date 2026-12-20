"""Safe Compute Device Selection with 10ms Conv2d Smoke Self-Test & Automatic CPU Fallback.

Guards against GPU driver/architecture mismatches (e.g., RTX 50-series Blackwell sm_120 on
older CUDA 12.4 builds, outdated NVIDIA drivers, or broken Metal/MPS states) by running a
tiny Conv2d + SiLU forward pass before committing to an accelerator. If the probe fails or
produces non-finite outputs, seamlessly falls back to CPU and records the diagnostic reason.
"""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _probe_conv2d_smoke(dev: torch.device) -> float:
    """Run a tiny Conv2d + SiLU forward pass on `dev` and return elapsed milliseconds."""
    t0 = time.perf_counter()
    with torch.inference_mode():
        conv = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=True).to(dev)
        x = torch.randn(1, 4, 16, 16, device=dev, dtype=torch.float32)
        y = F.silu(conv(x))
        _sync_device(dev)
        if not bool(torch.isfinite(y).all().item()):
            raise RuntimeError(f"Non-finite Conv2d smoke output on {dev}")
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _describe_device(dev: torch.device) -> tuple[str, float | None]:
    if dev.type == "cuda":
        try:
            name = torch.cuda.get_device_name(dev)
            vram = round(torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3), 1)
            return name, vram
        except Exception:
            return "NVIDIA CUDA", None
    if dev.type == "mps":
        return "Apple Silicon MPS", None
    return "CPU", None


def select_safe_device(
    preferred: str = "auto",
    verbose: bool = True,
) -> tuple[torch.device, dict[str, Any]]:
    """Select the best working PyTorch device (`cuda` -> `mps` -> `cpu`) verified by a Conv2d smoke test.

    Returns `(torch.device, info_dict)` where `info_dict` contains:
      - `device`: selected device string ("cuda" | "mps" | "cpu")
      - `gpu_name`: human-readable accelerator name ("none" on CPU)
      - `vram_gb`: optional VRAM in GB (CUDA only)
      - `smoke_passed`: bool
      - `smoke_ms`: float (Conv2d probe latency in ms)
      - `fallback_reason`: empty string if primary worked, else diagnostic reason for CPU fallback
    """
    pref = (preferred or "auto").strip().lower()
    candidates: list[str] = []
    if pref == "auto":
        if torch.cuda.is_available():
            candidates.append("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            candidates.append("mps")
        candidates.append("cpu")
    elif pref in ("cuda", "mps"):
        candidates = [pref, "cpu"]
    else:
        candidates = ["cpu"]

    fallback_reasons: list[str] = []
    for cand in candidates:
        dev = torch.device(cand)
        if cand == "cpu":
            smoke_ms = _probe_conv2d_smoke(dev)
            reason = "; ".join(fallback_reasons)
            info: dict[str, Any] = {
                "device": "cpu",
                "gpu_name": "none",
                "smoke_passed": True,
                "smoke_ms": smoke_ms,
                "fallback_reason": reason,
            }
            if verbose and reason:
                print(f"[Device Self-Test] GPU probe failed ({reason}) -> safely fell back to CPU ({smoke_ms:.1f}ms)", flush=True)
            return dev, info

        try:
            smoke_ms = _probe_conv2d_smoke(dev)
            gpu_name, vram_gb = _describe_device(dev)
            info = {
                "device": cand,
                "gpu_name": gpu_name,
                "smoke_passed": True,
                "smoke_ms": smoke_ms,
                "fallback_reason": "",
            }
            if vram_gb is not None:
                info["vram_gb"] = vram_gb
            if verbose:
                vram_txt = f", {vram_gb}GB VRAM" if vram_gb is not None else ""
                print(f"[Device Self-Test] Conv2d probe PASSED on {cand} ({gpu_name}{vram_txt}) in {smoke_ms:.1f}ms", flush=True)
            return dev, info
        except Exception as exc:
            fallback_reasons.append(f"{cand}: {exc}")

    return torch.device("cpu"), {
        "device": "cpu",
        "gpu_name": "none",
        "smoke_passed": False,
        "smoke_ms": 0.0,
        "fallback_reason": "; ".join(fallback_reasons),
    }
