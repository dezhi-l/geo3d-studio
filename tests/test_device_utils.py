"""Unit tests for 10ms GPU Conv2d smoke self-test & automatic CPU fallback."""
from __future__ import annotations

import torch

from pipeline import device_utils


def test_select_safe_device_auto_passes() -> None:
    dev, info = device_utils.select_safe_device("auto", verbose=False)
    assert dev.type in ("cuda", "mps", "cpu")
    assert info["device"] == dev.type
    assert info["smoke_passed"] is True
    assert info["smoke_ms"] >= 0.0
    assert info["fallback_reason"] == ""


def test_select_safe_device_forced_cpu() -> None:
    dev, info = device_utils.select_safe_device("cpu", verbose=False)
    assert dev.type == "cpu"
    assert info["gpu_name"] == "none"
    assert info["smoke_passed"] is True
    assert info["fallback_reason"] == ""


def test_select_safe_device_falls_back_on_kernel_error(monkeypatch) -> None:
    real_probe = device_utils._probe_conv2d_smoke

    def fake_probe(dev: torch.device) -> float:
        if dev.type != "cpu":
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return real_probe(dev)

    monkeypatch.setattr(device_utils, "_probe_conv2d_smoke", fake_probe)
    dev, info = device_utils.select_safe_device("cuda", verbose=False)
    assert dev.type == "cpu"
    assert info["device"] == "cpu"
    assert info["smoke_passed"] is True
    assert "no kernel image" in info["fallback_reason"]
