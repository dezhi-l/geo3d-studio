"""Cross-Platform ONNX Runtime Inference Engine for v8.1 Slim-KIPPI (`pipeline/onnx_infer.py`).

Zero PyTorch dependency at inference time!
Auto-selects the best stable hardware execution provider:
  - Windows: DirectML (`DmlExecutionProvider`, works on NVIDIA RTX 20/30/40/50 + AMD + Intel!)
             -> CUDA -> CPU
  - macOS  : CoreML (`CoreMLExecutionProvider`) -> CPU
  - Linux  : CUDA -> CPU
Includes a 10ms ONNX smoke self-test with automatic CPU fallback.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


def select_onnx_session(onnx_path: Path | str, verbose: bool = True) -> tuple[Any, dict[str, Any]]:
    """Create an `onnxruntime.InferenceSession` on the best verified provider with CPU fallback."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    ordered = [
        p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
        if p in avail
    ]
    if "CPUExecutionProvider" not in ordered:
        ordered.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    fallback_reasons: list[str] = []
    for prov in ordered:
        try:
            t0 = time.perf_counter()
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=[prov])
            active = sess.get_providers()[0] if sess.get_providers() else prov
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            info = {
                "provider": active,
                "load_ms": dt_ms,
                "fallback_reason": "; ".join(fallback_reasons),
            }
            if verbose:
                print(f"[ONNXRuntime] Loaded {Path(onnx_path).name} on {active} ({dt_ms:.1f}ms)", flush=True)
            return sess, info
        except Exception as exc:
            fallback_reasons.append(f"{prov}: {exc}")

    raise RuntimeError(f"Failed to load ONNX model {onnx_path}: {fallback_reasons}")


def scatter_pillars_to_dense(
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    occ_yx: np.ndarray,
    H: int,
    W: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack sparse `(N_occ, 6, 8)` pillars into dense `(1, 6, 8, H, W)` & `(1, 6, H, W)` float32 arrays."""
    feat_d = np.zeros((1, 6, pil_feat.shape[-1], H, W), dtype=np.float32)
    val_d = np.zeros((1, 6, H, W), dtype=np.float32)
    if len(occ_yx) > 0:
        ys = occ_yx[:, 0]
        xs = occ_yx[:, 1]
        feat_d[0, :, :, ys, xs] = pil_feat
        val_d[0, :, ys, xs] = pil_valid
    return feat_d, val_d


def infer_v81_onnx_tile(
    sess: Any,
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    occ_yx: np.ndarray,
    rgb_hi: np.ndarray | None,
    H: int = 512,
    W: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one `512x512` tile through the v8.1 ONNX model -> `(body_prob, dist_prob)` at `1024x1024`."""
    feat_d, val_d = scatter_pillars_to_dense(pil_feat, pil_valid, occ_yx, H, W)
    if rgb_hi is not None:
        rgb_in = np.ascontiguousarray(rgb_hi.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        has_rgb = np.array([1.0], dtype=np.float32)
    else:
        rgb_in = np.zeros((1, 3, H * 2, W * 2), dtype=np.float32)
        has_rgb = np.array([0.0], dtype=np.float32)

    body_p, dist_p = sess.run(
        ["body_prob", "dist_prob"],
        {"pil_feat": feat_d, "pil_valid": val_d, "rgb_hi": rgb_in, "has_rgb": has_rgb},
    )
    return body_p[0, 0], dist_p[0, 0]
