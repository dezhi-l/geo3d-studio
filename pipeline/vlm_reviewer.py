"""Direct Per-Building VLM (OpenAI-Compatible Vision API) QC & Facade Floor-Height Pipeline.

Hands 100% of building quality control AND floor-count estimation directly to a multimodal LLM:
  - When a textured 3D OBJ cache is provided (default for City), renders a pure-RGB 2-panel image:
      [1. DOM Top-Down + Target Red Polygon (+ Cyan Neighbors)] | [2. Dual-Side Best OBJ Facade]
    (NO HAG pseudocolor image to confuse the VLM!)
  - When no OBJ mesh is available, sends a clean pure-RGB DOM 2-panel image:
      [1. RGB DOM Context] | [2. RGB DOM + Target Red Polygon (+ Cyan Neighbors)]
  - Backend retains exact LiDAR elevation stats (`z_ground`, `z_eave`, `z_ridge`, `height_m`,
    `ridge_height_m`) and computes exact `floor_height_m = height_m / floors` automatically.

Supports any OpenAI-compatible Chat Completions Vision endpoint with multi-threaded concurrency,
automatic retry, and JSONL checkpoint resume.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from pipeline.obj_facade_renderer import ObjTileCache, render_building_facade_from_obj
from pipeline.qc_and_height import Pillar2DFields


FACADE_SYSTEM_PROMPT = """你是一名资深实景三维与大比例尺（1:500）测绘建筑质检专家。
你会收到同一栋目标建筑的**纯 RGB 双视图**（左为俯视 DOM，右为从 3D OBJ 模型渲染的端正立面图）：
- 左图：DOM 正射影像 + 目标建筑轮廓（红线）与邻近建筑轮廓（青线）
- 右图：目标建筑主外墙正交立面图（下为地面、上为屋檐，直接看窗户排数、阳台、底商与屋顶）

请独立完成**全量质量校验**与**层数判读**，严格只输出以下 JSON（不要输出除 JSON 以外的任何文字）：
{
  "is_building": true或false（是否为真实建筑物；树冠/鱼塘/裸地/道路/停车场/车/纯阴影填false）,
  "building_type": "residential"|"rural_house"|"commercial"|"factory"|"shed"|"non_building",
  "geometry_qc": "OK"|"ANGLE_BAD"|"UNDER_SEG"|"OVER_SEG"|"MERGED"|"SPLIT_ERR",
  "qc_action": "PASS"|"MANUAL_FIX"|"REJECT"（轮廓准确且为真建筑填PASS；真建筑但存在角度畸变/欠切/过扩/粘连需修图填MANUAL_FIX；非建筑误检填REJECT）,
  "ground_attached": true或false（底层是否紧贴山坡/高坎/台地或严重遮挡导致底部不可见）,
  "floors": 整数（直接数右图立面窗户排数/建筑层数；非建筑填0，建筑至少填1）,
  "confidence": 0到1之间的小数,
  "reason": "不超过28字的简明中文核验依据（注明窗户排数及轮廓校验结论）"
}
"""

DOM_ONLY_SYSTEM_PROMPT = """你是一名资深实景三维与大比例尺（1:500）测绘建筑质检专家。
你会收到同一栋目标建筑的**纯 RGB 双视图**（左图：RGB 正射影像；右图：RGB 叠目标建筑红框与邻近建筑青框），文本同时提供点云测得的总檐口高 HAG 数值。
注意：若点云檐口高 >= 3.0m 且红框对应规则屋顶，灰水泥平屋顶也是真实建筑，不要误判为地面或停车场。

请独立完成**全量质量校验**与**层数判读**，严格只输出以下 JSON（不要输出除 JSON 以外的任何文字）：
{
  "is_building": true或false,
  "building_type": "residential"|"rural_house"|"commercial"|"factory"|"shed"|"non_building",
  "geometry_qc": "OK"|"ANGLE_BAD"|"UNDER_SEG"|"OVER_SEG"|"MERGED"|"SPLIT_ERR",
  "qc_action": "PASS"|"MANUAL_FIX"|"REJECT",
  "ground_attached": true或false,
  "floors": 整数（非建筑填0，建筑结合屋顶形态、周边参照与点云总高合理判断层数，至少填1）,
  "confidence": 0到1之间的小数,
  "reason": "不超过28字的简明中文核验依据"
}
"""


DOM_HAG_COLORBAR_SYSTEM_PROMPT = """你是一名资深 1:500 测绘与遥感三维质检专家。
你会收到同一目标的 **俯视三联图**：
- 左图：RGB 正射影像（DOM 俯视图）
- 中图：RGB 叠目标多边形（红色粗线）与邻近建筑（青色细线）
- 右图：点云相对地面高度 HAG 高程伪彩图（右侧附带精确米级色带刻度条：黑紫=0m地面，蓝=3~6m，绿=8~12m，黄橙=15~20m，深红=25m+；白色虚线为目标轮廓）

请严格结合 **DOM 纹理 + HAG 色带高度分布** 完成质检判断，只输出严格 JSON（不要多余文字）：
{
  "is_building": true或false（树冠/灌木/路面/停车场/鱼塘填false；若HAG呈规整高亮平顶/坡顶高台，即使是灰水泥屋顶也是真建筑填true）,
  "building_type": "residential"|"rural_house"|"commercial"|"factory"|"shed"|"non_building",
  "geometry_qc": "OK"|"ANGLE_BAD"|"UNDER_SEG"|"OVER_SEG"|"MERGED"|"SPLIT_ERR",
  "qc_action": "PASS"|"MANUAL_FIX"|"REJECT"（轮廓准确且为真建筑填PASS；真建筑但存在角度畸变/欠切/过扩/粘连需修图填MANUAL_FIX；非建筑误检填REJECT）,
  "ground_attached": true或false（底层是否紧贴山坡/高坎/台地或严重遮挡）,
  "floors": 整数（非建筑填0；大跨度工业厂房通常1层；其余结合屋顶形态与HAG高度合理估算，建筑至少填1）,
  "confidence": 0到1之间的小数,
  "reason": "不超过28字的简明中文核验依据"
}
"""


@dataclass
class VLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0
    max_retries: int = 3
    temperature: float = 0.0
    max_tokens: int = 256
    workers: int = 10
    jpeg_quality: int = 88
    use_hag_colorbar: bool = False

    @classmethod
    def from_env(
        cls,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        workers: int = 10,
    ) -> "VLMConfig":
        url = (
            base_url
            or os.environ.get("VLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        key = (
            api_key
            or os.environ.get("VLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or ""
        )
        mdl = (
            model
            or os.environ.get("VLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "qwen3-vl-plus"
        )
        return cls(base_url=url, api_key=key, model=mdl, workers=workers)


def compute_basic_lidar_stats(poly: Polygon, fields: Pillar2DFields) -> dict[str, Any]:
    """Extract pure physical LiDAR height & absolute elevation stats (zero heuristic QC rules)."""
    minx, miny, maxx, maxy = poly.bounds
    pad_m = 1.0
    c0 = max(0, int(math.floor((minx - pad_m - fields.x0) / fields.res_m)))
    c1 = min(fields.W, int(math.ceil((maxx + pad_m - fields.x0) / fields.res_m)))
    r0 = max(0, int(math.floor((miny - pad_m - fields.y0) / fields.res_m)))
    r1 = min(fields.H, int(math.ceil((maxy + pad_m - fields.y0) / fields.res_m)))
    lh, lw = r1 - r0, c1 - c0
    if lh < 2 or lw < 2:
        return dict(
            area_m2=round(poly.area, 2), occ_ratio=0.0, height_m=np.nan, ridge_height_m=np.nan,
            z_ground=np.nan, z_eave=np.nan, z_ridge=np.nan, mean_p_veg=0.0,
        )

    pts = np.asarray(poly.exterior.coords, dtype=np.float64)
    px = np.round((pts[:, 0] - fields.x0) / fields.res_m).astype(np.int32) - c0
    py = np.round((pts[:, 1] - fields.y0) / fields.res_m).astype(np.int32) - r0
    mask = np.zeros((lh, lw), dtype=np.uint8)
    cv2.fillPoly(mask, [np.stack([px, py], axis=1)], 1)
    for interior in poly.interiors:
        hpts = np.asarray(interior.coords, dtype=np.float64)
        hx = np.round((hpts[:, 0] - fields.x0) / fields.res_m).astype(np.int32) - c0
        hy = np.round((hpts[:, 1] - fields.y0) / fields.res_m).astype(np.int32) - r0
        cv2.fillPoly(mask, [np.stack([hx, hy], axis=1)], 0)

    in_mask = mask > 0
    n_in = int(in_mask.sum())
    val_p = fields.valid[r0:r1, c0:c1]
    in_val = in_mask & val_p
    occ_ratio = float(in_val.sum()) / float(max(n_in, 1))
    if int(in_val.sum()) < 3:
        return dict(
            area_m2=round(poly.area, 2), occ_ratio=round(occ_ratio, 3), height_m=np.nan, ridge_height_m=np.nan,
            z_ground=np.nan, z_eave=np.nan, z_ridge=np.nan, mean_p_veg=0.0,
        )

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core = (cv2.erode(mask, k3) > 0) & val_p
    if int(core.sum()) < 5:
        core = in_val

    h_core = fields.hag_top[r0:r1, c0:c1][core]
    pv_core = fields.p_veg[r0:r1, c0:c1][core]
    p25, p35, p50, p92 = [float(x) for x in np.percentile(h_core, [25, 35, 50, 92])]
    is_pitched = 1.5 <= (p92 - p25) <= 6.0
    h_eave = max(0.0, p35 if is_pitched else p50)
    h_ridge = max(h_eave, p92)

    z_gnd = np.nan
    z_eave = np.nan
    z_ridge = np.nan
    if fields.z_ground is not None:
        gr = int(np.clip(round((poly.centroid.y - fields.y0) / fields.z_ground_res), 0, fields.z_ground.shape[0] - 1))
        gc = int(np.clip(round((poly.centroid.x - fields.x0) / fields.z_ground_res), 0, fields.z_ground.shape[1] - 1))
        zv = float(fields.z_ground[gr, gc])
        if np.isfinite(zv):
            z_gnd = round(zv, 2)
            z_eave = round(zv + h_eave, 2)
            z_ridge = round(zv + h_ridge, 2)

    return dict(
        area_m2=round(poly.area, 2),
        occ_ratio=round(occ_ratio, 3),
        height_m=round(h_eave, 2),
        ridge_height_m=round(h_ridge, 2),
        z_ground=z_gnd,
        z_eave=z_eave,
        z_ridge=z_ridge,
        mean_p_veg=round(float(pv_core.mean()), 3),
    )


def render_dom_overlay_pair(
    poly: Polygon,
    neighbor_polys: list[Polygon],
    rgb_su: np.ndarray,
    x0: float,
    y0: float,
    dom_res_m: float = 0.20,
    pad_m: float = 14.0,
    panel_px: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(rgb_raw_panel, rgb_overlay_panel)` upright North-Up RGB crops."""
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny, 12.0) + 2.0 * pad_m
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    half = 0.5 * span
    H_dom, W_dom = rgb_su.shape[:2]
    c0 = max(0, int(round((cx - half - x0) / dom_res_m)))
    c1 = min(W_dom, int(round((cx + half - x0) / dom_res_m)))
    r0 = max(0, int(round((cy - half - y0) / dom_res_m)))
    r1 = min(H_dom, int(round((cy + half - y0) / dom_res_m)))
    if c1 - c0 < 4 or r1 - r0 < 4:
        empty = np.zeros((panel_px, panel_px, 3), dtype=np.uint8)
        return empty, empty.copy()

    crop = np.ascontiguousarray(rgb_su[r0:r1, c0:c1][::-1])  # North-Up RGB
    rgb_panel = cv2.resize(crop, (panel_px, panel_px), interpolation=cv2.INTER_AREA)

    wx0, wx1 = x0 + c0 * dom_res_m, x0 + c1 * dom_res_m
    wy0, wy1 = y0 + r0 * dom_res_m, y0 + r1 * dom_res_m
    dw, dh = max(wx1 - wx0, 1e-6), max(wy1 - wy0, 1e-6)

    def _to_px(p: Polygon) -> np.ndarray:
        cc = np.asarray(p.exterior.coords, dtype=np.float64)
        ux = np.round((cc[:, 0] - wx0) / dw * (panel_px - 1)).astype(np.int32)
        uy = np.round((wy1 - cc[:, 1]) / dh * (panel_px - 1)).astype(np.int32)
        return np.stack([ux, uy], axis=1)

    ov_panel = rgb_panel.copy()
    for nb in neighbor_polys:
        cv2.polylines(ov_panel, [_to_px(nb)], True, (0, 229, 255), 1, cv2.LINE_AA)
    cv2.polylines(ov_panel, [_to_px(poly)], True, (255, 40, 40), 2, cv2.LINE_AA)
    return rgb_panel, ov_panel


def render_vlm_input_bytes(
    poly: Polygon,
    neighbor_polys: list[Polygon],
    rgb_su: np.ndarray,
    fields: Pillar2DFields,
    stats: dict[str, Any],
    dom_res_m: float = 0.20,
    tile_cache: ObjTileCache | None = None,
    neighbor_tree: STRtree | None = None,
    all_polys: list[Polygon] | None = None,
    self_idx: int = -1,
    panel_px: int = 360,
    jpeg_quality: int = 88,
) -> tuple[bytes, bool]:
    """Render pure-RGB VLM input JPEG: `[DOM+Poly | Dual-Side OBJ Facade]` or `[DOM | DOM+Poly]`.

    Returns `(jpeg_bytes, has_facade)`.
    """
    rgb_raw, rgb_ov = render_dom_overlay_pair(
        poly, neighbor_polys, rgb_su, fields.x0, fields.y0, dom_res_m=dom_res_m, panel_px=panel_px
    )
    facade_rgb: np.ndarray | None = None
    if tile_cache is not None and np.isfinite(stats["z_ground"]) and np.isfinite(stats["z_ridge"]):
        facade_rgb = render_building_facade_from_obj(
            poly, float(stats["z_ground"]), float(stats["z_ridge"]), tile_cache,
            neighbor_tree=neighbor_tree, all_polys=all_polys, self_idx=self_idx,
            px_res_m=0.05, dual_side=True,
        )

    sep = np.full((panel_px, 4, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if facade_rgb is not None:
        fh, fw = facade_rgb.shape[:2]
        nw = max(240, min(580, int(round(fw * (panel_px / max(fh, 1))))))
        fac_r = cv2.resize(facade_rgb, (nw, panel_px), interpolation=cv2.INTER_AREA)
        body = np.hstack([rgb_ov, sep, fac_r])
        hdr = np.full((26, body.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(hdr, "1. DOM Top-Down (Red=Target)", (10, 18), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(hdr, "2. OBJ Facade (Count Windows)", (panel_px + 14, 18), font, 0.50, (180, 255, 210), 1, cv2.LINE_AA)
        has_facade = True
    else:
        body = np.hstack([rgb_raw, sep, rgb_ov])
        hdr = np.full((26, body.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(hdr, "1. RGB DOM Context", (10, 18), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(hdr, "2. Target (Red) + Neighbors", (panel_px + 14, 18), font, 0.50, (255, 220, 220), 1, cv2.LINE_AA)
        has_facade = False

    canvas = np.vstack([hdr, body])
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode VLM input JPEG")
    return bytes(buf), has_facade


def render_dom_hag_colorbar_bytes(
    poly: Polygon,
    neighbor_polys: list[Polygon],
    rgb_su: np.ndarray,
    fields: Pillar2DFields,
    dom_res_m: float = 0.20,
    pad_m: float = 16.0,
    panel_px: int = 360,
    jpeg_quality: int = 88,
    vmax_m: float = 25.0,
) -> bytes:
    """Thread-safe pure-OpenCV 3-panel JPEG: `[DOM | DOM+RedPoly | Colorbar HAG (0..25m+)]`."""
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny, 14.0) + 2.0 * pad_m
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    half = 0.5 * span
    H_dom, W_dom = rgb_su.shape[:2]
    c0 = max(0, int(round((cx - half - fields.x0) / dom_res_m)))
    c1 = min(W_dom, int(round((cx + half - fields.x0) / dom_res_m)))
    r0 = max(0, int(round((cy - half - fields.y0) / dom_res_m)))
    r1 = min(H_dom, int(round((cy + half - fields.y0) / dom_res_m)))

    if c1 - c0 < 4 or r1 - r0 < 4:
        rgb_raw = np.zeros((panel_px, panel_px, 3), dtype=np.uint8)
        rgb_ov = rgb_raw.copy()
        hag_panel = rgb_raw.copy()
    else:
        crop = np.ascontiguousarray(rgb_su[r0:r1, c0:c1][::-1])
        rgb_raw = cv2.resize(crop, (panel_px, panel_px), interpolation=cv2.INTER_AREA)
        wx0, wx1 = fields.x0 + c0 * dom_res_m, fields.x0 + c1 * dom_res_m
        wy0, wy1 = fields.y0 + r0 * dom_res_m, fields.y0 + r1 * dom_res_m
        dw, dh = max(wx1 - wx0, 1e-6), max(wy1 - wy0, 1e-6)

        def _to_px(p: Polygon) -> np.ndarray:
            cc = np.asarray(p.exterior.coords, dtype=np.float64)
            ux = np.round((cc[:, 0] - wx0) / dw * (panel_px - 1)).astype(np.int32)
            uy = np.round((wy1 - cc[:, 1]) / dh * (panel_px - 1)).astype(np.int32)
            return np.stack([ux, uy], axis=1)

        rgb_ov = rgb_raw.copy()
        for nb in neighbor_polys:
            cv2.polylines(rgb_ov, [_to_px(nb)], True, (0, 229, 255), 1, cv2.LINE_AA)
        cv2.polylines(rgb_ov, [_to_px(poly)], True, (255, 36, 36), 2, cv2.LINE_AA)

        # HAG crop aligned to exact world extent [wx0, wx1] x [wy0, wy1]
        hc0 = max(0, int(round((wx0 - fields.x0) / fields.res_m)))
        hc1 = min(fields.W, int(round((wx1 - fields.x0) / fields.res_m)))
        hr0 = max(0, int(round((wy0 - fields.y0) / fields.res_m)))
        hr1 = min(fields.H, int(round((wy1 - fields.y0) / fields.res_m)))
        if hc1 - hc0 >= 2 and hr1 - hr0 >= 2:
            hag_c = np.ascontiguousarray(fields.hag_top[hr0:hr1, hc0:hc1][::-1])
            hag_u8 = np.clip(hag_c / vmax_m * 255.0, 0.0, 255.0).astype(np.uint8)
            hag_bgr = cv2.applyColorMap(hag_u8, cv2.COLORMAP_TURBO)
            hag_panel = cv2.resize(cv2.cvtColor(hag_bgr, cv2.COLOR_BGR2RGB), (panel_px, panel_px), interpolation=cv2.INTER_NEAREST)
            cv2.polylines(hag_panel, [_to_px(poly)], True, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            hag_panel = np.zeros((panel_px, panel_px, 3), dtype=np.uint8)

    # Meter colorbar (Turbo, top=25m+, bottom=0m)
    cb_w, lbl_w = 22, 48
    grad = np.linspace(255, 0, panel_px, dtype=np.uint8)[:, None]
    grad_rgb = cv2.cvtColor(cv2.applyColorMap(np.repeat(grad, cb_w, axis=1), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    cbar_box = np.full((panel_px, cb_w + lbl_w, 3), 245, dtype=np.uint8)
    cbar_box[:, :cb_w] = grad_rgb
    font = cv2.FONT_HERSHEY_SIMPLEX
    for tick_m, txt in [(25, "25m+"), (20, "20m"), (15, "15m"), (10, "10m"), (6, "6m"), (3, "3m"), (0, "0m")]:
        ty = int(round((1.0 - tick_m / vmax_m) * (panel_px - 14))) + 11
        cv2.line(cbar_box, (cb_w, ty - 4), (cb_w + 4, ty - 4), (30, 30, 30), 1)
        cv2.putText(cbar_box, txt, (cb_w + 6, ty), font, 0.36, (20, 20, 20), 1, cv2.LINE_AA)

    sep = np.full((panel_px, 4, 3), 255, dtype=np.uint8)
    body = np.hstack([rgb_raw, sep, rgb_ov, sep, hag_panel, cbar_box])
    hdr = np.full((26, body.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(hdr, "1. Top-Down RGB DOM", (10, 18), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, "2. Target (Red) + Neighbors", (panel_px + 14, 18), font, 0.50, (255, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(hdr, "3. LiDAR HAG Elevation (m)", (2 * panel_px + 18, 18), font, 0.50, (180, 240, 255), 1, cv2.LINE_AA)
    canvas = np.vstack([hdr, body])
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode DOM+HAG VLM input JPEG")
    return bytes(buf)


def parse_vlm_json(text: str) -> dict[str, Any]:
    """Robustly parse JSON object from VLM response (handles markdown code fences)."""
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    is_bldg = bool(data.get("is_building", True))
    geom_qc = str(data.get("geometry_qc", "OK"))
    default_action = "REJECT" if not is_bldg else ("PASS" if geom_qc == "OK" else "MANUAL_FIX")
    qc_action = str(data.get("qc_action", default_action)).upper()
    if qc_action not in ("PASS", "MANUAL_FIX", "REJECT"):
        qc_action = default_action
    return {
        "is_building": is_bldg,
        "building_type": str(data.get("building_type", "residential")),
        "geometry_qc": geom_qc,
        "qc_action": qc_action,
        "ground_attached": bool(data.get("ground_attached", False)),
        "floors": int(max(0, round(float(data.get("floors", 1) or 0)))),
        "confidence": round(float(np.clip(float(data.get("confidence", 0.5)), 0.0, 1.0)), 3),
        "reason": str(data.get("reason", ""))[:80],
    }


def call_vlm_single(
    jpeg_bytes: bytes,
    bldg_id: int,
    stats: dict[str, Any],
    cfg: VLMConfig,
    has_facade: bool = True,
    use_hag_colorbar: bool = False,
) -> dict[str, Any]:
    """Call OpenAI-compatible Chat Completions Vision API for a single building."""
    if not cfg.api_key:
        raise ValueError("Missing VLM API key: set VLM_API_KEY / OPENAI_API_KEY / DASHSCOPE_API_KEY or pass --api-key.")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    h_str = f"{stats['height_m']:.2f}m" if np.isfinite(stats["height_m"]) else "缺失"
    hr_str = f"{stats['ridge_height_m']:.2f}m" if np.isfinite(stats.get("ridge_height_m", np.nan)) else h_str
    if has_facade:
        sys_prompt = FACADE_SYSTEM_PROMPT
        user_text = f"目标建筑 ID=#{bldg_id} | 占地面积={stats['area_m2']:.1f}m² | 点云总檐口高={h_str}。请结合左图DOM轮廓与右图OBJ立面窗户排数完成校验并输出严格JSON。"
    elif use_hag_colorbar:
        sys_prompt = DOM_HAG_COLORBAR_SYSTEM_PROMPT
        user_text = f"目标建筑 ID=#{bldg_id} | 占地面积={stats['area_m2']:.1f}m² | 点云檐口HAG={h_str}，屋脊HAG={hr_str}。请结合俯视DOM与带刻度HAG高程图输出严格JSON。"
    else:
        sys_prompt = DOM_ONLY_SYSTEM_PROMPT
        user_text = f"目标建筑 ID=#{bldg_id} | 占地面积={stats['area_m2']:.1f}m² | 点云总檐口高={h_str}。请结合双图完成校验并输出严格JSON。"

    is_reasoning = any(tok in cfg.model.lower() for tok in ("deepseek", "r1", "reasoner"))
    max_tok = max(int(cfg.max_tokens), 2048) if is_reasoning else int(cfg.max_tokens)
    req_timeout = max(float(cfg.timeout_s), 90.0) if is_reasoning else float(cfg.timeout_s)

    payload = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": max_tok,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    endpoint = f"{cfg.base_url}/chat/completions"

    last_err: Exception | None = None
    for attempt in range(1, cfg.max_retries + 1):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=req_timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            txt = msg.get("content") or msg.get("reasoning_content") or ""
            parsed = parse_vlm_json(txt)
            parsed["used_facade"] = bool(has_facade)
            parsed["vlm_error"] = ""
            return parsed
        except Exception as exc:
            last_err = exc
            if attempt < cfg.max_retries:
                time.sleep(min(2.0 ** attempt, 10.0))

    return {
        "is_building": True,
        "building_type": "unknown",
        "geometry_qc": "VLM_ERROR",
        "qc_action": "MANUAL_FIX",
        "ground_attached": False,
        "floors": 0,
        "confidence": 0.0,
        "reason": "",
        "used_facade": bool(has_facade),
        "vlm_error": str(last_err)[:160],
    }


def review_buildings_with_vlm(
    polys: list[Polygon],
    rgb_su: np.ndarray,
    fields: Pillar2DFields,
    cfg: VLMConfig,
    checkpoint_jsonl: Path,
    dom_res_m: float = 0.20,
    floor_height_m: float = 3.0,
    tile_cache: ObjTileCache | None = None,
    dry_run_save_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run concurrent, checkpoint-resumable full LLM QC + facade floor-height review over EVERY building."""
    checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[int, dict[str, Any]] = {}
    if checkpoint_jsonl.exists():
        with checkpoint_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "id" in obj and not obj.get("vlm_error"):
                    cached[int(obj["id"])] = obj

    tree = STRtree(polys) if polys else None
    all_stats = [compute_basic_lidar_stats(p, fields) for p in polys]
    todo_indices = [i for i in range(len(polys)) if (i + 1) not in cached]

    if dry_run_save_dir is not None:
        dry_run_save_dir.mkdir(parents=True, exist_ok=True)
        for i in todo_indices:
            poly = polys[i]
            nbs = [polys[int(j)] for j in tree.query(poly.buffer(15.0)) if int(j) != i] if tree else []
            jpg, _ = render_vlm_input_bytes(
                poly, nbs, rgb_su, fields, all_stats[i], dom_res_m=dom_res_m,
                tile_cache=tile_cache, neighbor_tree=tree, all_polys=polys, self_idx=i,
                jpeg_quality=cfg.jpeg_quality,
            )
            (dry_run_save_dir / f"vlm_input_{i+1:04d}.jpg").write_bytes(jpg)
        return [
            dict(
                id=i + 1, **all_stats[i],
                vlm_is_building=1, vlm_type="dry_run", vlm_geom_qc="DRY_RUN", qc_action="PASS",
                ground_attached=0, floors=0, floor_height_m=np.nan,
                attr_source="DRY_RUN", vlm_conf=0.0, vlm_reason="dry_run", vlm_error="",
            )
            for i in range(len(polys))
        ]

    lock = threading.Lock()
    done_cnt = len(cached)
    total = len(polys)
    t0 = time.time()

    def _worker(i: int) -> tuple[int, dict[str, Any]]:
        bldg_id = i + 1
        poly = polys[i]
        nbs = [polys[int(j)] for j in tree.query(poly.buffer(15.0)) if int(j) != i] if tree else []
        if tile_cache is None and cfg.use_hag_colorbar:
            jpg = render_dom_hag_colorbar_bytes(
                poly, nbs, rgb_su, fields, dom_res_m=dom_res_m, jpeg_quality=cfg.jpeg_quality
            )
            has_fac = False
        else:
            jpg, has_fac = render_vlm_input_bytes(
                poly, nbs, rgb_su, fields, all_stats[i], dom_res_m=dom_res_m,
                tile_cache=tile_cache, neighbor_tree=tree, all_polys=polys, self_idx=i,
                jpeg_quality=cfg.jpeg_quality,
            )
        res = call_vlm_single(
            jpg, bldg_id, all_stats[i], cfg, has_facade=has_fac, use_hag_colorbar=(not has_fac and cfg.use_hag_colorbar)
        )
        res["id"] = bldg_id
        return bldg_id, res

    if todo_indices:
        with checkpoint_jsonl.open("a", encoding="utf-8") as log_fh:
            with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as ex:
                futs = {ex.submit(_worker, i): i for i in todo_indices}
                for fut in as_completed(futs):
                    bldg_id, res = fut.result()
                    with lock:
                        cached[bldg_id] = res
                        log_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        log_fh.flush()
                        done_cnt += 1
                        if done_cnt % 25 == 0 or done_cnt == total:
                            dt = max(time.time() - t0, 1e-3)
                            rate = (done_cnt - (total - len(todo_indices))) / dt
                            print(f"  [VLM] {done_cnt:4d}/{total} reviewed ({rate:.2f} bldg/s)", flush=True)

    records: list[dict[str, Any]] = []
    for i, st in enumerate(all_stats):
        bldg_id = i + 1
        v = cached[bldg_id]
        is_bldg = bool(v["is_building"])
        g_att = 1 if v["ground_attached"] else 0
        v_floors = int(v["floors"])
        h_m = st["height_m"]
        used_fac = bool(v.get("used_facade", False))

        if not is_bldg:
            final_floors = 0
            fl_h = np.nan
            attr_src = "VLM_REJECTED"
        else:
            final_floors = v_floors if v_floors > 0 else (max(1, int(round(h_m / floor_height_m))) if np.isfinite(h_m) else 1)
            fl_h = round(float(h_m) / float(final_floors), 2) if (np.isfinite(h_m) and final_floors > 0) else np.nan
            if g_att == 1:
                attr_src = "OBJ_FACADE_VLM_FLOOR" if used_fac else "DOM_VLM_FLOOR"
            else:
                attr_src = "OBJ_FACADE_VLM+LIDAR_H" if used_fac else "DOM_VLM+LIDAR_H"

        records.append(
            dict(
                id=bldg_id,
                area_m2=st["area_m2"],
                vlm_is_building=int(is_bldg),
                vlm_type=v["building_type"],
                vlm_geom_qc=v["geometry_qc"],
                qc_action=v["qc_action"],
                ground_attached=g_att,
                z_ground=st["z_ground"],
                z_eave=st["z_eave"],
                z_ridge=st["z_ridge"],
                height_m=h_m,
                ridge_height_m=st["ridge_height_m"],
                floors=final_floors,
                floor_height_m=fl_h,
                attr_source=attr_src,
                vlm_conf=v["confidence"],
                vlm_reason=v["reason"],
                vlm_error=v.get("vlm_error", ""),
            )
        )
    return records
