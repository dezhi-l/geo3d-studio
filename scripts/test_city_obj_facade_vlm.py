#!/usr/bin/env python3
"""Test Pure-RGB [DOM + Photorealistic OBJ Facade] -> qwen3-vl-plus Window Counting & Floor Height on City!

Drops the rainbow HAG image completely from VLM input; uses City's textured `merged_Tile_*.obj`
to render an upright 5cm/px orthographic facade per building so VLM directly counts window rows
for `floors`, while backend LiDAR `height_m` computes exact `floor_height_m = height_m / floors`.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.obj_facade_renderer import ObjTileCache, render_building_facade_from_obj
from pipeline.vlm_reviewer import VLMConfig, parse_vlm_json

OBJ_DIR = Path("/Users/daryl/Downloads/split/city/obj")
OBJ_OX, OBJ_OY, OBJ_OZ = 549281.9636, 4939145.014, 5.134319477
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")

FACADE_SYSTEM_PROMPT = """你是一名资深实景三维建筑质检与立面分析专家。
你会收到同一栋目标建筑的**纯 RGB 双视图**（不依赖伪彩图）：
- 左图：DOM 正射影像 + 目标建筑红框轮廓（俯视图，检查是否真实建筑及轮廓是否准确）
- 右图：从实景三维 OBJ 模型正对主外墙渲染的**端正立面图**（下为地面、上为屋檐，直接看窗户排数！）

请仔细观察右图外墙立面的**窗户排数/阳台层数/底层商铺或架空层**，并结合左图屋顶形态，严格输出如下 JSON（不要输出多余文字）：
{
  "is_building": true或false,
  "building_type": "residential"|"rural_house"|"commercial"|"factory"|"shed"|"non_building",
  "geometry_qc": "OK"|"ANGLE_BAD"|"UNDER_SEG"|"OVER_SEG"|"MERGED",
  "ground_attached": true或false（底层是否紧贴山坡/高坎或严重遮挡无法看见底部）,
  "floors": 整数（直接根据右图立面窗户排数/层数数出来；非建筑填0，建筑至少填1）,
  "confidence": 0到1之间的小数,
  "reason": "不超过28字的简明中文说明（如：立面可见6排整齐住宅窗，轮廓贴合）"
}
"""


def render_dom_crop(poly, nbs, rgb_su, x0, y0, res=0.20, pad_m=14.0, size=360) -> np.ndarray:
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny, 12.0) + 2.0 * pad_m
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    half = 0.5 * span
    H, W = rgb_su.shape[:2]
    c0 = max(0, int(round((cx - half - x0) / res)))
    c1 = min(W, int(round((cx + half - x0) / res)))
    r0 = max(0, int(round((cy - half - y0) / res)))
    r1 = min(H, int(round((cy + half - y0) / res)))
    crop = np.ascontiguousarray(rgb_su[r0:r1, c0:c1][::-1])
    panel = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

    wx0, wx1 = x0 + c0 * res, x0 + c1 * res
    wy0, wy1 = y0 + r0 * res, y0 + r1 * res
    dw, dh = max(wx1 - wx0, 1e-6), max(wy1 - wy0, 1e-6)

    def _to_px(p):
        cc = np.asarray(p.exterior.coords, dtype=np.float64)
        ux = np.round((cc[:, 0] - wx0) / dw * (size - 1)).astype(np.int32)
        uy = np.round((wy1 - cc[:, 1]) / dh * (size - 1)).astype(np.int32)
        return np.stack([ux, uy], axis=1)

    for nb in nbs:
        cv2.polylines(panel, [_to_px(nb)], True, (0, 229, 255), 1, cv2.LINE_AA)
    cv2.polylines(panel, [_to_px(poly)], True, (255, 40, 40), 2, cv2.LINE_AA)
    return panel


def compose_dom_facade_jpeg(dom_panel: np.ndarray, facade_rgb: np.ndarray, target_h: int = 360) -> tuple[np.ndarray, bytes]:
    fh, fw = facade_rgb.shape[:2]
    scale = target_h / max(fh, 1)
    nw = max(240, min(580, int(round(fw * scale))))
    fac_r = cv2.resize(facade_rgb, (nw, target_h), interpolation=cv2.INTER_AREA)
    sep = np.full((target_h, 4, 3), 255, dtype=np.uint8)
    body = np.hstack([dom_panel, sep, fac_r])
    hdr = np.full((26, body.shape[1], 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(hdr, "1. DOM Top-Down (Red=Target)", (10, 18), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, "2. OBJ Textured Facade (Count Window Rows)", (dom_panel.shape[1] + 14, 18), font, 0.50, (180, 255, 210), 1, cv2.LINE_AA)
    canvas = np.vstack([hdr, body])
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    return canvas, bytes(buf)


def call_facade_vlm(jpg: bytes, bldg_id: int, area_m2: float, height_m: float, cfg: VLMConfig) -> dict:
    b64 = base64.b64encode(jpg).decode("ascii")
    payload = {
        "model": cfg.model,
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": FACADE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"目标建筑 ID=#{bldg_id} | 占地面积={area_m2:.1f}m² | 点云测得总檐口高={height_m:.2f}m。请直接看右图立面窗户排数判断层数与建筑类型，返回严格JSON。",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    resp = requests.post(
        f"{cfg.base_url}/chat/completions",
        headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return parse_vlm_json(resp.json()["choices"][0]["message"]["content"])


def main() -> None:
    gdf = gpd.read_file("/Users/daryl/Desktop/city_v81_vlm_reviewed.gpkg")
    with Image.open("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif") as im:
        rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])
    x0_dom, y0_dom = 547900.0, 4937120.0

    # Test 8 diverse buildings including #1 (was misread as 1F factory), #34 & #47 (were falsely rejected!), #2, #3, #4, #5, #8
    test_ids = [1, 2, 3, 4, 5, 8, 34, 47]
    polys = list(gdf.geometry)
    tree = STRtree(polys)
    tile_cache = ObjTileCache(OBJ_DIR, OBJ_OX, OBJ_OY, OBJ_OZ, tile_size=200.0, max_tiles=8)
    cfg = VLMConfig.from_env()

    print(f"=== City OBJ Facade + {cfg.model} Window-Counting & Floor-Height Test (n={len(test_ids)}) ===", flush=True)
    panels = []
    for bid in test_ids:
        idx = bid - 1
        r = gdf.iloc[idx]
        poly = polys[idx]
        t0 = time.time()
        facade = render_building_facade_from_obj(
            poly, float(r["z_ground"]), float(r["z_ridge"]), tile_cache,
            neighbor_tree=tree, all_polys=polys, self_idx=idx, px_res_m=0.05,
        )
        dt_ren = time.time() - t0
        if facade is None:
            print(f"  ID=#{bid:2d}: No OBJ tile coverage", flush=True)
            continue

        nbs = [polys[int(j)] for j in tree.query(poly.buffer(15.0)) if int(j) != idx]
        dom_p = render_dom_crop(poly, nbs, rgb_su, x0_dom, y0_dom)
        canvas, jpg = compose_dom_facade_jpeg(dom_p, facade)

        t1 = time.time()
        v = call_facade_vlm(jpg, bid, float(r["area_m2"]), float(r["height_m"]), cfg)
        dt_vlm = time.time() - t1

        h_m = float(r["height_m"])
        fl = int(v["floors"])
        fl_h = round(h_m / fl, 2) if (fl > 0 and np.isfinite(h_m)) else 0.0
        print(
            f"  ID=#{bid:2d} | render={dt_ren:.2f}s vlm={dt_vlm:.2f}s | bldg={int(v['is_building'])} qc={v['geometry_qc']:6s} "
            f"| type={v['building_type']:11s} | H={h_m:5.2f}m / {fl}F => 层高={fl_h:.2f}m | {v['reason']}",
            flush=True,
        )
        panels.append((canvas, bid, h_m, fl, fl_h, v))

    # Save visual showcase board
    fig, axes = plt.subplots(len(panels), 1, figsize=(12.5, 3.8 * len(panels)), dpi=130)
    if len(panels) == 1:
        axes = [axes]
    for ax, (canvas, bid, h_m, fl, fl_h, v) in zip(axes, panels):
        ax.imshow(canvas)
        tag = "REJECT" if not v["is_building"] else v["geometry_qc"]
        ax.set_title(
            f"ID=#{bid} | VLM={tag} ({v['building_type']}) | Total H={h_m:.2f}m / {fl} Floors => Floor Height={fl_h:.2f}m",
            fontsize=10.5, fontweight="bold",
            color=("#00695c" if v["is_building"] else "#d50000"),
        )
        ax.axis("off")

    out_png = ART / "city_obj_facade_vlm_floor_height.png"
    plt.suptitle("City OBJ Textured Facade -> qwen3-vl-plus Window Counting & Floor Height (No HAG Image!)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(); plt.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    print(f"\n[Saved Facade Showcase] {out_png}", flush=True)


if __name__ == "__main__":
    main()
