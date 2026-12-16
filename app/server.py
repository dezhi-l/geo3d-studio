"""FastAPI Local/LAN Workbench Backend for CityDino3D (Architecture B).

Serves:
  - `/`                          : Self-contained cross-platform GIS Review & Task Workbench UI
  - `/api/system`                : OS, GPU, app version, update manifest status
  - `/api/buildings`             : Loaded building polygons & VLM/height/floor attributes (GeoJSON-like JSON)
  - `/api/building/{id}/preview` : On-demand DOM + Dual-Side OBJ Textured Facade JPEG
  - `/api/building/{id}/update`  : Human override of `qc_action` / `floors` (auto-recomputes `floor_height_m` & saves GPKG)
  - `/api/diagnostics/zip`       : One-click sanitized diagnostic zip download for offline clients
"""
from __future__ import annotations

import json
import os
import threading
import traceback
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from pydantic import BaseModel
from shapely.strtree import STRtree

from app.jobs import JobManager, JobSpec
from app.model_manager import download_model_weight, list_models_status
from app.platform_paths import (
    APP_NAME,
    APP_VERSION,
    check_remote_update_manifest,
    detect_compute_device,
    export_diagnostic_zip,
    push_error_to_gateway,
    write_sanitized_log,
)
from pipeline.obj_facade_renderer import ObjTileCache, render_building_facade_from_obj
from pipeline.vlm_reviewer import render_dom_overlay_pair

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_GPKG = Path(os.environ.get("CITYDINO_DEFAULT_GPKG", "/Users/daryl/Desktop/city_v81_vlm_facade_reviewed.gpkg"))
CITY_DOM_TIF = Path("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif")
CITY_OBJ_DIR = Path("/Users/daryl/Downloads/split/city/obj")
CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ = 549281.9636, 4939145.014, 5.134319477
CITY_DOM_X0, CITY_DOM_Y0, CITY_DOM_RES = 547900.0, 4937120.0, 0.20

app = FastAPI(title=f"{APP_NAME} Workbench", version=APP_VERSION)


class _WorkbenchState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gpkg_path: Path = DEFAULT_GPKG
        self.gdf: gpd.GeoDataFrame | None = None
        self.tree: STRtree | None = None
        self.rgb_su: np.ndarray | None = None
        self.tile_cache: ObjTileCache | None = None

    def ensure_loaded(self) -> gpd.GeoDataFrame:
        with self.lock:
            if self.gdf is None:
                if not self.gpkg_path.exists():
                    raise FileNotFoundError(f"GPKG not found: {self.gpkg_path}")
                self.gdf = gpd.read_file(self.gpkg_path)
                self.tree = STRtree(list(self.gdf.geometry))
                write_sanitized_log("dataset_loaded", {"n_buildings": len(self.gdf), "file": self.gpkg_path.name})
            return self.gdf

    def ensure_visuals(self) -> tuple[np.ndarray | None, ObjTileCache | None]:
        with self.lock:
            if self.rgb_su is None and CITY_DOM_TIF.exists():
                with Image.open(str(CITY_DOM_TIF)) as im:
                    self.rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])
            if self.tile_cache is None and CITY_OBJ_DIR.exists():
                self.tile_cache = ObjTileCache(CITY_OBJ_DIR, CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ, tile_size=200.0, max_tiles=8)
            return self.rgb_su, self.tile_cache


STATE = _WorkbenchState()
JOBS = JobManager()


class JobCreateRequest(BaseModel):
    name: str = "新建提取与复核任务"
    scene_preset: str = "city"
    weight_profile: str = "joint"
    lidar_path: str = ""
    dom_path: str = ""
    obj_dir: str = ""
    enable_vlm: bool = True
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = "qwen3-vl-plus"
    vlm_workers: int = 8
    vlm_limit: int = 50
    roi_only: bool = True


class BuildingOverride(BaseModel):
    qc_action: str | None = None
    floors: int | None = None
    vlm_reason: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        (WEB_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    return {
        "env": detect_compute_device(),
        "update": check_remote_update_manifest(),
        "dataset": STATE.gpkg_path.name,
        "models": list_models_status(),
    }


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": list_models_status()}


@app.post("/api/models/sync")
def api_sync_models() -> dict[str, Any]:
    results = []
    for m in list_models_status():
        if m["ready"]:
            results.append({"filename": m["filename"], "status": "already_ready"})
            continue
        try:
            p = download_model_weight(m["filename"])
            results.append({"filename": m["filename"], "status": "downloaded", "path": str(p)})
        except Exception as exc:
            results.append({"filename": m["filename"], "status": "error", "error": str(exc)[:160]})
    return {"results": results, "models": list_models_status()}


@app.get("/api/buildings")
def api_buildings() -> dict[str, Any]:
    try:
        gdf = STATE.ensure_loaded()
    except Exception as exc:
        push_error_to_gateway("load_buildings_failed", traceback.format_exc())
        raise HTTPException(status_code=404, detail=str(exc))

    minx, miny, maxx, maxy = [float(v) for v in gdf.total_bounds]
    items = []
    for idx, row in gdf.iterrows():
        poly = row.geometry
        if poly is None or poly.is_empty:
            continue
        coords = [[round(float(x), 2), round(float(y), 2)] for x, y in poly.exterior.coords]
        items.append({
            "id": int(row.get("id", idx + 1)),
            "coords": coords,
            "area_m2": float(row.get("area_m2", round(poly.area, 2))),
            "qc_action": str(row.get("qc_action", "PASS")),
            "vlm_geom_qc": str(row.get("vlm_geom_qc", "OK")),
            "vlm_type": str(row.get("vlm_type", "residential")),
            "vlm_is_building": int(row.get("vlm_is_building", 1)),
            "ground_attached": int(row.get("ground_attached", 0)),
            "height_m": None if np.isnan(row.get("height_m", np.nan)) else float(row.get("height_m")),
            "floors": int(row.get("floors", 0)),
            "floor_height_m": None if np.isnan(row.get("floor_height_m", np.nan)) else float(row.get("floor_height_m")),
            "z_ground": None if np.isnan(row.get("z_ground", np.nan)) else float(row.get("z_ground")),
            "z_eave": None if np.isnan(row.get("z_eave", np.nan)) else float(row.get("z_eave")),
            "vlm_conf": float(row.get("vlm_conf", 0.0)),
            "vlm_reason": str(row.get("vlm_reason", "")),
        })
    return {"bounds": [minx, miny, maxx, maxy], "count": len(items), "buildings": items}


@app.get("/api/building/{bldg_id}/preview.jpg")
def api_building_preview(bldg_id: int) -> Response:
    gdf = STATE.ensure_loaded()
    matches = gdf[gdf["id"] == bldg_id]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Building {bldg_id} not found")
    idx = int(matches.index[0])
    row = gdf.iloc[idx]
    poly = row.geometry
    polys = list(gdf.geometry)
    rgb_su, tile_cache = STATE.ensure_visuals()
    if rgb_su is None:
        raise HTTPException(status_code=503, detail="DOM image unavailable")

    nbs = [polys[int(j)] for j in STATE.tree.query(poly.buffer(15.0)) if int(j) != idx] if STATE.tree else []
    _, dom_ov = render_dom_overlay_pair(poly, nbs, rgb_su, CITY_DOM_X0, CITY_DOM_Y0, dom_res_m=CITY_DOM_RES, panel_px=340)

    fac_img = None
    zg, zr = float(row.get("z_ground", np.nan)), float(row.get("z_ridge", np.nan))
    if tile_cache is not None and np.isfinite(zg) and np.isfinite(zr):
        fac_img = render_building_facade_from_obj(
            poly, zg, zr, tile_cache, neighbor_tree=STATE.tree, all_polys=polys, self_idx=idx, px_res_m=0.05, dual_side=True
        )

    panel_h = 340
    if fac_img is not None:
        fh, fw = fac_img.shape[:2]
        nw = max(220, min(520, int(round(fw * (panel_h / max(fh, 1))))))
        fac_r = cv2.resize(fac_img, (nw, panel_h), interpolation=cv2.INTER_AREA)
        sep = np.full((panel_h, 4, 3), 255, dtype=np.uint8)
        canvas = np.hstack([dom_ov, sep, fac_r])
    else:
        canvas = dom_ov

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="JPEG encode failed")
    return Response(content=bytes(buf), media_type="image/jpeg")


@app.post("/api/building/{bldg_id}/update")
def api_building_update(bldg_id: int, req: BuildingOverride) -> dict[str, Any]:
    gdf = STATE.ensure_loaded()
    matches = gdf[gdf["id"] == bldg_id]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Building {bldg_id} not found")
    idx = int(matches.index[0])

    with STATE.lock:
        if req.qc_action is not None:
            gdf.at[idx, "qc_action"] = req.qc_action
            if req.qc_action == "REJECT":
                gdf.at[idx, "vlm_is_building"] = 0
            elif req.qc_action == "PASS":
                gdf.at[idx, "vlm_is_building"] = 1
        if req.floors is not None:
            fl = max(0, int(req.floors))
            gdf.at[idx, "floors"] = fl
            hm = float(gdf.at[idx, "height_m"]) if "height_m" in gdf.columns else np.nan
            gdf.at[idx, "floor_height_m"] = round(hm / fl, 2) if (fl > 0 and np.isfinite(hm)) else np.nan
            gdf.at[idx, "attr_source"] = "HUMAN_VERIFIED"
        if req.vlm_reason is not None:
            gdf.at[idx, "vlm_reason"] = req.vlm_reason
        gdf.to_file(STATE.gpkg_path, driver="GPKG")

    write_sanitized_log("human_override", {"id": bldg_id, "qc_action": req.qc_action, "floors": req.floors})
    return {
        "status": "saved",
        "id": bldg_id,
        "qc_action": str(gdf.at[idx, "qc_action"]),
        "floors": int(gdf.at[idx, "floors"]),
        "floor_height_m": None if np.isnan(gdf.at[idx, "floor_height_m"]) else float(gdf.at[idx, "floor_height_m"]),
    }


@app.get("/api/diagnostics/zip")
def api_diagnostics_zip() -> FileResponse:
    zp = export_diagnostic_zip()
    return FileResponse(path=str(zp), filename=zp.name, media_type="application/zip")


@app.post("/api/jobs")
def api_create_job(req: JobCreateRequest) -> dict[str, Any]:
    spec = JobSpec(
        name=req.name,
        scene_preset=req.scene_preset,
        weight_profile=req.weight_profile,
        lidar_path=req.lidar_path,
        dom_path=req.dom_path,
        obj_dir=req.obj_dir,
        enable_vlm=req.enable_vlm,
        vlm_base_url=req.vlm_base_url,
        vlm_api_key=req.vlm_api_key,
        vlm_model=req.vlm_model,
        vlm_workers=req.vlm_workers,
        vlm_limit=req.vlm_limit,
        roi_only=req.roi_only,
    )
    st = JOBS.submit(spec)
    return st.to_dict()


@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    return {"jobs": JOBS.list_jobs()}


@app.post("/api/jobs/{job_id}/load")
def api_load_job_result(job_id: str) -> dict[str, Any]:
    st = JOBS.get_job(job_id)
    if st is None or not st.output_gpkg:
        raise HTTPException(status_code=404, detail="Job or output GPKG not found")
    p = Path(st.output_gpkg)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Output file missing: {p}")
    with STATE.lock:
        STATE.gpkg_path = p
        STATE.gdf = None
        STATE.tree = None
    STATE.ensure_loaded()
    return {"status": "loaded", "dataset": p.name}
