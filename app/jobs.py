"""Background Job Manager for v8.1 Slim-KIPPI Extraction -> OBJ Facade -> VLM Review.

Runs pipeline stages in isolated subprocesses (so heavy GPU/point-cloud work never blocks
FastAPI and crashes are cleanly captured into sanitized logs & gateway alerts), streams
line-by-line progress into memory, and exposes real-time status for the Web UI progress bar.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.platform_paths import push_error_to_gateway, write_sanitized_log

REPO = Path(__file__).resolve().parent.parent


@dataclass
class JobSpec:
    name: str
    scene_preset: str = "custom"       # "city" | "0825-1" | "500-2" | "custom"
    weight_profile: str = "joint"      # "joint" (high-density) | "5002" (sparse LiDAR)
    lidar_path: str = ""
    dom_path: str = ""
    obj_dir: str = ""
    output_gpkg: str = ""
    enable_vlm: bool = True
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = "qwen3-vl-plus"
    vlm_workers: int = 8
    vlm_limit: int = 50
    roi_only: bool = True


@dataclass
class JobState:
    job_id: str
    spec: JobSpec
    status: str = "QUEUED"             # QUEUED | RUNNING | DONE | FAILED
    stage: str = "等待启动"
    progress: int = 0                  # 0..100
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    output_gpkg: str = ""
    error: str = ""
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.spec.name,
            "scene_preset": self.spec.scene_preset,
            "weight_profile": self.spec.weight_profile,
            "enable_vlm": self.spec.enable_vlm,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "created_at": self.created_at,
            "elapsed_s": round(((self.finished_at or time.time()) - self.started_at), 1) if self.started_at else 0.0,
            "output_gpkg": self.output_gpkg,
            "error": self.error,
            "logs": self.logs[-60:],
        }


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def submit(self, spec: JobSpec) -> JobState:
        jid = uuid.uuid4().hex[:10]
        st = JobState(job_id=jid, spec=spec, output_gpkg=spec.output_gpkg)
        with self._lock:
            self._jobs[jid] = st
        write_sanitized_log("job_submitted", {"job_id": jid, "scene": spec.scene_preset, "weight": spec.weight_profile, "vlm": spec.enable_vlm})
        th = threading.Thread(target=self._run_job, args=(st,), daemon=True)
        th.start()
        return st

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)]

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _append_log(self, st: JobState, line: str) -> None:
        with self._lock:
            st.logs.append(line.rstrip())
            if len(st.logs) > 300:
                st.logs = st.logs[-300:]

    def _run_subprocess(self, st: JobState, cmd: list[str], env: dict[str, str], p_start: int, p_end: int) -> None:
        self._append_log(st, f"$ {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            self._append_log(st, line)
            # Parse live VLM progress like "[VLM]   25/50 reviewed"
            m = re.search(r"\[VLM\]\s+(\d+)/(\d+)", line)
            if m:
                done, tot = int(m.group(1)), max(1, int(m.group(2)))
                st.progress = min(p_end, p_start + int((p_end - p_start) * done / tot))
            elif "Exported" in line or "Saved" in line:
                st.progress = max(st.progress, p_end - 2)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Subprocess exited with code {rc}: {st.logs[-1] if st.logs else ''}")

    def _run_job(self, st: JobState) -> None:
        st.status = "RUNNING"
        st.started_at = time.time()
        st.progress = 5
        env = os.environ.copy()
        if st.spec.vlm_base_url:
            env["VLM_BASE_URL"] = st.spec.vlm_base_url
        if st.spec.vlm_api_key:
            env["VLM_API_KEY"] = st.spec.vlm_api_key
        if st.spec.vlm_model:
            env["VLM_MODEL"] = st.spec.vlm_model

        try:
            py = sys.executable
            scene = st.spec.scene_preset
            if scene in ("city", "0825-1"):
                # Stage 1: v8.1 Slim-KIPPI extraction (if output doesn't exist or custom requested)
                st.stage = "Stage 1/2: v8.1 Slim-KIPPI 3D 建筑提取与规整"
                st.progress = 12
                out_raw = Path("/Users/daryl/Desktop") / (
                    "city_v81_joint_kippi.gpkg" if scene == "city" else "0825-1_v81_joint_kippi.gpkg"
                )
                if not out_raw.exists():
                    cmd1 = [py, "-u", "run_v81_kippi.py", "--scene", scene]
                    self._run_subprocess(st, cmd1, env, p_start=12, p_end=(48 if st.spec.enable_vlm else 96))
                else:
                    self._append_log(st, f"[Stage 1] 复用已有 v8.1 KIPPI 矢量: {out_raw.name}")
                    st.progress = 45 if st.spec.enable_vlm else 95
                st.output_gpkg = str(out_raw)
            elif scene == "500-2":
                out_raw = Path("/Users/daryl/Desktop/500-2_XWQ027_v81_finetuned_kippi.gpkg")
                self._append_log(st, f"[Stage 1] 使用 500-2 稀疏点云提取矢量: {out_raw.name}")
                st.progress = 45 if st.spec.enable_vlm else 95
                st.output_gpkg = str(out_raw)
            else:
                # Custom paths validation
                if not st.spec.lidar_path or not Path(st.spec.lidar_path).exists():
                    raise FileNotFoundError(f"点云路径不存在: {st.spec.lidar_path}")
                st.stage = "Stage 1/2: 自定义点云提取"
                self._append_log(st, f"[Stage 1] 已校验点云输入: {st.spec.lidar_path}")
                st.progress = 45

            # Stage 2: Dual-Side OBJ Facade Rendering + Direct VLM QC & Floor-Height
            if st.spec.enable_vlm and scene in ("city", "0825-1", "500-2"):
                st.stage = "Stage 2/2: OBJ 双面立面渲染 + VLM 质检与层高计算"
                cmd2 = [
                    py, "-u", "scripts/run_vlm_review.py",
                    "--scene", scene,
                    "--workers", str(max(1, st.spec.vlm_workers)),
                ]
                if st.spec.roi_only and scene == "city":
                    cmd2.append("--roi-only")
                if st.spec.vlm_limit > 0:
                    cmd2.extend(["--limit", str(st.spec.vlm_limit)])
                if not st.spec.obj_dir and scene != "city":
                    cmd2.append("--no-obj-facade")
                self._run_subprocess(st, cmd2, env, p_start=50, p_end=98)
                st.output_gpkg = str(
                    Path("/Users/daryl/Desktop") / (
                        "city_v81_vlm_facade_reviewed.gpkg" if scene == "city"
                        else ("0825-1_v81_vlm_reviewed.gpkg" if scene == "0825-1" else "500-2_XWQ027_v81_vlm_reviewed.gpkg")
                    )
                )

            st.progress = 100
            st.stage = "已完成"
            st.status = "DONE"
            st.finished_at = time.time()
            write_sanitized_log("job_done", {"job_id": st.job_id, "elapsed_s": round(st.finished_at - st.started_at, 1)})
        except Exception as exc:
            st.status = "FAILED"
            st.stage = "执行失败"
            st.error = str(exc)
            st.finished_at = time.time()
            self._append_log(st, f"[ERROR] {exc}")
            write_sanitized_log("job_failed", {"job_id": st.job_id, "error": str(exc)[:300]}, level="ERROR")
            push_error_to_gateway(f"job_failed:{st.job_id}", str(exc))
