"""Unit tests for Architecture B cross-platform FastAPI workbench & cloud gateway."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.platform_paths import detect_compute_device, export_diagnostic_zip, get_user_data_dir
from app.server import app as workbench_app
from gateway.cloud_gateway import app as gateway_app


def test_platform_paths_and_diagnostic_zip(tmp_path):
    d = get_user_data_dir()
    assert (d / "logs").exists()
    env = detect_compute_device()
    assert env["device"] in ("cuda", "mps", "cpu")
    zp = export_diagnostic_zip(out_zip=tmp_path / "diag.zip")
    assert zp.exists() and zp.stat().st_size > 100


def test_workbench_endpoints():
    c = TestClient(workbench_app)
    r_idx = c.get("/")
    assert r_idx.status_code == 200 and "CityDino3D" in r_idx.text

    r_sys = c.get("/api/system")
    assert r_sys.status_code == 200
    assert "app_version" in r_sys.json()["env"]

    r_diag = c.get("/api/diagnostics/zip")
    assert r_diag.status_code == 200 and len(r_diag.content) > 100

    r_jobs = c.get("/api/jobs")
    assert r_jobs.status_code == 200 and isinstance(r_jobs.json()["jobs"], list)

    r_models = c.get("/api/models")
    assert r_models.status_code == 200 and len(r_models.json()["models"]) >= 2


def test_cloud_gateway_auth_and_manifest():
    c = TestClient(gateway_app)
    assert c.get("/health").json() == {"status": "ok"}
    m = c.get("/manifest.json").json()
    assert "latest_version" in m and "models" in m

    # Unauthenticated VLM proxy call must be rejected with 401
    r_noauth = c.post("/v1/chat/completions", json={})
    assert r_noauth.status_code == 401

    # Invalid license token must be rejected with 403
    r_bad = c.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong-tok"}, json={})
    assert r_bad.status_code == 403
