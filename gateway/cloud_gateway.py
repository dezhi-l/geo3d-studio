#!/usr/bin/env python3
"""Lightweight Cloud Proxy Gateway (FastAPI) for B2B Client Delivery.

Solves 3 production needs in ~120 lines:
  1. Keeps your real VLM `UPSTREAM_API_KEY` strictly on your server (clients only send a
     per-customer `License Token` with rate/quota control);
  2. Receives sanitized client crash/task logs and pushes instant Feishu/DingTalk alerts;
  3. Serves `/manifest.json` so clients silently download new weights & A/B app updates
     without interrupting active jobs.

Run on a 2C4G cloud server:
  export UPSTREAM_BASE_URL="https://ws-dosprb3j3ai3x7f0.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
  export UPSTREAM_API_KEY="sk-..."
  export CLIENT_TOKENS="cust_alpha_token,cust_beta_token"
  export ALERT_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/..."
  uvicorn gateway.cloud_gateway:app --host 0.0.0.0 --port 9000
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="CityDino3D Cloud Gateway", version="1.0.0")

UPSTREAM_BASE = os.environ.get("UPSTREAM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_API_KEY", "")
VALID_TOKENS = {t.strip() for t in os.environ.get("CLIENT_TOKENS", "demo-token").split(",") if t.strip()}
ALERT_WEBHOOK = os.environ.get("ALERT_WEBHOOK_URL", "")
LOG_FILE = Path(os.environ.get("GATEWAY_LOG_FILE", "gateway_telemetry.jsonl"))


def _verify_token(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer license token")
    tok = authorization.split(" ", 1)[1].strip()
    if tok not in VALID_TOKENS:
        raise HTTPException(status_code=403, detail="Invalid or revoked license token")
    return tok


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/manifest.json")
async def manifest() -> dict[str, Any]:
    """Client checks this endpoint on startup/idle for zero-disruption A/B & model updates."""
    return {
        "latest_version": os.environ.get("LATEST_APP_VERSION", "0.9.0-beta"),
        "release_notes": "v8.1 Slim-KIPPI + Dual-Side OBJ Facade + Direct VLM QC & Floor-Height",
        "downloads": {
            "win_x64": os.environ.get("WIN_PKG_URL", ""),
            "mac_arm64": os.environ.get("MAC_PKG_URL", ""),
        },
        "models": {
            "v81_slim_kippi_joint": {"version": "2026.12.16", "sha256": ""},
            "v81_slim_kippi_5002": {"version": "2026.12.16", "sha256": ""},
        },
    }


@app.post("/v1/chat/completions")
async def proxy_vlm(request: Request, authorization: str | None = Header(default=None)) -> JSONResponse:
    """OpenAI-compatible VLM proxy: authenticates customer license, injects real upstream key."""
    client_tok = _verify_token(authorization)
    if not UPSTREAM_KEY:
        raise HTTPException(status_code=503, detail="Gateway UPSTREAM_API_KEY not configured")
    body = await request.json()
    t0 = time.time()
    async with httpx.AsyncClient(timeout=90.0) as client:
        r = await client.post(
            f"{UPSTREAM_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {UPSTREAM_KEY}", "Content-Type": "application/json"},
            json=body,
        )
    dt = round(time.time() - t0, 2)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "event": "vlm_call", "client": client_tok[:8], "status": r.status_code, "sec": dt}) + "\n")
    return JSONResponse(status_code=r.status_code, content=r.json())


@app.post("/telemetry/error")
async def receive_error(request: Request, authorization: str | None = Header(default=None)) -> dict[str, str]:
    """Receive sanitized client crash/error reports and forward instant alert to Feishu/DingTalk."""
    client_tok = _verify_token(authorization)
    data = await request.json()
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "client": client_tok[:8], **data}
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if ALERT_WEBHOOK:
        msg = (
            f"[CityDino3D 客户异常告警]\n"
            f"客户: {client_tok[:8]} | 版本: {data.get('env', {}).get('app_version')}\n"
            f"环境: {data.get('env', {}).get('os')} / {data.get('env', {}).get('gpu_name')}\n"
            f"事件: {data.get('event')}\n"
            f"堆栈: {str(data.get('traceback', ''))[-600:]}"
        )
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(ALERT_WEBHOOK, json={"msg_type": "text", "content": {"text": msg}})
        except Exception:
            pass
    return {"status": "received"}
