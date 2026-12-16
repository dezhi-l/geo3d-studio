# CityDino3D Cross-Platform Build & Release Guide

## 1. Automated Multi-Platform Release (Recommended)
Push any version tag `vX.Y.Z` to GitHub to automatically build **Windows `Setup.exe`** (`windows-latest`) and **macOS `.dmg`** (`macos-14`) in parallel, generate `manifest.json` with SHA256 checksums, and publish a GitHub Release:

```bash
git tag v1.0.0
git push origin v1.0.0
```

## 2. Local Build on macOS (`.app` + `.dmg`)
```bash
pip install pyinstaller pywebview
pyinstaller packaging/citydino3d.spec --noconfirm --clean
hdiutil create -volname "CityDino3D" -srcfolder dist/CityDino3D.app -ov -format UDZO dist/CityDino3D_macOS_arm64.dmg
```

## 3. Local Build on Windows (`Setup.exe`)
```powershell
pip install pyinstaller pywebview
pyinstaller packaging\citydino3d.spec --noconfirm --clean
iscc /DMyAppVersion=1.0.0 packaging\installer_win.iss
```

## 4. Cloud Gateway (License + VLM Proxy + Alerting + Update Manifest)
```bash
export UPSTREAM_BASE_URL="https://.../compatible-mode/v1"
export UPSTREAM_API_KEY="sk-..."
export CLIENT_TOKENS="cust_001_token"
export ALERT_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/..."
uvicorn gateway.cloud_gateway:app --host 0.0.0.0 --port 9000
```
