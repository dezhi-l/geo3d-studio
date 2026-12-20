# -*- mode: python ; coding: utf-8 -*-
"""Unified Cross-Platform PyInstaller `onedir` Spec for CityDino3D (Windows x64 + macOS arm64).

Build locally:
  pyinstaller packaging/citydino3d.spec --noconfirm --clean

Output:
  - Windows: dist/CityDino3D/CityDino3D.exe  (then wrap with Inno Setup -> Setup.exe)
  - macOS  : dist/CityDino3D.app             (then wrap with hdiutil -> .dmg)

Note: Model weights (`weights/*.pt`) are intentionally kept OUTSIDE the binary bundle so
they can be updated silently via `%LOCALAPPDATA%/CityDino3D/models` without reinstalling!
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

REPO = Path(SPECPATH).resolve().parent

hidden = (
    collect_submodules("uvicorn")
    + collect_submodules("fastapi")
    + collect_submodules("starlette")
    + collect_submodules("shapely")
    + collect_submodules("pyproj")
    + [
        "app.server",
        "app.jobs",
        "app.model_manager",
        "app.platform_paths",
        "pipeline.device_utils",
        "pipeline.kippi_vectorize",
        "pipeline.wall_snap_multilabel",
        "pipeline.onnx_infer",
        "pipeline.obj_facade_renderer",
        "pipeline.vlm_reviewer",
        "pipeline.qc_and_height",
        "pipeline.dual_field_fpn",
        "onnxruntime",
        "psutil",
        "torch",
    ]
)

datas = [
    (str(REPO / "app" / "web"), "app/web"),
    (str(REPO / "scripts" / "run_vlm_review.py"), "scripts"),
    (str(REPO / "run_v81_kippi.py"), "."),
] + collect_data_files("pyproj") + collect_data_files("shapely")

excludes = [
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
    "matplotlib",
    "mpl_toolkits",
    "fontTools",
    "kiwisolver",
    "contourpy",
    "sympy",
    "networkx",
    "timm",
    "huggingface_hub",
    "safetensors",
    "tensorboard",
    "triton",
    "torch.testing",
    "torch._inductor",
    "torch.distributed",
    "torch.onnx",
    "torch.autograd.profiler",
    "scipy.tests",
    "PIL.ImageTk",
    "unittest",
    "pydoc",
    "doctest",
]

block_cipher = None

a = Analysis(
    [str(REPO / "app" / "desktop_launcher.py")],
    pathex=[str(REPO)],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CityDino3D",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Keep UPX off to minimize Windows Defender false positives
    console=(sys.platform != "darwin"),
    disable_windowed_traceback=False,
    target_arch=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="CityDino3D",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="CityDino3D.app",
        bundle_identifier="com.citydino3d.workbench",
        info_plist={
            "CFBundleShortVersionString": "0.9.4",
            "NSHighResolutionCapable": True,
        },
    )
