# `tin_spt_cad_3d` — Delaunay TIN + 极简 9+4 纯 3D SPT + CGAL/CAD 建筑提取管线

本目录为整理后的**独立干净工程**，仅保留最终定型的核心代码、模型权重与原生 CGAL 二进制，不含任何历史实验脚本。

## 核心技术架构（零 RGB、零 CSF、全纯 3D 几何）
1. **0.25m 减偏移超点图 (`pipeline/tin_hag.py`)**：`float64` 局部减偏移防大坐标精度丢失 → 物理半径截断 8 维无量纲 `pgeof` → `L0 Cut-Pursuit` 超点构图。
2. **Stage-1 + 无参 Delaunay TIN HAG (`pipeline/tin_hag.py`, `pipeline/spt_model.py`)**：极简 `9 节点 + 4 边` 纯几何 SPT 提取地形骨架（最大连通地面过滤自动去屋顶误检）→ `P1(ground)^2` 加权 2.0m 顶点构建 **Delaunay TIN 线性插值 HAG**（`0.018s/块`，彻底消除坡面蓝晕与大屋顶接缝）。
3. **Stage-2 极简 `9+4` SPT + 自适应 Graph-Cut (`pipeline/spt_model.py`)**：仅输入 6 维几何 + 2 维尺度 + `log1p(HAG_TIN)`（无 `z_rel`、无 RGB），30% HAG Dropout 训练，推理接共面等高自适应 3D Graph-Cut，输出标准 **ASPRS LAS 1.2（2=地面、5=植被、6=建筑）**。
4. **3D 高差分层 + MDL-Auto CAD 矢量化 (`pipeline/cad_vectorize.py`)**：自动高差拆层（分离裙房/主楼/附房）→ 正交线网 + 多角度直线 CAD 的最小描述长度（MDL）自动择优，一键输出 **`.gpkg` / `.dxf` / `.geojson`**。
5. **原生 C++ CGAL 6.2.1 KSR 三维核验 (`pipeline/cgal_ksr.py` + `tools/cgal_ksr_verify`)**：可选后置三维实体核验，自动剔除无立面墙体的假建筑误检（如池塘堤坝、平地杂点）。

## 目录结构
```text
tin_spt_cad_3d/
├── README.md
├── pipeline/
│   ├── __init__.py
│   ├── config.py           # 统一路径、场景网格与 1:500 极简 9+4 参数
│   ├── tin_hag.py          # 0.25m 超点图构建 + 连通地面骨架 + Delaunay TIN HAG
│   ├── spt_model.py        # 极简 9+4 纯3D SPT（训练、推理、Graph-Cut、LAS 导出）
│   ├── cad_vectorize.py    # 3D 高度分层 + MDL-Auto CAD 矢量化（GPKG/DXF/GeoJSON）
│   └── cgal_ksr.py         # CGAL 6.2.1 KSR 三维实体核验封装
├── run_train.py            # 入口 1：训练极简 9+4 + Delaunay TIN 模型
├── run_export_las.py       # 入口 2：一键推理点云并导出 ASPRS LAS 1.2
├── run_cad_and_cgal.py     # 入口 3：分类 LAS -> CAD 轮廓 (+ 可选 CGAL KSR 核验)
├── tools/
│   ├── cgal_ksr_verify     # 本机已编译 C++ CGAL 6.2.1 KSR 二进制
│   └── cgal_ksr_verify.cpp # C++ 源码
├── weights/
│   └── spt_modelA_final_9plus4_tin_city_0825.pt   # Model A 联合权重（City + 0825-1）
└── outputs/                # 默认输出目录
```

## 快速运行命令

> **环境说明**：
> - SPT + TIN 推理/训练环境：`/Users/daryl/city_dino_3d/.venv-spt/bin/python`
> - CAD + CGAL 矢量化环境：`/Users/daryl/Documents/bev/.venv/bin/python`

### 1. 点云一键分类（Delaunay TIN + 极简 9+4 SPT → LAS 1.2）
```bash
cd /Users/daryl/city_dino_3d/tin_spt_cad_3d
/Users/daryl/city_dino_3d/.venv-spt/bin/python run_export_las.py \
  --input /Users/daryl/Downloads/0825-1/LAS_0.10m \
  --out-dir outputs/0825-1 \
  --prefix 0825_modelA
```

### 2. 分类 LAS → CAD 轮廓（+ 可选 `--cgal-verify` 三维实体核验）
```bash
cd /Users/daryl/city_dino_3d/tin_spt_cad_3d
/Users/daryl/Documents/bev/.venv/bin/python run_cad_and_cgal.py \
  --las outputs/0825-1/0825_modelA.las \
  --out-dir outputs/0825-1 \
  --prefix 0825_cad \
  --cgal-verify
```

### 3. 重新训练模型（基于已缓存的 0.25m 图）
```bash
cd /Users/daryl/city_dino_3d/tin_spt_cad_3d
/Users/daryl/city_dino_3d/.venv-spt/bin/python run_train.py
```
