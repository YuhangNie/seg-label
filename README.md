# SegLabel · BiRefNet 高精度实例分割与视频推理服务

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Studio-059669.svg)](https://fastapi.tiangolo.com/)
[![Model: BiRefNet](https://img.shields.io/badge/Model-ZhengPeng7%2FBiRefNet-f59e0b.svg)](https://huggingface.co/ZhengPeng7/BiRefNet)

**SegLabel** 是一个面向高精度实例分割任务设计的工程化 Web 标注与视频连续推理平台。它以 **BiRefNet** 作为高精度前景分割基座，结合 **物理光强半峰去泛光定边（Optical FWHM）+ 4× 亚像素外轮廓提取** 算法，解决暗场发光目标的泛光虚胖与跨帧标注一致性难题，并支持一键导出标准 **Ultralytics YOLO-seg** 数据集。

> 详细图文流程、调参指南与快捷键速查请参阅完整文档：**[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**。

---

## 核心特性

- **零参数启动 & 六种数据源动态导入**：启动服务无需命令行传目录，直接在 Web 界面导入 **本地图片目录 / 单张图片路径 / 视频目录 / 单个视频路径**，或 **浏览器拖拽上传图片与视频**。
- **多人并发严格隔离**：共享单份 GPU BiRefNet 模型（线程安全推理锁，不重复占显存），按用户标识 `X-User-Id` 将各自的数据导入、上传文件、概率缓存、标注、批量任务、视频任务与导出完全隔离在 `workspace/users/<user_id>/` 中，多人同时标注同一目录也互不干扰。
- **去泛光物理半峰定边（Optical FWHM）**：反 sRGB 线性化物理光强 + 沿轮廓内法线 `0.25 px` 亚像素半峰定位 + 4× 亚像素零自交外轮廓，彻底消除泛光虚胖与人工拖点不一致性；环形目标自动防穿环闭合。
- **高效率标注体验**：
  - **色域预筛**（自动滤除背景大屏与杂光干扰）；
  - **快筛模式 (`W`)**、**仅保留选中**、**清未选候选 (`C`)**、**紧致合并 (`M`) / 凸包合并**；
  - **局部 ROI 高清重跑 (`R`)**（对小目标/漏检区裁剪原图 1024×1024 高分辨率补割，支持实时调 FWHM 滑块）；
  - **画笔/橡皮 (`B`/`E`，擦断自动拆分)** 与 **2500% 像素级顶点微调 (`V`)**。
- **视频连续推理工作台**：支持视频批量连续推理、实时预览、完成后浏览器内连续播放与逐帧检视、**下载可视化视频 (MP4)**、**下载当前帧 (PNG)** 以及 **抽帧送回图片标注工作区精标**。
- **标准 YOLO-seg 导出**：一键生成 `images/train|val`、`labels/train|val/*.txt`（归一化单闭合外轮廓，负样本输出空 `.txt`）、`classes.txt` 与 `data.yaml`，支持软链接节省磁盘空间。

---

## 工程目录结构

```text
.
├── pyproject.toml                  # PEP 621 标准项目元数据与依赖配置
├── README.md                       # 项目说明
├── docs/
│   └── USER_GUIDE.md               # 详细使用文档、调参指南与 FAQ
├── scripts/
│   ├── download_model.sh           # 一键下载 BiRefNet 模型权重（支持国内镜像）
│   └── serve.sh                    # 一键启动 Web 服务脚本
├── models/
│   └── birefnet/                   # BiRefNet 本地权重目录（不纳入 git 追踪）
├── data/                           # 本地数据集目录（可选，不纳入 git 追踪）
│   ├── images/
│   └── videos/
├── workspace/                      # 运行时缓存、标注、上传、视频任务与导出目录
├── src/seglabel/                   # 严格分层 src 布局
│   ├── __main__.py                 # `python3 -m seglabel` 入口
│   ├── main.py                     # FastAPI 应用工厂与 lifespan 管理
│   ├── core/                       # 集中配置与日志
│   ├── schemas/                    # Pydantic DTO（dataset / segmentation / video）
│   ├── vision/                     # BiRefNet 推理引擎、去泛光 FWHM 算子、可视化渲染器
│   ├── services/                   # 工作区服务、后台批量分割、视频连续推理服务
│   ├── api/v1/                     # REST API v1 分层路由与依赖注入
│   └── web/                        # 极简亮色主题 Web 前端（图片标注 + 视频推理）
└── tests/
    └── test_api.py                 # 端到端集成测试
```

---

## 快速开始

### 1. 安装依赖

```bash
# 按本机 CUDA 版本安装 PyTorch
pip install torch torchvision

# 安装本项目依赖（推荐可编辑安装）
pip install -e .
```

### 2. 下载 BiRefNet 模型权重

模型来源于官方仓库 **[ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet)**（国内镜像：[hf-mirror.com/ZhengPeng7/BiRefNet](https://hf-mirror.com/ZhengPeng7/BiRefNet)），需放置于 `models/birefnet/` 目录下。

**方式一：使用内置脚本一键下载（推荐）**
```bash
# 国内网络（自动使用 https://hf-mirror.com 镜像）
./scripts/download_model.sh --mirror

# 国际网络（HuggingFace 官方源）
./scripts/download_model.sh
```

**方式二：使用 `huggingface-cli` 下载**
```bash
export HF_ENDPOINT=https://hf-mirror.com   # 国际网络可忽略此行
huggingface-cli download ZhengPeng7/BiRefNet --local-dir models/birefnet
```

**方式三：使用 `git lfs` 克隆**
```bash
git lfs install
git clone https://hf-mirror.com/ZhengPeng7/BiRefNet models/birefnet
```

下载完成后确认 `models/birefnet/model.safetensors`、`config.json`、`birefnet.py`、`BiRefNet_config.py` 均已就位。

### 3. 启动 Web 服务

无需传入目录参数，直接启动：

```bash
./scripts/serve.sh
# 或指定端口 / FP16
PYTHONPATH=src python3 -m seglabel --port 8765
# 或通过 uvicorn
PYTHONPATH=src uvicorn seglabel.main:app --host 0.0.0.0 --port 8765
```

浏览器访问 `http://127.0.0.1:8765`（远程服务器可通过 `ssh -L 8765:127.0.0.1:8765 user@host` 转发端口）。

---

## REST API 概览（`/api/v1`）

启动服务后可访问 `http://127.0.0.1:8765/docs` 查看完整交互式 Swagger 文档：

| 分组 | 核心端点 | 说明 |
| :--- | :--- | :--- |
| 系统 | `GET /api/v1/health`, `GET /api/v1/project` | 健康检查、设备信息、当前工作区状态与快捷路径 |
| 数据源 | `POST /api/v1/sources/import-path`, `upload-images`, `upload-video` | 本地路径自动识别导入、浏览器上传图片/视频 |
| 图片与标注 | `GET /api/v1/images`, `GET /api/v1/images/visualize`, `PUT /api/v1/annotations`, `POST /api/v1/export/yolo` | 分页列表、下载可视化 PNG、保存标注、导出 YOLO-seg |
| 分割与算子 | `POST /api/v1/segment/single`, `rethreshold`, `batch/start`, `ops/roi-infer`, `ops/merge`, `ops/brush`, `ops/edge-snap` | BiRefNet 推理、毫秒级重阈值、后台批量、ROI 重跑与几何微调 |
| 视频推理 | `GET /api/v1/videos`, `POST /api/v1/videos/jobs`, `GET .../frame`, `GET .../download`, `POST .../extract-frame` | 视频连续推理任务、逐帧预览、MP4 下载与抽帧精标 |

---

## 运行测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## 致谢

- [BiRefNet (CAAI AIR 2024)](https://github.com/ZhengPeng7/BiRefNet) — *Bilateral Reference for High-Resolution Dichotomous Image Segmentation* ([arXiv:2401.03407](https://arxiv.org/abs/2401.03407))
