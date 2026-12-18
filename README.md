# SegLabel · BiRefNet 高精度实例分割与视频推理服务

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Studio-059669.svg)](https://fastapi.tiangolo.com/)
[![Model: BiRefNet_HR](https://img.shields.io/badge/Model-ZhengPeng7%2FBiRefNet__HR-f59e0b.svg)](https://huggingface.co/ZhengPeng7/BiRefNet_HR)

**SegLabel** 是一个面向高精度实例分割任务设计的工程化 Web 标注与视频连续推理平台。它默认以 **`BiRefNet_HR`（2048×2048 高分辨率通用版）** 作为前景分割基座，结合 **物理光强半峰去泛光定边（Optical FWHM）+ 4× 亚像素外轮廓提取** 算法，解决暗场发光目标的泛光虚胖与跨帧标注一致性难题，并支持多人并发隔离与一键导出标准 **Ultralytics YOLO-seg** 数据集。

> 详细图文操作教程、调参指南、API 示例与快捷键速查请参阅完整文档：**[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**。

---

## 界面预览与算法效果

### 1. 图片高精度标注工作台
亮色极简三栏布局，支持 BiRefNet 自动预分割、去泛光 FWHM 实时调参、色域预筛过滤背景大屏、快筛归类（`W`）、仅保留选中、局部 ROI 高清重跑（`R`）与下载可视化效果图。

![图片标注工作台](docs/assets/02_image_studio.png)

### 2. 去泛光物理半峰定边（Optical FWHM）前后对比
反 sRGB 线性化物理光强 + 沿轮廓法线 0.25 px 亚像素半峰搜索 + 4× 亚像素零自交外轮廓，彻底消除暗场蓝/红泛光虚胖与小目标切角丢点：

<p align="center">
  <img src="docs/assets/05_fwhm_comparison.png" alt="Optical FWHM 去泛光对比" width="760" />
</p>

### 3. 视频连续推理与可视化下载工作台
支持导入本地视频文件、视频目录或浏览器上传，批量连续推理验证跨帧边缘稳定性，支持浏览器内播放、逐帧拖拽、一键下载可视化 MP4 与抽帧送回图片标注精标：

![视频连续推理工作台](docs/assets/04_video_studio.png)

<details>
<summary>点击展开更多界面截图：多源导入弹窗 &amp; YOLO-seg 导出与 ZIP 下载</summary>

#### 零参数启动 · 六种数据源动态导入
![导入数据源弹窗](docs/assets/01_welcome_import.png)

#### 导出 YOLO-seg（仅导出已确认/空图）与一键下载 ZIP
![YOLO-seg 导出弹窗](docs/assets/03_export_yolo.png)

</details>

---

## 核心特性

- **零参数启动 & 六种数据源动态导入**：启动服务无需命令行传目录，直接在 Web 界面导入 **本地图片目录 / 单张图片路径 / 视频目录 / 单个视频路径**，或 **浏览器拖拽上传图片与视频**；支持随时切换目录，关闭或重启服务后自动恢复上次打开的数据源与全部标注。
- **多人并发严格隔离**：共享单份 GPU BiRefNet 模型（线程安全推理锁，不重复占显存），按用户标识 `X-User-Id` 将各自的数据导入、上传文件、概率缓存、标注、批量任务、视频任务与导出完全隔离在 `workspace/users/<user_id>/` 中，多人同时标注同一目录也互不干扰。
- **去泛光物理半峰定边（Optical FWHM）**：反 sRGB 线性化物理光强 + 沿轮廓内法线 `0.25 px` 亚像素半峰定位 + 4× 亚像素零自交外轮廓，彻底消除泛光虚胖与人工拖点不一致性；环形目标自动防穿环闭合。
- **高效率标注与一键全量自动标注**：默认内置 **8 个类别（`class_0` ~ `class_7`，快捷键 `1`–`8`，支持自定义）**；提供 **一键批量标注全部图片**（自动归类并确认、自动跳过已人工确认图片）、色域预筛（一键过滤黄/白大屏干扰）、快筛模式（`W`）、仅保留选中、清未选候选（`C`）、紧致合并（`M`）/ 凸包合并、局部 ROI 高清重跑（`R`）、画笔/橡皮擦断自动拆分（`B`/`E`）与 2500% 像素级顶点微调（`V`）。
- **丝滑视角操控与聚焦**：支持触控板双指平移/捏合缩放与鼠标滚轮平滑缩放自适应、任意工具下**右键按住拖动平移**、抓手工具（`G`）、`Z` 键与双击目标/列表项平滑聚焦放大，以及放大时自动出现的左下角可交互导航缩略图。
- **视频连续推理工作台**：支持连续推理验证稳定性、实时预览与逐帧步进检视、一键下载可视化 MP4 与当前帧 PNG，以及抽帧送回图片工作区精标。
- **标准 YOLO-seg 导出**：默认仅导出已确认与空图负样本，输出 `images/train|val`、`labels/train|val/*.txt`、`classes.txt` 与 `data.yaml`，支持软链接省盘及浏览器一键下载可移植 ZIP 包。

---

## 工程目录结构

```text
.
├── pyproject.toml                  # PEP 621 标准项目元数据与依赖配置
├── README.md                       # 项目说明
├── docs/
│   ├── USER_GUIDE.md               # 详细使用文档、示例、调参指南与 FAQ
│   └── assets/                     # 文档实拍截图与算法对比图
├── scripts/
│   ├── download_model.sh           # 一键下载 BiRefNet 模型权重（支持国内镜像）
│   └── serve.sh                    # 一键启动 Web 服务脚本
├── models/
│   ├── birefnet_hr/                # BiRefNet_HR (2048×2048) 默认本地权重目录（不纳入 git 追踪）
│   └── birefnet/                   # 可选：BiRefNet v1 (1024×1024) 权重目录（不纳入 git 追踪）
├── data/                           # 本地数据集目录（可选，不纳入 git 追踪）
│   ├── images/
│   └── videos/
├── workspace/                      # 运行时按用户隔离的持久化目录（不纳入 git 追踪）
├── src/seglabel/                   # 严格分层 src 布局
│   ├── __main__.py                 # `python3 -m seglabel` 入口
│   ├── main.py                     # FastAPI 应用工厂与 lifespan 管理
│   ├── core/                       # 集中配置与日志
│   ├── schemas/                    # Pydantic DTO（dataset / segmentation / video）
│   ├── vision/                     # BiRefNet 推理引擎、去泛光 FWHM 算子、可视化渲染器
│   ├── services/                   # 工作区服务、后台批量分割、视频连续推理服务
│   ├── api/v1/                     # REST API v1 分层路由与多用户隔离容器
│   └── web/                        # 极简亮色主题 Web 前端（图片标注 + 视频推理）
└── tests/
    └── test_api.py                 # 端到端集成测试（含多用户并发隔离测试）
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

### 2. 下载 BiRefNet_HR 模型权重

默认模型为官方高分辨率通用版 **[ZhengPeng7/BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR)**（国内镜像：[hf-mirror.com/ZhengPeng7/BiRefNet_HR](https://hf-mirror.com/ZhengPeng7/BiRefNet_HR)，原生推理分辨率 `2048×2048`），需放置于 `models/birefnet_hr/` 目录下；亦完全兼容旧版 `ZhengPeng7/BiRefNet`（`models/birefnet/`，`1024×1024`），引擎会根据权重目录自动匹配分辨率。

**方式一：使用内置脚本一键下载（推荐）**
```bash
# 国内网络（自动使用 https://hf-mirror.com 镜像下载 BiRefNet_HR）
./scripts/download_model.sh --mirror

# 国际网络（HuggingFace 官方源）
./scripts/download_model.sh

# 如需下载旧版 1024×1024 模型（models/birefnet/）
./scripts/download_model.sh --v1 --mirror
```

**方式二：使用 `huggingface-cli` 下载**
```bash
export HF_ENDPOINT=https://hf-mirror.com   # 国际网络可忽略此行
huggingface-cli download ZhengPeng7/BiRefNet_HR --local-dir models/birefnet_hr
```

**方式三：使用 `git lfs` 克隆**
```bash
git lfs install
git clone https://hf-mirror.com/ZhengPeng7/BiRefNet_HR models/birefnet_hr
```

下载完成后确认 `models/birefnet_hr/model.safetensors`（约 424 MB）、`config.json`、`birefnet.py`、`BiRefNet_config.py` 均已就位。

### 3. 启动 Web 服务

无需传入目录参数，直接启动（检测到 `models/birefnet_hr/` 时自动使用 **`2048×2048 + FP16`**，RTX 4090 实测约 `201 ms/张` / `5.0 GB` 显存，与 FP32 掩码 IoU 达 `0.968`）：

```bash
./scripts/serve.sh
# 或指定端口 / 强制 FP32 / 切换旧版 1024 模型
PYTHONPATH=src python3 -m seglabel --port 8765
PYTHONPATH=src python3 -m seglabel --port 8765 --fp32
PYTHONPATH=src python3 -m seglabel --port 8765 --weights models/birefnet
# 或通过 uvicorn
PYTHONPATH=src uvicorn seglabel.main:app --host 0.0.0.0 --port 8765
```

浏览器访问 `http://127.0.0.1:8765`（远程服务器可通过 `ssh -L 8765:127.0.0.1:8765 user@host` 转发端口）。

### 4. 多人并发隔离与协作说明

- **共享模型、隔离数据**：后端全局只加载 **1 份 BiRefNet GPU 模型**（推理与 FP32/FP16 切换全程线程安全锁保护），不同用户各自拥有独立目录 `workspace/users/<user_id>/`，互不干扰：
  ```text
  workspace/users/
  ├── alice/
  │   ├── state.json            # 自动记住上次打开的目录，重启/重开无缝恢复
  │   ├── projects/<dir_hash>/  # 独立类别、FWHM 参数、prob_cache/、annotations/
  │   ├── uploads/              # 独立上传的图片/视频
  │   ├── video_jobs/           # 独立视频连续推理结果
  │   └── exports/              # 独立 YOLO 导出目录与 ZIP 包
  └── bob/
      └── ...
  ```
- **不同用户标同一张图会冲突吗？**
  - 使用**不同用户标识**（不同浏览器默认自动分配不同 `user_xxxxxx`，或在顶栏点「用户: xxx」各自填 `alice`、`bob`）：**完全不会冲突**，即使同时导入并标注同一目录的同一张图也完全隔离。
  - 使用**相同用户标识**同时编辑同一张图：采用最后保存覆盖机制（last-write-wins），团队协作建议每人使用独立用户名并按图片索引区间分工，或分目录标注。
- **自动保存与切换目录**：每次编辑后 250ms 自动原子落盘，按 `Enter`/`N` 立即保存确认；点击顶栏数据源胶囊可随时切换其他目录，按路径哈希独立保存，来回切换不会丢失任何标注。

---

## 使用示例

### 示例 1：导出结果格式（YOLO-seg）

导出目录自动生成标准 Ultralytics 格式：

**`data.yaml`**
```yaml
path: /home/yhnie/auto_label/workspace/users/demo/exports/yolo_images_dba7447d9e
train: images/train
val: images/val
names:
  0: target_ring
  1: rune_part
```

**`labels/train/output_000000.txt`**（每行一个闭合外轮廓实例：`class_id x1 y1 x2 y2 ...`，归一化到 `[0, 1]`）
```text
0 0.237153 0.179861 0.241319 0.180093 0.245486 0.181944 ...
0 0.296528 0.417130 0.300694 0.417824 0.305035 0.420139 ...
1 0.386111 0.270370 0.388194 0.268519 0.391667 0.268981 ...
```

直接启动 Ultralytics YOLO 实例分割训练：
```bash
yolo segment train data=workspace/users/demo/exports/yolo_images_xxx/data.yaml model=yolo11s-seg.pt imgsz=640 epochs=100
```

### 示例 2：通过 REST API 自动化调用（支持多用户隔离）

```bash
# 1. 以用户 alice 身份导入图片目录
curl -X POST http://127.0.0.1:8765/api/v1/sources/import-path \
  -H "Content-Type: application/json" \
  -H "X-User-Id: alice" \
  -d '{"path": "/home/yhnie/auto_label/data/images"}'

# 2. 对单张图片执行 BiRefNet + Optical FWHM 去泛光分割 + 蓝色预筛
curl -X POST http://127.0.0.1:8765/api/v1/segment/single \
  -H "Content-Type: application/json" \
  -H "X-User-Id: alice" \
  -d '{"image": "output_000000.jpg", "refine_mode": "fwhm", "fwhm_ratio": 0.45, "color_filter": "blue"}'

# 3. 下载可视化效果图 PNG
curl -o output_000000_seg.png \
  "http://127.0.0.1:8765/api/v1/images/visualize?name=output_000000.jpg&user_id=alice"
```

更多完整交互式 API 文档可在服务启动后访问 `http://127.0.0.1:8765/docs`。

---

## 运行测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## 致谢

- [BiRefNet (CAAI AIR 2024)](https://github.com/ZhengPeng7/BiRefNet) — *Bilateral Reference for High-Resolution Dichotomous Image Segmentation* ([arXiv:2401.03407](https://arxiv.org/abs/2401.03407))
