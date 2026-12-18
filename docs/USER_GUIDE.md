# SegLabel 详细使用文档

本文档涵盖 **SegLabel**（基于 BiRefNet + 物理光强半峰去泛光定边的高精度实例分割与视频连续推理 Web 服务）的环境部署、模型下载、多数据源导入、三步标注流程、视频连续推理验证、YOLO-seg 导出与常见问题排查。

---

## 目录

1. [环境准备与安装](#1-环境准备与安装)
2. [BiRefNet 模型下载指南](#2-birefnet-模型下载指南)
3. [启动 Web 服务与配置参数](#3-启动-web-服务与配置参数)
4. [六种数据源导入与多用户隔离机制](#4-六种数据源导入与多用户隔离机制)
5. [图片标注三步高效工作流与一键批量标注](#5-图片标注三步高效工作流与一键批量标注)
6. [去泛光物理半峰定边（Optical FWHM）调参指南](#6-去泛光物理半峰定边optical-fwhm调参指南)
7. [视频连续推理与可视化下载](#7-视频连续推理与可视化下载)
8. [导出 YOLO-seg 数据集与训练示例](#8-导出-yolo-seg-数据集与训练示例)
9. [视角操控与快捷键速查表](#9-视角操控与快捷键速查表)
10. [常见问题（FAQ）](#10-常见问题faq)

---

## 1. 环境准备与安装

### 系统要求
- **操作系统**：Linux（推荐 Ubuntu 20.04+），亦兼容 macOS / Windows WSL2
- **Python**：`>= 3.10`
- **硬件**：推荐 NVIDIA GPU（`BiRefNet_HR` `2048×2048` FP16 模式峰值显存约 `5.0 GB`，RTX 4090 实测约 `201 ms/张` / `~5 FPS`；FP32 模式约 `10.0 GB` / `~2 FPS`），也支持纯 CPU 模式

### 安装依赖

```bash
# 1. 安装 PyTorch（请按本机 CUDA 版本调整官方源，例如 cu121 / cu124）
pip install torch torchvision

# 2. 以可编辑模式安装本项目及其全部依赖
pip install -e .

# 或者仅安装运行依赖（无需 editable install，配合 PYTHONPATH=src 启动）
pip install fastapi "uvicorn[standard]" python-multipart pydantic numpy opencv-python pillow transformers huggingface-hub
```

---

## 2. BiRefNet 模型下载指南

本服务默认使用官方高分辨率通用分割模型 **`ZhengPeng7/BiRefNet_HR`**（`2048×2048` 原生分辨率，对小目标、运动模糊与暗场边缘锐度显著优于 `1024×1024` 版本），默认从本地目录 `models/birefnet_hr/` 离线加载（不会在推理时联网）。若目录不存在则自动回退到 `models/birefnet/`（`1024×1024`）。

### 官方链接
- **Hugging Face 模型主页（推荐 HR 版）**：https://huggingface.co/ZhengPeng7/BiRefNet_HR
- **国内高速镜像主页（推荐 HR 版）**：https://hf-mirror.com/ZhengPeng7/BiRefNet_HR
- **旧版 1024 通用模型**：https://hf-mirror.com/ZhengPeng7/BiRefNet
- **GitHub 官方代码库**：https://github.com/ZhengPeng7/BiRefNet
- **论文（CAAI AIR 2024）**：https://arxiv.org/abs/2401.03407

### 方式 A：使用项目内置脚本一键下载（推荐）

```bash
# 国内网络环境（使用 hf-mirror 镜像下载 BiRefNet_HR）
./scripts/download_model.sh --mirror

# 国际网络环境（HuggingFace 官方源）
./scripts/download_model.sh

# 如需下载旧版 1024×1024 模型（models/birefnet/）
./scripts/download_model.sh --v1 --mirror
```

### 方式 B：使用 `huggingface-cli` 命令行下载

```bash
# 如需国内镜像，先设置环境变量：
export HF_ENDPOINT=https://hf-mirror.com

huggingface-cli download ZhengPeng7/BiRefNet_HR --local-dir models/birefnet_hr
```

### 方式 C：使用 Python `huggingface_hub` 下载

```python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国际网络可删去此行

from huggingface_hub import snapshot_download
snapshot_download(repo_id="ZhengPeng7/BiRefNet_HR", local_dir="models/birefnet_hr")
```

### 方式 D：使用 `git lfs` 克隆

```bash
git lfs install
git clone https://hf-mirror.com/ZhengPeng7/BiRefNet_HR models/birefnet_hr
# 或官方源：
# git clone https://huggingface.co/ZhengPeng7/BiRefNet_HR models/birefnet_hr
```

### 权重目录完整性校验

下载完成后，确认 `models/birefnet_hr/` 目录下至少包含以下核心文件：
- `model.safetensors`（核心模型权重，约 424 MB）
- `config.json`
- `birefnet.py`
- `BiRefNet_config.py`

> 如将模型存放在其他路径或切换回旧版 `models/birefnet`，启动时通过 `--weights /path/to/model` 或环境变量 `SEGLABEL_WEIGHTS_DIR` 指定即可；引擎会自动根据模型目录/配置匹配 `2048×2048` 或 `1024×1024` 分辨率。

---

## 3. 启动 Web 服务与配置参数

服务采用**零目录参数启动**设计，无需在命令行指定数据集目录：

```bash
# 方式 1：一键脚本启动（默认监听 0.0.0.0:8765）
./scripts/serve.sh

# 方式 2：Python 模块启动（支持自定义端口、精度、路径）
PYTHONPATH=src python3 -m seglabel --port 8765

# 方式 3：Uvicorn 直接启动（适合生产 / systemd / Docker）
PYTHONPATH=src uvicorn seglabel.main:app --host 0.0.0.0 --port 8765
```

### 命令行与环境变量配置

| CLI 参数 | 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--host` | `SEGLABEL_HOST` | `0.0.0.0` | 监听地址 |
| `--port` | `SEGLABEL_PORT` | `8765` | 监听端口 |
| `--weights` | `SEGLABEL_WEIGHTS_DIR` | `models/birefnet_hr` | BiRefNet 本地权重目录（不存在时自动回退 `models/birefnet`） |
| `--input-size` | `SEGLABEL_INPUT_SIZE` | 自动识别 | 推理输入边长（`BiRefNet_HR` 自动 `2048`，旧版自动 `1024`） |
| `--workspace` | `SEGLABEL_WORKSPACE_DIR` | `workspace` | 运行时缓存、标注、上传与导出目录 |
| `--device` | `SEGLABEL_DEVICE` | `auto` | 推理设备：`auto` / `cuda:0` / `cpu` |
| `--half` / `--fp32` | `SEGLABEL_HALF` | `HR` 默认 `true` | `BiRefNet_HR` 默认启用 FP16（5.0 GB 显存，IoU 0.968）；传 `--fp32` 可强制 FP32 全精度 |

### 远程服务器访问（SSH 端口转发）

如果在远程 GPU 服务器运行，本地电脑终端执行：

```bash
ssh -L 8765:127.0.0.1:8765 <用户名>@<服务器IP>
```

然后在本地浏览器打开 `http://127.0.0.1:8765` 即可流畅使用。

---

## 4. 六种数据源导入与多用户隔离机制

打开 Web 界面后，点击顶部右侧 **「导入数据源」**（或空状态引导按钮），支持以下 6 种导入方式：

| 类别 | 导入方式 | 操作路径 | 说明 |
| :--- | :--- | :--- | :--- |
| **图片** | 本地图片目录 | 本地路径导入 → 粘贴目录路径 | 自动递归扫描目录图片，独立建立项目缓存与标注 |
| **图片** | 本地单张图片 | 本地路径导入 → 粘贴图片文件路径 | 直接加载单张图进行分割测试与效果图下载 |
| **图片** | 浏览器上传图片 | 浏览器上传 → 拖拽/选择单张或多张图 | 保存至 `workspace/uploads/images/` 并立即进入标注 |
| **视频** | 本地视频目录 | 本地路径导入 → 粘贴视频目录路径 | 自动发现目录下所有视频并切换至「视频推理」工作台 |
| **视频** | 本地单个视频 | 本地路径导入 → 粘贴视频文件路径 | 自动解析分辨率/帧率/总帧数，切换至「视频推理」 |
| **视频** | 浏览器上传视频 | 浏览器上传 → 拖拽/选择视频文件 | 保存至 `workspace/uploads/videos/` 并切换至「视频推理」 |

> **快捷路径**：弹窗下方会自动列出 `data/images`、`data/videos` 以及最近打开过的历史路径，点击即可一键导入。

![导入数据源弹窗](assets/01_welcome_import.png)

### 切换目录与自动持久化
- **如何切换目录**：点击顶栏右侧带绿点的数据源胶囊（例如 `● images (5250)`）打开导入弹窗，粘贴新路径或点击下方「快捷路径 & 最近打开」即可切换。每个目录按路径哈希独立保存于 `projects/<目录名_hash>/`，来回切换不会覆盖或丢失原有标注。
- **自动保存与重启恢复**：每次归类、删除、合并、拖点或画笔编辑后 250ms 自动原子落盘，按 `Enter`（确认）或 `N`（空图）立即落盘；服务重启或重新打开浏览器后，会自动恢复你上次打开的数据源和全部已标标注。

### 多人同时使用与隔离机制
SegLabel 支持团队多人同时访问同一台 GPU 服务器并严格隔离数据：
1. **单份 GPU 模型共享**：后端全局只加载 1 份 BiRefNet 权重，通过线程安全锁串行调度多用户的 GPU 推理请求（包括 FP32 / FP16 混用），不会重复占用显存。
2. **全数据按用户空间严格隔离**：
   - 每个新浏览器打开页面时，前端会自动生成独立标识（如 `user_a3f8c1`）并保存在 `localStorage`，所有 API 请求自动携带请求头 `X-User-Id`（图片和下载链接自动附带 `?user_id=`）。
   - 点击顶栏右侧 **「用户: xxx」** 胶囊：
     - **重命名当前空间**：可将随机生成的 `user_a3f8c1` 直接改名为固定用户名（如 `zhangsan`、`alice`），**自动保留当前全部已标数据、概率缓存与上传文件**（不会覆盖已有同名用户）；
     - **切换空间**：换浏览器或换电脑打开后，输入自己的用户名（或在下方「服务器已有用户空间」列表中直接点击）即可无缝继续标注自己的数据集。
   - 服务端目录隔离结构如下：
     ```text
     workspace/users/
     ├── alice/
     │   ├── state.json            # 记录上次激活目录与历史路径
     │   ├── projects/<dir_hash>/  # 独立类别配置、FWHM 参数、prob_cache/、annotations/
     │   ├── uploads/              # 独立上传的图片与视频
     │   ├── video_jobs/           # 独立视频连续推理任务与 MP4 输出
     │   └── exports/              # 独立 YOLO-seg 导出目录与 ZIP 下载包（跨用户不可访问）
     └── bob/
         └── ...
     ```
3. **多人标同一张图会冲突吗？**
   - **不同用户空间（默认）**：**完全不会冲突**。即便 `alice` 和 `bob` 同时导入同一目录并同时打开 `output_000000.jpg`，两人的标注分别写入各自空间，互不覆盖。
   - **同一用户空间**：如果两人手动切到同一个 `user_id` 同时改同一张图，以最后保存者为准（last-write-wins）。团队协作建议每人使用自己的名字按图片区间分工（如 `alice` 标 `0~2500`，`bob` 标 `2500~5250`）。

---

## 5. 图片标注三步高效工作流与一键批量标注

### 第 1 步：模型预分割、参数锁定与一键批量标注
1. 点击顶栏右侧「配置」自定义类别名称与颜色（默认提供 **8 个类别 `class_0` ~ `class_7`**，支持快捷键 `1`–`8`，也可自由增删）。
2. 在第一张典型图上点击 **「分割当前图 (`I`)」**。
3. 调节 **去泛光半峰比例 FWHM**（建议 `0.40 ~ 0.50`）和 **色域预筛**（例如蓝色发光目标选「仅蓝色系」即可过滤背景黄色大屏与白色干扰）。
4. 展开「高级算法参数」点击 **「锁定为全局默认」**，确保整个数据集使用完全一致的物理定边标准。
5. 根据需求选择两种批量方式：
   - **仅批量预分割（推荐多类别精筛）**：点击 **「批量处理」**，选择「仅未分割的图片」在后台跑完 BiRefNet 预分割并缓存全部软概率图；后续若调整 FWHM 或色域预筛，选「已缓存图片统一重算去泛光边缘（纯 CPU）」即可秒级刷新。
   - **一键批量标注全部图片（最高效）**：点击右侧 **「一键批量标注全部图片」**，弹窗自动预设为 `全部图片` + `一键自动归类并确认` + `跳过已人工确认图片`；确认默认归属类别后点击「开始后台处理」，后台会自动把所有未确认图片分割、归类并标为 `done`（无目标暗帧自动标为 `empty`），且**绝不覆盖已经人工确认过的图片**。

### 第 2 步：极速筛选、归类与合并
推荐以下两种筛选方式：
- **快筛模式（最快，推荐）**：
  1. 点击画布上方工具条的 **「快筛 (`W`)」**；
  2. 按 `1` 选中类别 0，左键单击所有属于类别 0 的轮廓 → 立即转为「已确认」；
  3. 按 `2` 选中类别 1，左键单击所有属于类别 1 的轮廓；
  4. 右键单击可立即删除多余轮廓，或按 `C`（点击 **「清未选候选」**）一键清除剩余所有未归类的灰色/橙色干扰轮廓；
  5. 按 **`Enter`** 保存确认并自动跳转下一张（无目标的暗帧/干扰帧按 **`N`** 标记为负样本空图）。
- **框选反删模式**：
  1. 在 **「选择 (`Q`)」** 模式下框选或 `Shift+左键` 多选需要保留的轮廓；
  2. 点击右侧 **「仅保留选中」** 一键删除其余所有干扰轮廓；
  3. 按 `1` / `2`（或直接点击右上角类别卡片）归类确认。
- **多组件合并**：
  - 若同一目标在分割后被拆成多块，在「选择」模式下多选后按 **`M`**（**紧致合并**，MST 细桥贴合原始轮廓）或点击 **「凸包」** 合并为单一外轮廓。

### 第 3 步：极少数异常帧高精度微调
绝大多数帧在 FWHM 亚像素定边后无需手工改点；针对小目标漏检或特殊遮挡帧，提供以下工具：
- **局部 ROI 高清重跑 (`R`)**：框选小目标/漏检区域 → 后端带上下文裁剪原图以当前模型原生高清分辨率（默认 `2048×2048`）重跑 BiRefNet → 顶部浮层实时拖动 `粗阈值` 与 `FWHM` 滑块预览 → 按 `Enter` 确认添加。
- **画笔 / 橡皮 (`B` / `E`)**：用 `[` 和 `]` 调节笔刷半径；对选中实例补涂或擦除，**橡皮擦穿粘连目标时会自动拆分为两个独立实例**；未选中实例时画笔可直接绘制新实例。
- **顶点微调 (`V`)**：滚轮无级放大至 2500% 查看单像素边界，拖拽顶点移动、双击边插入顶点、右键删除顶点。
- **手绘多边形 (`P`)**：逐点绘制，双击或按 `Enter` 闭合，`Backspace` 撤回上一个点。
- **下载可视化效果图**：点击工具条 **「下载效果图」** 导出当前图片的高清抗锯齿叠加 PNG。

### 完整标注界面示例
下图展示了导入 5,250 张图片后，对 `output_000000.jpg` 开启「仅蓝色系」预筛 + `FWHM = 0.45` 定边并完成 `target_ring`（类别 0，绿）与 `rune_part`（类别 1，蓝）归类后的实际效果：

![图片标注工作台示例](assets/02_image_studio.png)

---

## 6. 去泛光物理半峰定边（Optical FWHM）调参指南

针对暗场发光目标（如 LED 灯条、能量机关靶心、反光标识等），传统分割容易把外围光学泛光（Bloom）包含进轮廓，且人工拖点难以保证跨帧一致性。

SegLabel 在 [mask_ops.py](file:///home/yhnie/auto_label/src/seglabel/vision/mask_ops.py) 内置了 **法线射线物理半峰定边（Normal-Ray Optical FWHM）**：
1. **反 sRGB 线性化**：将图像通过 $\gamma = 2.2$ 转回 Rec.709 线性物理光强场，消除 sRGB 暗部非线性拉伸对低亮光晕的放大效应；
2. **法线亚像素半峰定位**：沿 BiRefNet 初始外轮廓内法线以 `0.25 px` 步长搜索，定位首次穿过 $\alpha \cdot L_{\text{peak}}$ 的物理边界；对环形目标仅锁定外环首个峰值，并在模糊缺口处通过闭合周期插值桥接，**严防轮廓裂开漏入中空内部**；
3. **4× 亚像素零自交外轮廓**：自动对齐 HTML5 Canvas 与 YOLO 归一化坐标系的像素中心（消除 0.5 px 偏移），默认 `ε = 0.25 px` 保留高密度精确轮廓点。

**建议参数**：
- 暗场强泛光发光体：`定边算法 = FWHM`，`FWHM = 0.45 ~ 0.55`，`ε = 0.20 ~ 0.25`
- 轻度泛光/弱光目标：`FWHM = 0.35 ~ 0.45`
- 普通自然光非发光目标：可切换为 `传统梯度吸附 (Sobel)` 或 `关闭`

### 去泛光定边前后放大对比示例
可以看到在小尺寸发光体（23×22 px `R`）和环形靶心（92×92 px）上，Optical FWHM 相比传统 Sobel + `ε=1.0` 彻底去除了外围蓝色光晕，并将轮廓点密度提升至亚像素级贴边：

![Optical FWHM 放大对比](assets/05_fwhm_comparison.png)

---

## 7. 视频连续推理与可视化下载

切换到顶栏 **「视频推理」** 工作台：
1. 点击 `+ 导入/上传` 导入本地视频文件、视频目录或浏览器上传视频；
2. 在左侧选中视频，配置推理参数：
   - **最大帧数**：建议先填 `150` 快速验证前 150 帧的连续分割效果，确认满意后留空跑全片；
   - **抽帧步长（stride）**：`1` 为逐帧推理，`2` 为隔帧推理；
   - **FWHM 比例 / 色域预筛**：与图片标注保持完全一致的去泛光算法；
3. 点击 **「开始连续推理」**，右侧实时展示当前推理帧与处理速度（FPS）；
4. 推理完成后支持：
   - **播放 / 暂停 / 逐帧步进 / 进度条拖拽**：逐帧检查边缘抖动与去泛光一致性；
   - **下载可视化视频 (MP4)**：导出带抗锯齿轮廓、半透明填充与帧号 HUD 的完整可视化视频；
   - **下载当前帧 (PNG)**：导出当前预览帧图像；
   - **抽当前帧去精标**：直接将该帧原图发送到「图片标注」工作区进行精标。

### 视频连续推理界面示例
下图为导入 `output.avi` 并执行 `FWHM = 0.45` 连续推理后的预览画面（含帧号、实例数 HUD 与底部逐帧拖拽播放条）：

![视频连续推理工作台](assets/04_video_studio.png)

---

## 8. 导出 YOLO-seg 数据集与训练示例

点击顶栏 **「导出 YOLO」**，配置验证集比例（`val_ratio`）、随机种子及是否复制原图（默认软链接以节省磁盘）。

导出目录结构（默认位于 `workspace/exports/yolo_<项目名>/`）：

```text
yolo_<dataset>/
├── data.yaml
├── classes.txt
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/*.txt   # 每行: <class_id> <x1> <y1> <x2> <y2> ... (归一化到 [0, 1])
    └── val/*.txt     # 负样本空图对应空 .txt 文件
```

> 导出**默认不是导出全部图片**，而是**仅导出状态为「已确认 (`done`)」和「空图 (`empty`)」的图片**（以及图片内状态为「已确认 (`accepted`)」的实例），未确认的图片与未筛选的灰色候选均自动跳过。如需远程下载，导出完成后可直接点击弹窗中的 **「下载 ZIP 压缩包」**。

![YOLO-seg 导出与 ZIP 下载弹窗](assets/03_export_yolo.png)

### 导出文件内容示例

**`data.yaml`**
```yaml
path: /home/yhnie/auto_label/workspace/users/demo/exports/yolo_images_dba7447d9e
train: images/train
val: images/val
names:
  0: target_ring
  1: rune_part
```

**`classes.txt`**
```text
target_ring
rune_part
```

**`labels/train/output_000000.txt`**（单行闭合外轮廓，归一化 `[0, 1]`）
```text
0 0.237153 0.179861 0.241319 0.180093 0.245486 0.181944 ...
1 0.386111 0.270370 0.388194 0.268519 0.391667 0.268981 ...
```

### API 脚本调用示例（支持 `X-User-Id` 多用户隔离）

```bash
# 1. 导入视频目录并启动前 100 帧连续推理
curl -X POST http://127.0.0.1:8765/api/v1/sources/import-path \
  -H "Content-Type: application/json" -H "X-User-Id: bob" \
  -d '{"path": "/home/yhnie/auto_label/data/videos"}'

# 2. 查看当前用户工作区状态与统计
curl -H "X-User-Id: bob" http://127.0.0.1:8765/api/v1/project

# 3. 导出 YOLO-seg 并下载 ZIP 压缩包
curl -X POST http://127.0.0.1:8765/api/v1/export/yolo \
  -H "Content-Type: application/json" -H "X-User-Id: alice" \
  -d '{"val_ratio": 0.2, "seed": 42}'
```

### 多人同时使用与工作空间隔离
- 每次在新浏览器打开页面时，前端会自动分配独立的随机用户标识（如 `user_a3f8c1`），所有请求均通过 `X-User-Id` / `user_id` 隔离到独立的服务器目录 `workspace/users/<user_id>/`。
- 点击顶栏右侧 **「用户: xxx」** 胶囊，可自定义固定用户名（例如 `alice`、`bob`）或切换回自己已有的工作空间；多人同时标注同一服务器目录、同时运行视频/图片推理均**共享同一份 GPU 模型显存且数据完全互不干扰**。

使用 Ultralytics YOLO 直接训练示例：

```bash
yolo segment train data=workspace/exports/yolo_<项目名>/data.yaml model=yolo11s-seg.pt imgsz=640 epochs=100
```

---

## 9. 视角操控与快捷键速查表

### 视角平移与放大聚焦操作
- **平移视角**：任意工具下**右键按住拖动（>4px）**、触控板**双指滑动**、**抓手工具 (`G`)**、**中键拖动** 或 **`空格+左键`**；右下角悬浮条可一键切换 `手势: 自动 / 触控板 / 鼠标`。
- **平滑缩放**：触控板**双指捏合**、**`Ctrl/Cmd+滚轮`**、普通**鼠标滚轮**，或使用右下角悬浮条 `−` / `100%` / `+` 及快捷键 `+` / `-` / `0`。
- **一键聚焦目标**：按 **`Z`** 聚焦到当前选中实例（无选中时在 4× 放大光标处与适应全图间切换）；**双击画布目标**或**双击右侧实例列表项**同样直接平滑居中放大；双击空白处复位全图。
- **导航缩略图（Minimap）**：放大倍数超过适应窗口 1.25× 时，画布左下角自动浮现带视野框的缩略图，点击或拖动即可快速跳转至图像任意位置。

| 快捷键 | 功能 | 快捷键 | 功能 |
| :--- | :--- | :--- | :--- |
| `Q` / `G` | 选择框选 / 抓手平移模式 | `1`–`8` | 切换类别（有选中时直接归类） |
| `W` | 快筛模式（左键归类，右键短按删除） | `M` | 紧致合并多个选中实例 |
| `R` | 局部 ROI 框选重跑 BiRefNet | `C` | 清空所有未归类候选轮廓 |
| `V` | 多边形顶点拖拽/双击加点/右键短按删点 | `Delete` / `X` | 删除当前选中实例 |
| `B` / `E` | 画笔补全 / 橡皮擦除 | `[` / `]` | 减小 / 增大画笔半径 |
| `P` | 手绘多边形 | `H` / `T` | 切换热力图 / 显示隐藏候选 |
| `I` | 分割当前图片 | `F` / `Z` | 适应窗口 / 平滑聚焦目标 |
| `A` / `D` | 上一张 / 下一张图片 | `+` / `-` / `0` | 放大 / 缩小 / 100% 原图比例 |
| `N` | 标记为空图（负样本）并下一张 | `Enter` | 确认当前图并自动切下一张 |
| `Ctrl+Z` / `Ctrl+Y` | 撤销 / 重做 | `右键拖动` / `双指` | 平移画布视角 |

---

## 10. 常见问题（FAQ）

**Q1：启动后提示权重不存在怎么办？**  
请参考第 2 节执行 `./scripts/download_model.sh --mirror`，或通过 `--weights /你的权重目录` 指定包含 `model.safetensors` 的路径。

**Q2：为什么导出 YOLO 时提示「没有可导出的已确认图片」？**  
为了防止未审核的候选框污染训练集，导出默认只包含你按过 `Enter`（确认）或 `N`（空图）的图片。如需导出尚未点确认但已归类部分实例的图片，可在导出弹窗勾选「包含未点确认但已有已接受实例的图片」。

**Q3：标注数据保存在哪里？切换目录会丢失吗？**  
不会。每个导入的数据源会按路径哈希独立保存在 `workspace/projects/<名称_hash>/` 中，切换其他目录或重新打开同一目录都会自动恢复全部标注与概率缓存。

**Q4：显存不足（OOM）怎么办？**  
在批量处理或视频推理配置中确认推理精度为 `FP16 快速（推荐）` 并将 `Batch Size` 设为 `1` 或 `2`（`BiRefNet_HR` 引擎内部也会自动做安全微批切分）；若显存低于 6 GB，可启动时通过 `--weights models/birefnet --input-size 1024 --half` 切换至轻量 1024 分辨率。
