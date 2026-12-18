"""CLI 启动入口：支持零参数直接启动 Web 服务。

用法：
  python3 -m seglabel
  python3 -m seglabel --port 8765
  python3 -m seglabel --port 8765 --fp32
  python3 -m seglabel --weights models/birefnet --input-size 1024
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .core.config import Settings
from .main import create_app


def parse_args():
    defaults = Settings()
    p = argparse.ArgumentParser(description="SegLabel · BiRefNet_HR 高精度实例分割与视频推理 Web 服务")
    p.add_argument("--host", default=defaults.host, help=f"监听地址（默认 {defaults.host}）")
    p.add_argument("--port", type=int, default=defaults.port, help=f"监听端口（默认 {defaults.port}）")
    p.add_argument("--weights", type=Path, default=defaults.weights_dir, help="BiRefNet 权重目录（默认 models/birefnet_hr）")
    p.add_argument("--workspace", type=Path, default=defaults.workspace_dir, help="运行时工作区目录")
    p.add_argument("--device", default=defaults.device, help="推理设备: auto / cuda:0 / cpu")
    p.add_argument(
        "--input-size",
        type=int,
        default=defaults.input_size,
        help="推理输入分辨率边长（默认自动识别：BiRefNet_HR=2048，BiRefNet=1024）",
    )
    prec = p.add_mutually_exclusive_group()
    prec.add_argument("--half", dest="half", action="store_true", help="使用 FP16 半精度推理（BiRefNet_HR 默认开启）")
    prec.add_argument("--fp32", dest="half", action="store_false", help="强制使用 FP32 全精度推理")
    p.set_defaults(half=defaults.half)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Settings(
        host=args.host,
        port=args.port,
        weights_dir=args.weights,
        workspace_dir=args.workspace,
        device=args.device,
        input_size=args.input_size,
        half=args.half,
    )
    application = create_app(cfg)
    print(f"\n  SegLabel Web Studio 已启动 -> http://127.0.0.1:{cfg.port}\n", flush=True)
    uvicorn.run(application, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
