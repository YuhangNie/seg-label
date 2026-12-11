"""集中式运行配置，支持通过环境变量 SEGLABEL_* 或 CLI 参数覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

DEFAULT_CLASSES: List[Dict[str, object]] = [
    {"id": 0, "name": "class_0", "color": "#10b981"},  # Emerald
    {"id": 1, "name": "class_1", "color": "#2563eb"},  # Royal Blue
    {"id": 2, "name": "class_2", "color": "#f59e0b"},  # Amber
    {"id": 3, "name": "class_3", "color": "#e11d48"},  # Rose
    {"id": 4, "name": "class_4", "color": "#8b5cf6"},  # Violet
    {"id": 5, "name": "class_5", "color": "#06b6d4"},  # Cyan
    {"id": 6, "name": "class_6", "color": "#ea580c"},  # Orange
    {"id": 7, "name": "class_7", "color": "#65a30d"},  # Lime
]


def _default_weights_dir() -> Path:
    env_val = os.getenv("SEGLABEL_WEIGHTS_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    canonical = PROJECT_ROOT / "models" / "birefnet"
    if canonical.exists():
        return canonical
    legacy = PROJECT_ROOT / "BiRefNet" / "weights"
    return legacy if legacy.exists() else canonical


def _default_workspace_dir() -> Path:
    env_val = os.getenv("SEGLABEL_WORKSPACE_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (PROJECT_ROOT / "workspace").resolve()


@dataclass
class Settings:
    host: str = field(default_factory=lambda: os.getenv("SEGLABEL_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("SEGLABEL_PORT", "8765")))
    weights_dir: Path = field(default_factory=_default_weights_dir)
    workspace_dir: Path = field(default_factory=_default_workspace_dir)
    data_dir: Path = field(default_factory=lambda: (PROJECT_ROOT / "data").resolve())
    device: str = field(default_factory=lambda: os.getenv("SEGLABEL_DEVICE", "auto"))
    half: bool = field(default_factory=lambda: os.getenv("SEGLABEL_HALF", "0").lower() in ("1", "true", "yes"))
    # 未导入任何数据源的空用户空间自动清理超时（秒，默认 1800 = 30 分钟）
    empty_user_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("SEGLABEL_EMPTY_USER_TTL_SECONDS", "1800"))
    )
    empty_user_cleanup_interval_seconds: int = field(
        default_factory=lambda: int(os.getenv("SEGLABEL_CLEANUP_INTERVAL_SECONDS", "300"))
    )
    # GPU 模型空闲自动卸载超时（秒，默认 300 = 5 分钟；<=0 表示不自动卸载）
    model_idle_unload_seconds: int = field(
        default_factory=lambda: int(os.getenv("SEGLABEL_MODEL_IDLE_UNLOAD_SECONDS", "300"))
    )

    # 算法默认参数（高精度去泛光 FWHM + 4x 亚像素外轮廓）
    default_threshold: float = 0.50
    default_min_area: int = 60
    default_simplify_eps: float = 0.25
    default_refine_mode: str = "fwhm"  # fwhm | gradient | none
    default_fwhm_ratio: float = 0.45
    default_fwhm_search_in: float = 7.0
    default_fwhm_search_out: float = 3.0
    default_subpixel_scale: int = 4
    default_edge_radius: int = 4
    default_edge_min_gradient: float = 0.20
    default_color_filter: str = "all"  # all | blue | red | blue_red

    def default_algo_params(self) -> Dict[str, object]:
        return {
            "threshold": self.default_threshold,
            "min_area": self.default_min_area,
            "simplify_eps": self.default_simplify_eps,
            "refine_mode": self.default_refine_mode,
            "edge_refine": self.default_refine_mode != "none",
            "fwhm_ratio": self.default_fwhm_ratio,
            "fwhm_search_in": self.default_fwhm_search_in,
            "fwhm_search_out": self.default_fwhm_search_out,
            "subpixel_scale": self.default_subpixel_scale,
            "edge_radius": self.default_edge_radius,
            "edge_min_gradient": self.default_edge_min_gradient,
            "color_filter": self.default_color_filter,
        }
