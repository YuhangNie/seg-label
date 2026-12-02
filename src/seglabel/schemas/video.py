"""视频连续推理与可视化导出 DTO。"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class VideoJobStartRequest(BaseModel):
    video_id: str
    batch_size: int = Field(4, ge=1, le=16)
    half: bool = False
    stride: int = Field(1, ge=1, le=30, description="抽帧步长（1 表示逐帧处理）")
    max_frames: Optional[int] = Field(None, ge=1, description="可选最大处理帧数，便于快速验证连续效果")
    start_frame: int = Field(0, ge=0)
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    min_area: int = Field(60, ge=1)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    refine_mode: str = "fwhm"  # fwhm | gradient | none
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    color_filter: str = "all"  # all | blue | red | blue_red
    contour_width: int = Field(2, ge=1, le=6)
    fill_alpha: float = Field(0.20, ge=0.0, le=0.8)


class ExtractFrameToImageRequest(BaseModel):
    frame_index: int = Field(..., ge=0)
