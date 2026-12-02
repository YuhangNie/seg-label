"""分割推理、去泛光重切分、ROI 局部重跑、批量任务及几何微调 DTO。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SegmentSingleRequest(BaseModel):
    image: str
    force_infer: bool = False
    replace_all: bool = False
    half: Optional[bool] = None
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99)
    min_area: Optional[int] = Field(None, ge=1)
    simplify_eps: Optional[float] = Field(None, ge=0.0, le=20.0)
    refine_mode: Optional[str] = None
    edge_refine: Optional[bool] = None
    fwhm_ratio: Optional[float] = Field(None, ge=0.10, le=0.90)
    fwhm_search_in: Optional[float] = Field(None, ge=1.0, le=20.0)
    fwhm_search_out: Optional[float] = Field(None, ge=0.5, le=12.0)
    subpixel_scale: Optional[int] = Field(None, ge=1, le=8)
    edge_radius: Optional[int] = Field(None, ge=1, le=20)
    edge_min_gradient: Optional[float] = Field(None, ge=0.0, le=1.0)
    color_filter: Optional[str] = None


class RethresholdRequest(BaseModel):
    image: str
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    min_area: int = Field(60, ge=1)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    refine_mode: str = "fwhm"
    edge_refine: bool = True
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    fwhm_search_in: float = Field(7.0, ge=1.0, le=20.0)
    fwhm_search_out: float = Field(3.0, ge=0.5, le=12.0)
    subpixel_scale: int = Field(4, ge=1, le=8)
    edge_radius: int = Field(4, ge=1, le=20)
    edge_min_gradient: float = Field(0.20, ge=0.0, le=1.0)
    color_filter: str = "all"
    preserve_accepted: bool = True


class BatchStartRequest(BaseModel):
    mode: str = "unsegmented"  # unsegmented | cached_reextract | range | all
    start_idx: int = 0
    end_idx: Optional[int] = None
    batch_size: int = Field(4, ge=1, le=16)
    half: bool = False
    overwrite_prob: bool = False
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    min_area: int = Field(60, ge=1)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    refine_mode: str = "fwhm"
    edge_refine: bool = True
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    subpixel_scale: int = Field(4, ge=1, le=8)
    color_filter: str = "all"
    # 一键自动标注选项：直接将分割结果归类为 auto_class_id 并标记已确认（无目标标为空图）
    auto_accept: bool = False
    auto_class_id: int = 0
    skip_confirmed: bool = True


class MergeRequest(BaseModel):
    image: str
    polygons: List[List[List[float]]]
    mode: str = "tight"  # tight | convex
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    bridge_width: int = Field(2, ge=1, le=12)


class BrushRequest(BaseModel):
    image: str
    polygon: Optional[List[List[float]]] = None
    strokes: List[Dict[str, Any]]
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    min_area: int = Field(16, ge=1)


class EdgeSnapRequest(BaseModel):
    image: str
    polygon: List[List[float]]
    refine_mode: str = "fwhm"  # fwhm | gradient
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    fwhm_search_in: float = Field(7.0, ge=1.0, le=20.0)
    fwhm_search_out: float = Field(3.0, ge=0.5, le=12.0)
    subpixel_scale: int = Field(4, ge=1, le=8)
    radius: int = Field(4, ge=1, le=20)
    min_gradient: float = Field(0.20, ge=0.0, le=1.0)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)


class SimplifyRequest(BaseModel):
    polygon: List[List[float]]
    epsilon: float = Field(0.25, ge=0.0, le=20.0)


class RoiInferRequest(BaseModel):
    image: str
    roi: List[float]  # [x1, y1, x2, y2]
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    min_area: int = Field(20, ge=1)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    refine_mode: str = "fwhm"
    edge_refine: bool = True
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    subpixel_scale: int = Field(4, ge=1, le=8)
    pad_ratio: float = Field(0.22, ge=0.0, le=1.0)
    class_id: Optional[int] = 0
    half: Optional[bool] = None


class RoiRethresholdRequest(BaseModel):
    roi_id: str
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    min_area: int = Field(20, ge=1)
    simplify_eps: float = Field(0.25, ge=0.0, le=20.0)
    refine_mode: str = "fwhm"
    edge_refine: bool = True
    fwhm_ratio: float = Field(0.45, ge=0.10, le=0.90)
    subpixel_scale: int = Field(4, ge=1, le=8)
    class_id: Optional[int] = 0
