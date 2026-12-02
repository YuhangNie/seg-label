"""数据源导入、类别配置、标注持久化与 YOLO 导出 DTO。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ClassItem(BaseModel):
    id: int
    name: str
    color: str = "#10b981"


class UpdateClassesRequest(BaseModel):
    classes: List[ClassItem]


class UpdateSettingsRequest(BaseModel):
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99)
    min_area: Optional[int] = Field(None, ge=1)
    simplify_eps: Optional[float] = Field(None, ge=0.0, le=20.0)
    refine_mode: Optional[str] = None  # fwhm | gradient | none
    edge_refine: Optional[bool] = None
    fwhm_ratio: Optional[float] = Field(None, ge=0.10, le=0.90)
    fwhm_search_in: Optional[float] = Field(None, ge=1.0, le=20.0)
    fwhm_search_out: Optional[float] = Field(None, ge=0.5, le=12.0)
    subpixel_scale: Optional[int] = Field(None, ge=1, le=8)
    edge_radius: Optional[int] = Field(None, ge=1, le=20)
    edge_min_gradient: Optional[float] = Field(None, ge=0.0, le=1.0)
    color_filter: Optional[str] = None  # all | blue | red | blue_red


class ImportPathRequest(BaseModel):
    path: str = Field(..., min_length=1, description="本地图片路径、图片目录、视频路径或视频目录")


class SaveAnnotationRequest(BaseModel):
    image: str
    status: str = "segmented"
    params: Optional[Dict[str, Any]] = None
    instances: List[Dict[str, Any]] = Field(default_factory=list)


class ExportYoloRequest(BaseModel):
    output_dir: Optional[str] = None
    val_ratio: float = Field(0.2, ge=0.0, le=0.5)
    seed: int = 42
    copy_images: bool = False
    include_unconfirmed_with_accepted: bool = False
