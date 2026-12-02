"""图片浏览、标注读写、可视化效果图下载与 YOLO-seg 导出端点。"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from ....schemas.dataset import (
    ExportYoloRequest,
    SaveAnnotationRequest,
    UpdateClassesRequest,
    UpdateSettingsRequest,
)
from ...deps import ServiceContainer, get_container

router = APIRouter(tags=["images"])


@router.put("/project/classes")
def update_classes(req: UpdateClassesRequest, c: ServiceContainer = Depends(get_container)):
    if not req.classes:
        raise HTTPException(400, "至少需要保留 1 个类别")
    return {"classes": c.workspace.update_classes([item.model_dump() for item in req.classes])}


@router.put("/project/settings")
def update_settings(req: UpdateSettingsRequest, c: ServiceContainer = Depends(get_container)):
    return {"settings": c.workspace.update_settings(req.model_dump(exclude_none=True))}


@router.post("/project/rescan")
def rescan_project(c: ServiceContainer = Depends(get_container)):
    try:
        total = c.workspace.rescan()
        return {"total": total, "stats": c.workspace.get_stats()}
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/images")
def list_images(
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    status: str = Query("all"),
    query: str = Query(""),
    c: ServiceContainer = Depends(get_container),
):
    return c.workspace.list_images_page(offset=offset, limit=limit, status_filter=status, query=query)


@router.get("/images/file")
def get_image_file(name: str = Query(...), c: ServiceContainer = Depends(get_container)):
    try:
        path = c.workspace.image_path(name)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    return FileResponse(str(path), headers={"Cache-Control": "public, max-age=3600"})


@router.get("/images/prob-overlay")
def get_prob_overlay(name: str = Query(...), c: ServiceContainer = Depends(get_container)):
    prob = c.workspace.load_prob_u8(name)
    if prob is None:
        raise HTTPException(404, "该图片尚未生成概率图缓存")
    colored = cv2.applyColorMap(prob, cv2.COLORMAP_TURBO)
    rgba = np.zeros((prob.shape[0], prob.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 0] = colored[:, :, 2]
    rgba[:, :, 1] = colored[:, :, 1]
    rgba[:, :, 2] = colored[:, :, 0]
    alpha = np.where(prob >= 10, np.clip(prob.astype(np.int32) * 180 // 255 + 25, 0, 210), 0)
    rgba[:, :, 3] = alpha.astype(np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise HTTPException(500, "编码热力图失败")
    return Response(content=buf.tobytes(), media_type="image/png")


@router.get("/images/visualize")
def download_visualized_image(
    name: str = Query(...),
    show_candidates: bool = Query(True),
    contour_width: int = Query(2, ge=1, le=6),
    fill_alpha: float = Query(0.22, ge=0.0, le=0.8),
    c: ServiceContainer = Depends(get_container),
):
    """下载分割可视化效果图（PNG，含抗锯齿轮廓、填充与类别标签）。"""
    try:
        png_bytes, download_name = c.workspace.render_visualization_png(
            rel=name,
            show_candidates=show_candidates,
            contour_width=contour_width,
            fill_alpha=fill_alpha,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    quoted = quote(download_name)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quoted}"},
    )


@router.get("/annotations")
def get_annotation(name: str = Query(...), c: ServiceContainer = Depends(get_container)):
    try:
        return c.workspace.load_annotation(name)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


@router.put("/annotations")
def save_annotation(req: SaveAnnotationRequest, c: ServiceContainer = Depends(get_container)):
    try:
        saved = c.workspace.save_annotation(
            rel=req.image,
            instances=req.instances,
            status=req.status,
            params=req.params,
        )
        return {"annotation": saved, "stats": c.workspace.get_stats()}
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


@router.post("/export/yolo")
def export_yolo(req: ExportYoloRequest, c: ServiceContainer = Depends(get_container)):
    try:
        out = Path(req.output_dir) if req.output_dir else None
        return c.workspace.export_yolo(
            output_dir=out,
            val_ratio=req.val_ratio,
            seed=req.seed,
            copy_images=req.copy_images,
            include_unconfirmed_with_accepted=req.include_unconfirmed_with_accepted,
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.get("/export/yolo/download")
def download_yolo_zip(name: str = Query(...), c: ServiceContainer = Depends(get_container)):
    """将当前用户的 YOLO-seg 导出目录打包为 ZIP 供浏览器直接下载。"""
    try:
        zip_path, filename = c.workspace.build_export_zip(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    quoted = quote(filename)
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quoted}"},
    )
