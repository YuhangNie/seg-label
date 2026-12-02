"""多数据源导入端点：支持图片目录、单图路径、上传图片、视频路径、视频目录、上传视频。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from ....core.config import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from ....schemas.dataset import ImportPathRequest
from ...deps import ServiceContainer, get_container

router = APIRouter(prefix="/sources", tags=["sources"])


def _count_media_in_dir(directory: Path) -> tuple[int, int]:
    img_cnt = 0
    vid_cnt = 0
    for _, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            suf = Path(f).suffix.lower()
            if suf in IMAGE_SUFFIXES:
                img_cnt += 1
            elif suf in VIDEO_SUFFIXES:
                vid_cnt += 1
        if img_cnt > 0 and vid_cnt > 0:
            break
    return img_cnt, vid_cnt


@router.post("/import-path")
def import_path(
    req: ImportPathRequest,
    hint: Optional[str] = Query(None, description="可选类型提示: image | video"),
    c: ServiceContainer = Depends(get_container),
):
    target = Path(req.path.strip()).expanduser().resolve()
    if not target.exists():
        raise HTTPException(404, f"路径不存在: {target}")

    try:
        if target.is_file():
            suf = target.suffix.lower()
            if suf in IMAGE_SUFFIXES:
                proj = c.workspace.activate_single_image(target)
                return {"kind": "single_image", "project": proj}
            if suf in VIDEO_SUFFIXES:
                vid = c.video.import_video_file(target)
                return {"kind": "video_file", "video": vid, "videos": c.video.list_videos()}
            raise HTTPException(400, f"不支持的文件格式: {suf}")

        # 目录：按 hint 或自动识别内容
        img_cnt, vid_cnt = _count_media_in_dir(target)
        if hint == "video" or (hint != "image" and vid_cnt > 0 and img_cnt == 0):
            vids = c.video.import_video_directory(target)
            return {"kind": "video_dir", "imported": vids, "videos": c.video.list_videos()}

        if img_cnt > 0 or hint == "image":
            proj = c.workspace.activate_image_directory(target)
            if proj["stats"]["total"] == 0:
                raise HTTPException(400, f"目录中未找到支持的图片文件: {target}")
            return {"kind": "image_dir", "project": proj}

        raise HTTPException(400, f"目录中未找到支持的图片或视频文件: {target}")
    except HTTPException:
        raise
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc))


@router.post("/upload-images")
async def upload_images(
    files: List[UploadFile] = File(...),
    c: ServiceContainer = Depends(get_container),
):
    if not files:
        raise HTTPException(400, "请选择至少一张图片")
    payload = []
    for f in files:
        content = await f.read()
        if not content:
            continue
        payload.append((f.filename or "upload.png", content))
    if not payload:
        raise HTTPException(400, "上传的图片文件为空")
    try:
        proj = c.workspace.save_uploaded_images(payload)
        return {"kind": "uploads", "project": proj}
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/upload-video")
async def upload_video(
    file: UploadFile = File(...),
    c: ServiceContainer = Depends(get_container),
):
    content = await file.read()
    if not content:
        raise HTTPException(400, "上传的视频文件为空")
    try:
        vid = c.video.save_uploaded_video(file.filename or "upload.mp4", content)
        return {"kind": "video_upload", "video": vid, "videos": c.video.list_videos()}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
