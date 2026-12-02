"""视频连续推理、逐帧可视化预览、视频下载与抽帧导入端点。"""

from __future__ import annotations

from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from ....schemas.video import ExtractFrameToImageRequest, VideoJobStartRequest
from ...deps import ServiceContainer, get_container

router = APIRouter(prefix="/videos", tags=["videos"])


@router.get("")
def list_videos(c: ServiceContainer = Depends(get_container)):
    return {"videos": c.video.list_videos(), "jobs": c.video.list_jobs()}


@router.post("/jobs")
def start_video_job(req: VideoJobStartRequest, c: ServiceContainer = Depends(get_container)):
    try:
        return c.video.start_job(req)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.get("/jobs/{job_id}")
def get_video_job(job_id: str, c: ServiceContainer = Depends(get_container)):
    try:
        return c.video.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@router.post("/jobs/{job_id}/cancel")
def cancel_video_job(job_id: str, c: ServiceContainer = Depends(get_container)):
    try:
        return c.video.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@router.get("/jobs/{job_id}/frame")
def get_video_job_frame(
    job_id: str,
    index: Optional[int] = Query(None, ge=0),
    c: ServiceContainer = Depends(get_container),
):
    try:
        jpg = c.video.get_preview_frame_jpeg(job_id, frame_index=index)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


@router.get("/jobs/{job_id}/download")
def download_video_job(job_id: str, c: ServiceContainer = Depends(get_container)):
    try:
        path, filename = c.video.get_output_video_path(job_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    quoted = quote(filename)
    return FileResponse(
        str(path),
        media_type="video/mp4",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quoted}"},
    )


@router.post("/jobs/{job_id}/extract-frame")
def extract_frame_to_image_studio(
    job_id: str, req: ExtractFrameToImageRequest, c: ServiceContainer = Depends(get_container)
):
    try:
        proj = c.video.extract_source_frame_to_uploads(job_id, req.frame_index)
        return {"project": proj}
    except (KeyError, FileNotFoundError, OSError) as exc:
        raise HTTPException(404, str(exc))
