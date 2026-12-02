"""服务容器与 FastAPI 依赖注入定义。"""

from __future__ import annotations

from dataclasses import dataclass
from fastapi import Request

from ..core.config import Settings
from ..services.batch_service import BatchSegmentService
from ..services.video_service import VideoService
from ..services.workspace_service import RoiCache, WorkspaceService
from ..vision.engine import BiRefNetEngine


@dataclass
class ServiceContainer:
    settings: Settings
    engine: BiRefNetEngine
    workspace: WorkspaceService
    batch: BatchSegmentService
    video: VideoService
    roi_cache: RoiCache


def build_container(settings: Settings) -> ServiceContainer:
    engine = BiRefNetEngine(settings.weights_dir, device=settings.device, half=settings.half)
    workspace = WorkspaceService(settings)
    batch = BatchSegmentService(workspace, engine)
    video = VideoService(settings, engine, workspace)
    roi_cache = RoiCache(max_items=24)
    return ServiceContainer(
        settings=settings,
        engine=engine,
        workspace=workspace,
        batch=batch,
        video=video,
        roi_cache=roi_cache,
    )


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container
