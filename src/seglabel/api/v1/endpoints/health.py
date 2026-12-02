"""健康检查与系统运行信息端点。"""

from fastapi import APIRouter, Depends

from ...deps import ServiceContainer, get_container

router = APIRouter(tags=["system"])


@router.get("/health")
def health(c: ServiceContainer = Depends(get_container)):
    return {
        "status": "ok",
        "device": c.engine.device_str,
        "half": c.engine.half,
        "model_loaded": c.engine.is_loaded,
        "weights_exists": (c.settings.weights_dir / "model.safetensors").is_file(),
    }


@router.get("/project")
def get_project(c: ServiceContainer = Depends(get_container)):
    info = c.workspace.get_project_info()
    info.update(
        {
            "device": c.engine.device_str,
            "half": c.engine.half,
            "model_loaded": c.engine.is_loaded,
            "videos": c.video.list_videos(),
        }
    )
    return info
