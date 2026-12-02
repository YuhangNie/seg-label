"""健康检查、用户会话列表与系统运行信息端点。"""

from fastapi import APIRouter, Depends

from ...deps import AppContainer, ServiceContainer, get_app_container, get_container

router = APIRouter(tags=["system"])


@router.get("/health")
def health(app_c: AppContainer = Depends(get_app_container)):
    return {
        "status": "ok",
        "device": app_c.engine.device_str,
        "half": app_c.engine.half,
        "model_loaded": app_c.engine.is_loaded,
        "weights_exists": (app_c.settings.weights_dir / "model.safetensors").is_file(),
        "active_users": len(app_c.list_users()),
    }


@router.get("/users")
def list_users(app_c: AppContainer = Depends(get_app_container)):
    return {"users": app_c.list_users()}


@router.get("/project")
def get_project(c: ServiceContainer = Depends(get_container)):
    info = c.workspace.get_project_info()
    info.update(
        {
            "user_id": c.user_id,
            "device": c.engine.device_str,
            "half": c.engine.half,
            "model_loaded": c.engine.is_loaded,
            "videos": c.video.list_videos(),
        }
    )
    return info
