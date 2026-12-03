"""健康检查、用户会话列表/重命名与系统运行信息端点。"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...deps import AppContainer, ServiceContainer, get_app_container, get_container

router = APIRouter(tags=["system"])


class RenameUserRequest(BaseModel):
    new_user_id: str = Field(..., min_length=1, max_length=32)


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


@router.post("/users/rename")
def rename_current_user(
    req: RenameUserRequest,
    c: ServiceContainer = Depends(get_container),
    app_c: AppContainer = Depends(get_app_container),
):
    """将当前用户的整个工作空间重命名为新用户名，保留全部标注、缓存与上传数据。"""
    try:
        new_sess = app_c.rename_user(c.user_id, req.new_user_id)
    except FileExistsError as exc:
        raise HTTPException(409, str(exc))
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))

    info = new_sess.workspace.get_project_info()
    info.update(
        {
            "user_id": new_sess.user_id,
            "device": new_sess.engine.device_str,
            "half": new_sess.engine.half,
            "model_loaded": new_sess.engine.is_loaded,
            "videos": new_sess.video.list_videos(),
        }
    )
    return {"old_user_id": c.user_id, "user_id": new_sess.user_id, "project": info}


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
