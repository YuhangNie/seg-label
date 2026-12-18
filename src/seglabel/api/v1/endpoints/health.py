"""健康检查、用户会话列表/重命名与系统运行信息端点。"""

from typing import Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from ...deps import AppContainer, ServiceContainer, get_app_container, get_container

router = APIRouter(tags=["system"])


class RenameUserRequest(BaseModel):
    new_user_id: str = Field(..., min_length=1, max_length=32)


@router.get("/health")
def health(app_c: AppContainer = Depends(get_app_container)):
    return {
        "status": "ok",
        "model_name": app_c.engine.model_name,
        "input_size": list(app_c.engine.input_size),
        "device": app_c.engine.device_str,
        "half": app_c.engine.half,
        "model_loaded": app_c.engine.is_loaded,
        "model_idle_unload_seconds": app_c.settings.model_idle_unload_seconds,
        "weights_exists": (app_c.settings.weights_dir / "model.safetensors").is_file(),
        "active_users": len(app_c.list_users()),
        "empty_user_ttl_seconds": app_c.settings.empty_user_ttl_seconds,
    }


@router.post("/model/unload")
def unload_model(app_c: AppContainer = Depends(get_app_container)):
    """立即卸载 GPU 模型并释放显存（下次推理时自动重新加载）。"""
    unloaded = app_c.engine.unload()
    return {
        "unloaded": unloaded,
        "model_loaded": app_c.engine.is_loaded,
    }


@router.get("/users")
def list_users(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    user_id: Optional[str] = Query(default=None),
    app_c: AppContainer = Depends(get_app_container),
):
    return {
        "users": app_c.list_users(current_user_id=x_user_id or user_id),
        "empty_user_ttl_seconds": app_c.settings.empty_user_ttl_seconds,
    }


@router.post("/users/cleanup")
def cleanup_empty_users(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    user_id: Optional[str] = Query(default=None),
    app_c: AppContainer = Depends(get_app_container),
):
    """立即清理所有未导入数据源的空用户空间（保留当前调用用户及所有含数据用户）。"""
    cur = x_user_id or user_id
    deleted = app_c.cleanup_empty_users(ttl_seconds=0.0, exclude_user_ids={cur} if cur else None)
    return {
        "deleted": deleted,
        "count": len(deleted),
        "users": app_c.list_users(current_user_id=cur),
    }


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
            "model_name": new_sess.engine.model_name,
            "input_size": list(new_sess.engine.input_size),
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
            "model_name": c.engine.model_name,
            "input_size": list(c.engine.input_size),
            "device": c.engine.device_str,
            "half": c.engine.half,
            "model_loaded": c.engine.is_loaded,
            "videos": c.video.list_videos(),
        }
    )
    return info
