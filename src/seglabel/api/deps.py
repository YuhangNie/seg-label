"""多用户会话隔离容器与 FastAPI 依赖注入定义。

架构原则：
- GPU 模型引擎 (BiRefNetEngine) 全局单例共享（线程安全锁保护），避免多用户重复占满显存；
- 工作区、上传文件、标注缓存、批量任务、视频推理任务与 ROI 缓存均按 user_id 严格隔离在
  `workspace/users/<user_id>/` 下，多人并发使用互不干扰。
"""

from __future__ import annotations

import dataclasses
import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

from fastapi import Header, Query, Request

from ..core.config import Settings
from ..services.batch_service import BatchSegmentService
from ..services.video_service import VideoService
from ..services.workspace_service import RoiCache, WorkspaceService
from ..vision.engine import BiRefNetEngine

_USER_ID_RE = re.compile(r"[^a-zA-Z0-9_\-]+")


def sanitize_user_id(raw: Optional[str]) -> str:
    """严格规范化 user_id，防止路径穿越并确保安全目录名。"""
    if not raw:
        return "default"
    cleaned = _USER_ID_RE.sub("_", raw.strip()).strip("._-")[:32]
    return cleaned or "default"


@dataclass
class UserSession:
    """单个用户的完全隔离业务上下文（与端点依赖契约保持一致）。"""

    user_id: str
    settings: Settings
    engine: BiRefNetEngine
    workspace: WorkspaceService
    batch: BatchSegmentService
    video: VideoService
    roi_cache: RoiCache


# 兼容类型别名
ServiceContainer = UserSession


class AppContainer:
    """全局应用容器：共享唯一 BiRefNetEngine，按 user_id 懒创建并管理多用户隔离会话。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine = BiRefNetEngine(settings.weights_dir, device=settings.device, half=settings.half)
        self.users_root = settings.workspace_dir.resolve() / "users"
        self.users_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._sessions: Dict[str, UserSession] = {}

    def get_session(self, raw_user_id: Optional[str]) -> UserSession:
        uid = sanitize_user_id(raw_user_id)
        with self._lock:
            session = self._sessions.get(uid)
            if session is not None:
                return session

            user_ws_dir = self.users_root / uid
            user_settings = dataclasses.replace(self.settings, workspace_dir=user_ws_dir)
            workspace = WorkspaceService(user_settings)
            batch = BatchSegmentService(workspace, self.engine)
            video = VideoService(user_settings, self.engine, workspace)
            roi_cache = RoiCache(max_items=24)

            session = UserSession(
                user_id=uid,
                settings=user_settings,
                engine=self.engine,
                workspace=workspace,
                batch=batch,
                video=video,
                roi_cache=roi_cache,
            )
            self._sessions[uid] = session
            return session

    def list_users(self) -> List[Dict[str, object]]:
        """列出服务器上所有已有独立工作区的用户标识。"""
        with self._lock:
            names = set(self._sessions.keys())
            if self.users_root.is_dir():
                for child in self.users_root.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        names.add(child.name)
            result = []
            for uid in sorted(names):
                sess = self._sessions.get(uid)
                result.append(
                    {
                        "user_id": uid,
                        "active_in_memory": sess is not None,
                        "ready": sess.workspace.is_ready if sess else False,
                        "source_path": str(sess.workspace.source_path) if (sess and sess.workspace.source_path) else None,
                    }
                )
            return result

    def flush_all(self) -> None:
        with self._lock:
            for sess in self._sessions.values():
                try:
                    sess.workspace.flush_project_meta()
                except Exception:
                    pass


def build_container(settings: Settings) -> AppContainer:
    return AppContainer(settings)


def get_app_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_container(
    request: Request,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    user_id: Optional[str] = Query(default=None),
) -> UserSession:
    """FastAPI 依赖：优先读取请求头 X-User-Id，其次读取查询参数 user_id（用于图片/下载链接）。"""
    app_container: AppContainer = request.app.state.container
    return app_container.get_session(x_user_id or user_id)
