"""多用户会话隔离容器与 FastAPI 依赖注入定义。

架构原则：
- GPU 模型引擎 (BiRefNetEngine) 全局单例共享（线程安全锁保护），避免多用户重复占满显存；
- 工作区、上传文件、标注缓存、批量任务、视频推理任务与 ROI 缓存均按 user_id 严格隔离在
  `workspace/users/<user_id>/` 下，多人并发使用互不干扰；
- 长时间未导入任何数据源的空用户空间将按 TTL 自动清理，防止随机浏览器会话堆积。
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from fastapi import Header, Query, Request

from ..core.config import Settings
from ..services.batch_service import BatchSegmentService
from ..services.video_service import VideoService
from ..services.workspace_service import RoiCache, WorkspaceService
from ..vision.engine import BiRefNetEngine

logger = logging.getLogger("seglabel.api.deps")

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
        self.engine = BiRefNetEngine(
            settings.weights_dir,
            device=settings.device,
            half=settings.half,
            input_size=settings.input_size,
        )
        self.users_root = settings.workspace_dir.resolve() / "users"
        self.users_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._sessions: Dict[str, UserSession] = {}
        self._last_seen: Dict[str, float] = {}
        self._stop_event = threading.Event()
        self._cleanup_thread: Optional[threading.Thread] = None

    def get_session(self, raw_user_id: Optional[str]) -> UserSession:
        uid = sanitize_user_id(raw_user_id)
        with self._lock:
            self._last_seen[uid] = time.time()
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

    def _inspect_user_data(self, uid: str, user_dir: Path) -> Tuple[bool, Optional[str]]:
        """判断用户空间是否导入过数据源或存在有效数据；返回 (has_data, source_path)。"""
        sess = self._sessions.get(uid)
        if sess is not None:
            if sess.batch.status().get("running"):
                return True, str(sess.workspace.source_path) if sess.workspace.source_path else None
            if any(j.get("status") == "running" for j in sess.video.list_jobs()):
                return True, str(sess.workspace.source_path) if sess.workspace.source_path else None
            if sess.workspace.is_ready and sess.workspace.source_path:
                return True, str(sess.workspace.source_path)
            if sess.video.list_videos():
                return True, sess.video.list_videos()[0].get("path")

        if not user_dir.is_dir():
            return False, None

        # 检查磁盘 state.json（服务重启后也能识别已有数据源的用户）
        state_file = user_dir / "state.json"
        if state_file.is_file():
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                last_active = data.get("last_active")
                if isinstance(last_active, dict) and last_active.get("path"):
                    return True, str(last_active["path"])
                recent = data.get("recent_sources") or []
                if recent:
                    return True, str(recent[0].get("path") or "")
            except Exception:
                pass

        # 检查是否存在项目、上传文件、视频任务或导出产物
        for sub in ("projects", "uploads/images", "uploads/videos", "video_jobs", "exports"):
            sub_dir = user_dir / sub
            if sub_dir.is_dir():
                try:
                    if any(not p.name.startswith(".") for p in sub_dir.iterdir()):
                        return True, None
                except OSError:
                    pass

        return False, None

    def _last_activity_ts(self, uid: str, user_dir: Path) -> float:
        if uid in self._last_seen:
            return self._last_seen[uid]
        latest = 0.0
        if user_dir.exists():
            try:
                latest = max(latest, user_dir.stat().st_mtime)
                for sub in user_dir.iterdir():
                    try:
                        latest = max(latest, sub.stat().st_mtime)
                    except OSError:
                        pass
            except OSError:
                pass
        return latest

    def cleanup_empty_users(
        self,
        ttl_seconds: Optional[float] = None,
        exclude_user_ids: Optional[Set[str]] = None,
    ) -> List[str]:
        """清理超过 ttl_seconds 未导入任何数据源的空用户空间（绝不删除任何有数据/任务的用户）。"""
        ttl = float(self.settings.empty_user_ttl_seconds if ttl_seconds is None else ttl_seconds)
        excluded = {sanitize_user_id(u) for u in (exclude_user_ids or set()) if u}
        now = time.time()
        deleted: List[str] = []

        with self._lock:
            names = set(self._sessions.keys())
            if self.users_root.is_dir():
                for child in self.users_root.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        names.add(child.name)

            for uid in sorted(names):
                if uid in excluded:
                    continue
                user_dir = self.users_root / uid
                has_data, _ = self._inspect_user_data(uid, user_dir)
                if has_data:
                    continue
                last_ts = self._last_activity_ts(uid, user_dir)
                if (now - last_ts) >= ttl:
                    self._sessions.pop(uid, None)
                    self._last_seen.pop(uid, None)
                    if user_dir.exists():
                        shutil.rmtree(user_dir, ignore_errors=True)
                    deleted.append(uid)

        if deleted:
            logger.info("自动清理 %d 个长时间未导入数据源的空用户空间: %s", len(deleted), ", ".join(deleted[:10]))
        return deleted

    def start_cleanup_loop(self) -> None:
        """启动后台定期维护守护线程（过期空用户清理 + GPU 模型空闲自动卸载）。"""
        self.cleanup_empty_users()
        user_gc_interval = max(30, int(self.settings.empty_user_cleanup_interval_seconds))
        idle_unload = int(self.settings.model_idle_unload_seconds)
        if idle_unload > 0:
            tick = min(30, max(1, idle_unload // 2)) if idle_unload < 60 else 30
        else:
            tick = user_gc_interval
        self._stop_event.clear()

        def _loop():
            next_user_gc = time.monotonic() + user_gc_interval
            while not self._stop_event.wait(tick):
                if idle_unload > 0:
                    try:
                        self.engine.unload_if_idle(idle_unload)
                    except Exception:
                        logger.exception("检查 GPU 模型空闲卸载出错")
                now_mono = time.monotonic()
                if now_mono >= next_user_gc:
                    next_user_gc = now_mono + user_gc_interval
                    try:
                        self.cleanup_empty_users()
                    except Exception:
                        logger.exception("定期清理空用户空间出错")

        self._cleanup_thread = threading.Thread(target=_loop, daemon=True, name="seglabel-user-gc")
        self._cleanup_thread.start()

    def stop_cleanup_loop(self) -> None:
        self._stop_event.set()

    def list_users(self, current_user_id: Optional[str] = None) -> List[Dict[str, object]]:
        """列出服务器上所有已有独立工作区的用户标识（自动先清理过期的空空间）。"""
        exclude = {current_user_id} if current_user_id else set()
        self.cleanup_empty_users(exclude_user_ids=exclude)
        cur_uid = sanitize_user_id(current_user_id) if current_user_id else None

        with self._lock:
            names = set(self._sessions.keys())
            if self.users_root.is_dir():
                for child in self.users_root.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        names.add(child.name)
            result = []
            for uid in sorted(names):
                sess = self._sessions.get(uid)
                user_dir = self.users_root / uid
                has_data, src_path = self._inspect_user_data(uid, user_dir)
                result.append(
                    {
                        "user_id": uid,
                        "active_in_memory": sess is not None,
                        "ready": has_data,
                        "source_path": src_path,
                    }
                )
            # 排序：当前用户最前 -> 已导入数据源的用户 -> 其余空空间
            result.sort(key=lambda u: (0 if u["user_id"] == cur_uid else (1 if u["ready"] else 2), u["user_id"]))
            return result

    def rename_user(self, raw_old_id: str, raw_new_id: str) -> UserSession:
        """将当前用户空间整体安全重命名（保留全部标注、概率缓存、上传与导出数据）。"""
        old_uid = sanitize_user_id(raw_old_id)
        new_uid = sanitize_user_id(raw_new_id)
        if not raw_new_id or not raw_new_id.strip():
            raise ValueError("新用户名不能为空")
        if old_uid == new_uid:
            return self.get_session(old_uid)

        with self._lock:
            old_dir = self.users_root / old_uid
            new_dir = self.users_root / new_uid
            if new_uid in self._sessions or new_dir.exists():
                raise FileExistsError(f"用户名 '{new_uid}' 已存在，请换个名称或直接点击「切换」进入该空间")

            old_sess = self._sessions.get(old_uid)
            if old_sess is not None:
                if old_sess.batch.status().get("running"):
                    raise RuntimeError("当前空间有批量分割任务正在运行，请等待完成或先停止后再重命名")
                if any(j.get("status") == "running" for j in old_sess.video.list_jobs()):
                    raise RuntimeError("当前空间有视频推理任务正在运行，请等待完成或先停止后再重命名")
                old_sess.workspace.flush_project_meta()
                old_sess.workspace._save_global_state()
                self._sessions.pop(old_uid, None)
            self._last_seen.pop(old_uid, None)

            if old_dir.exists():
                shutil.move(str(old_dir), str(new_dir))
                old_prefix = str(old_dir.resolve())
                new_prefix = str(new_dir.resolve())
                for json_file in [new_dir / "state.json", *(new_dir / "projects").glob("*/project.json")]:
                    if json_file.is_file():
                        try:
                            text = json_file.read_text(encoding="utf-8")
                            if old_prefix in text:
                                json_file.write_text(text.replace(old_prefix, new_prefix), encoding="utf-8")
                        except Exception:
                            pass

            return self.get_session(new_uid)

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
