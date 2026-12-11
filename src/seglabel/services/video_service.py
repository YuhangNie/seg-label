"""视频数据源管理、连续推理可视化生成、逐帧浏览器预览与下载服务。"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core.config import Settings, VIDEO_SUFFIXES
from ..schemas.video import VideoJobStartRequest
from ..vision.engine import BiRefNetEngine
from ..vision.mask_ops import prob_to_instances
from ..vision.renderer import render_instances_overlay
from .workspace_service import WorkspaceService, _safe_filename

logger = logging.getLogger("seglabel.services.video")


def probe_video_meta(path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 2) if frame_count > 0 and fps > 0 else 0.0
        return {
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_s": duration,
        }
    finally:
        cap.release()


class VideoService:
    """管理导入的视频文件/目录、上传视频以及后台连续分割可视化任务。"""

    def __init__(self, settings: Settings, engine: BiRefNetEngine, workspace: WorkspaceService):
        self.config = settings
        self.engine = engine
        self.workspace = workspace
        self.uploads_videos_dir = settings.workspace_dir.resolve() / "uploads" / "videos"
        self.jobs_dir = settings.workspace_dir.resolve() / "video_jobs"
        self.uploads_videos_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.videos: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._latest_preview_jpg: Dict[str, bytes] = {}

    def _register_video(self, path: Path, origin: str = "local") -> Dict[str, Any]:
        resolved = path.resolve()
        vid_id = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
        meta = probe_video_meta(resolved)
        entry = {
            "id": vid_id,
            "name": resolved.name,
            "path": str(resolved),
            "origin": origin,
            "size_mb": round(resolved.stat().st_size / (1024 * 1024), 2),
            **meta,
        }
        with self._lock:
            self.videos[vid_id] = entry
        return entry

    def import_video_file(self, path: Path) -> Dict[str, Any]:
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"视频文件不存在: {target}")
        if target.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"不支持的视频格式: {target.suffix}")
        entry = self._register_video(target, origin="local_file")
        self.workspace._record_recent("video_file", target)
        return entry

    def import_video_directory(self, dir_path: Path) -> List[Dict[str, Any]]:
        target = Path(dir_path).expanduser().resolve()
        if not target.is_dir():
            raise FileNotFoundError(f"视频目录不存在: {target}")
        entries: List[Dict[str, Any]] = []
        for cur, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if Path(name).suffix.lower() in VIDEO_SUFFIXES:
                    try:
                        entries.append(self._register_video(Path(cur) / name, origin="local_dir"))
                    except Exception as exc:
                        logger.warning("跳过无法读取的视频 %s: %s", name, exc)
        if not entries:
            raise ValueError(f"目录中未发现支持的视频文件: {target}")
        self.workspace._record_recent("video_dir", target)
        return entries

    def save_uploaded_video(self, filename: str, content: bytes) -> Dict[str, Any]:
        safe = _safe_filename(filename)
        suffix = Path(safe).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise ValueError(f"不支持的视频格式: {filename}")
        dst = self.uploads_videos_dir / safe
        if dst.exists():
            dst = self.uploads_videos_dir / f"{Path(safe).stem}_{int(time.time() * 1000) % 100000}{suffix}"
        dst.write_bytes(content)
        return self._register_video(dst, origin="upload")

    def list_videos(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.videos.values())

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"视频推理任务不存在: {job_id}")
            return dict(job)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            flag = self._cancel_flags.get(job_id)
            if flag:
                flag.set()
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"视频推理任务不存在: {job_id}")
            job["cancelled"] = True
            return dict(job)

    def start_job(self, req: VideoJobStartRequest) -> Dict[str, Any]:
        with self._lock:
            vid = self.videos.get(req.video_id)
            if not vid:
                raise FileNotFoundError(f"视频未导入或不存在: {req.video_id}")
            # 同一时刻仅允许一个重 GPU 视频推理任务，防止显存竞争
            for j in self.jobs.values():
                if j["status"] == "running":
                    raise RuntimeError("已有视频推理任务正在运行，请等待完成或先停止")

            job_id = uuid.uuid4().hex[:10]
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{Path(vid['name']).stem}_segmented.mp4"
            out_path = job_dir / out_name

            total_src = int(vid["frame_count"])
            avail = max(0, (total_src - req.start_frame + req.stride - 1) // req.stride) if total_src > 0 else 0
            est_total = min(avail, req.max_frames) if (req.max_frames and avail > 0) else (req.max_frames or avail)

            job = {
                "job_id": job_id,
                "video_id": vid["id"],
                "video_name": vid["name"],
                "video_path": vid["path"],
                "output_path": str(out_path),
                "output_name": out_name,
                "status": "running",  # running | completed | cancelled | failed
                "processed_frames": 0,
                "total_frames": est_total,
                "output_fps": round(float(vid["fps"]) / req.stride, 2),
                "width": vid["width"],
                "height": vid["height"],
                "speed_fps": 0.0,
                "avg_instances": 0.0,
                "params": req.model_dump(),
                "error": None,
                "cancelled": False,
                "created_at": time.time(),
            }
            cancel_ev = threading.Event()
            self.jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

            t = threading.Thread(
                target=self._run_video_job, args=(job_id, vid, req, out_path, cancel_ev), daemon=True
            )
            t.start()
            return dict(job)

    def _run_video_job(
        self,
        job_id: str,
        vid: Dict[str, Any],
        req: VideoJobStartRequest,
        out_path: Path,
        cancel_ev: threading.Event,
    ) -> None:
        started = time.perf_counter()
        cap = cv2.VideoCapture(vid["path"])
        writer = None
        processed = 0
        total_inst_sum = 0
        try:
            if not cap.isOpened():
                raise OSError(f"无法打开视频: {vid['path']}")
            self.engine.ensure_loaded(half=req.half)

            if req.start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, req.start_frame)

            src_fps = float(vid["fps"]) or 25.0
            out_fps = max(1.0, src_fps / float(req.stride))
            frame_cursor = req.start_frame
            batch_frames: List[np.ndarray] = []
            batch_indices: List[int] = []

            def _flush_batch() -> None:
                nonlocal writer, processed, total_inst_sum
                if not batch_frames:
                    return
                if writer is None:
                    h, w = batch_frames[0].shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                    if not writer.isOpened():
                        raise OSError(f"无法创建输出视频: {out_path}")

                probs = self.engine.predict_probs_u8(batch_frames, half=req.half, clear_cache=False)
                last_vis = None
                for frame, f_idx, prob_u8 in zip(batch_frames, batch_indices, probs):
                    if cancel_ev.is_set():
                        break
                    insts = prob_to_instances(
                        prob_u8=prob_u8,
                        bgr=frame,
                        threshold=req.threshold,
                        min_area=req.min_area,
                        simplify_eps=req.simplify_eps,
                        refine_mode=req.refine_mode,
                        edge_refine=req.refine_mode != "none",
                        fwhm_ratio=req.fwhm_ratio,
                        color_filter=req.color_filter,
                        source="video",
                    )
                    total_inst_sum += len(insts)
                    hud = f"Frame #{f_idx} | {len(insts)} inst | {req.refine_mode.upper()} {req.fwhm_ratio:.2f}"
                    vis = render_instances_overlay(
                        bgr=frame,
                        instances=insts,
                        classes=None,
                        contour_width=req.contour_width,
                        fill_alpha=req.fill_alpha,
                        show_candidates=True,
                        show_labels=True,
                        hud_text=hud,
                    )
                    writer.write(vis)
                    last_vis = vis
                    processed += 1

                if last_vis is not None:
                    ok, jpg = cv2.imencode(".jpg", last_vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        self._latest_preview_jpg[job_id] = jpg.tobytes()

                elapsed = max(time.perf_counter() - started, 1e-6)
                with self._lock:
                    j = self.jobs[job_id]
                    j["processed_frames"] = processed
                    j["speed_fps"] = round(processed / elapsed, 2)
                    j["avg_instances"] = round(total_inst_sum / max(processed, 1), 2)

                batch_frames.clear()
                batch_indices.clear()

            while not cancel_ev.is_set():
                if req.max_frames is not None and (processed + len(batch_frames)) >= req.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if (frame_cursor - req.start_frame) % req.stride == 0:
                    batch_frames.append(frame)
                    batch_indices.append(frame_cursor)
                    if len(batch_frames) >= req.batch_size:
                        _flush_batch()
                frame_cursor += 1

            if not cancel_ev.is_set():
                _flush_batch()

            with self._lock:
                j = self.jobs[job_id]
                j["total_frames"] = processed
                j["status"] = "cancelled" if cancel_ev.is_set() else "completed"
        except Exception as exc:
            logger.exception("视频连续推理失败: %s", job_id)
            with self._lock:
                j = self.jobs[job_id]
                j["status"] = "failed"
                j["error"] = str(exc)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            self.engine.release_cache()

    def get_preview_frame_jpeg(self, job_id: str, frame_index: Optional[int] = None) -> bytes:
        """获取视频推理结果帧（推理中返回最新帧，完成后支持按索引精确逐帧拉取）。"""
        job = self.get_job(job_id)
        if frame_index is None or job["status"] == "running":
            cached = self._latest_preview_jpg.get(job_id)
            if cached:
                return cached
            raise FileNotFoundError("预览帧尚未生成")

        out_path = Path(job["output_path"])
        if not out_path.is_file():
            raise FileNotFoundError("输出视频文件不存在")

        cap = cv2.VideoCapture(str(out_path))
        if not cap.isOpened():
            raise OSError("无法打开输出视频读取帧")
        try:
            total = max(int(job["processed_frames"]), 1)
            clamped = max(0, min(int(frame_index), total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
            ok, frame = cap.read()
            if not ok:
                raise FileNotFoundError(f"无法读取第 {clamped} 帧")
            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok_enc:
                raise RuntimeError("编码预览帧失败")
            return buf.tobytes()
        finally:
            cap.release()

    def get_output_video_path(self, job_id: str) -> Tuple[Path, str]:
        job = self.get_job(job_id)
        p = Path(job["output_path"])
        if not p.is_file():
            raise FileNotFoundError("可视化视频文件尚未生成")
        return p, job["output_name"]

    def extract_source_frame_to_uploads(self, job_id: str, output_frame_index: int) -> Dict[str, Any]:
        """将视频推理中某一帧对应的原图提取到图片标注工作区，便于精标。"""
        job = self.get_job(job_id)
        params = job["params"]
        src_frame_idx = int(params.get("start_frame", 0)) + int(output_frame_index) * int(params.get("stride", 1))
        cap = cv2.VideoCapture(job["video_path"])
        if not cap.isOpened():
            raise OSError("无法打开源视频")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, src_frame_idx)
            ok, frame = cap.read()
            if not ok:
                raise FileNotFoundError(f"源视频第 {src_frame_idx} 帧不可读")
            ok_enc, png = cv2.imencode(".png", frame)
            if not ok_enc:
                raise RuntimeError("编码抽帧 PNG 失败")
            fname = f"{Path(job['video_name']).stem}_frame_{src_frame_idx:06d}.png"
            return self.workspace.save_uploaded_images([(fname, png.tobytes())])
        finally:
            cap.release()
