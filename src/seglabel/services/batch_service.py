"""后台图片批量预分割与纯 CPU 去泛光重提取服务。"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ..schemas.segmentation import BatchStartRequest
from ..vision.engine import BiRefNetEngine
from ..vision.mask_ops import prob_to_instances
from .workspace_service import WorkspaceService, read_image_bgr

logger = logging.getLogger("seglabel.services.batch")


class BatchSegmentService:
    def __init__(self, workspace: WorkspaceService, engine: BiRefNetEngine):
        self.workspace = workspace
        self.engine = engine
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "running": False,
            "processed": 0,
            "total": 0,
            "speed_ips": 0.0,
            "current_image": "",
            "error": None,
            "cancelled": False,
            "started_at": 0.0,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def cancel(self) -> Dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            self.state["cancelled"] = True
            return dict(self.state)

    def start(self, req: BatchStartRequest) -> Dict[str, Any]:
        if not self.workspace.is_ready:
            raise ValueError("尚未导入图片数据源")
        with self._lock:
            if self.state["running"]:
                raise RuntimeError("已有批量分割任务正在运行")

            all_imgs = list(self.workspace.image_list)
            if req.mode == "range":
                s = max(0, req.start_idx)
                e = len(all_imgs) if req.end_idx is None else min(len(all_imgs), req.end_idx)
                targets = all_imgs[s:e]
            elif req.mode == "all":
                targets = all_imgs
            elif req.mode == "cached_reextract":
                targets = [r for r in all_imgs if self.workspace.has_prob(r)]
            else:
                targets = [r for r in all_imgs if not self.workspace.has_prob(r)]

            if req.skip_confirmed:
                targets = [
                    r
                    for r in targets
                    if (self.workspace.image_status.get(r, {}).get("status") not in ("done", "empty"))
                ]

            if not targets:
                return {
                    "running": False,
                    "processed": 0,
                    "total": 0,
                    "speed_ips": 0.0,
                    "current_image": "",
                    "error": None,
                    "cancelled": False,
                    "message": "没有符合条件的图片",
                }

            self._cancel_event.clear()
            self.state = {
                "running": True,
                "processed": 0,
                "total": len(targets),
                "speed_ips": 0.0,
                "current_image": targets[0],
                "error": None,
                "cancelled": False,
                "started_at": time.time(),
            }
            self._thread = threading.Thread(
                target=self._run, args=(targets, req), daemon=True, name="seglabel-batch"
            )
            self._thread.start()
            return dict(self.state)

    def _run(self, targets: List[str], req: BatchStartRequest) -> None:
        started = time.perf_counter()
        processed = 0
        used_gpu = False
        try:
            self.workspace.update_settings(
                {
                    "threshold": req.threshold,
                    "min_area": req.min_area,
                    "simplify_eps": req.simplify_eps,
                    "refine_mode": req.refine_mode,
                    "edge_refine": req.edge_refine,
                    "fwhm_ratio": req.fwhm_ratio,
                    "subpixel_scale": req.subpixel_scale,
                    "color_filter": req.color_filter,
                }
            )
            bs = max(1, req.batch_size)
            for idx in range(0, len(targets), bs):
                if self._cancel_event.is_set():
                    break
                chunk = targets[idx : idx + bs]
                with self._lock:
                    self.state["current_image"] = chunk[0]

                need_infer_idx: List[int] = []
                frames: List[np.ndarray] = []
                cached_probs: Dict[int, np.ndarray] = {}
                for i, rel in enumerate(chunk):
                    bgr = read_image_bgr(self.workspace.image_path(rel))
                    frames.append(bgr)
                    if not req.overwrite_prob:
                        p = self.workspace.load_prob_u8(rel)
                        if p is not None and p.shape[:2] == bgr.shape[:2]:
                            cached_probs[i] = p
                            continue
                    need_infer_idx.append(i)

                if need_infer_idx:
                    used_gpu = True
                    self.engine.ensure_loaded(half=req.half)
                    probs = self.engine.predict_probs_u8(
                        [frames[i] for i in need_infer_idx], half=req.half, clear_cache=False
                    )
                    for i, prob_u8 in zip(need_infer_idx, probs):
                        cached_probs[i] = prob_u8
                        self.workspace.save_prob_u8(chunk[i], prob_u8)

                for i, rel in enumerate(chunk):
                    if self._cancel_event.is_set():
                        break
                    prob_u8 = cached_probs[i]
                    bgr = frames[i]
                    h, w = bgr.shape[:2]
                    existing = self.workspace.load_annotation(rel)
                    kept = [x for x in (existing.get("instances") or []) if x.get("status") == "accepted"]
                    extracted = prob_to_instances(
                        prob_u8=prob_u8,
                        bgr=bgr,
                        threshold=req.threshold,
                        min_area=req.min_area,
                        simplify_eps=req.simplify_eps,
                        refine_mode=req.refine_mode,
                        edge_refine=req.edge_refine and req.refine_mode != "none",
                        fwhm_ratio=req.fwhm_ratio,
                        fwhm_search_in=float(self.workspace.algo_settings.get("fwhm_search_in", 7.0)),
                        fwhm_search_out=float(self.workspace.algo_settings.get("fwhm_search_out", 3.0)),
                        subpixel_scale=req.subpixel_scale,
                        edge_radius=int(self.workspace.algo_settings.get("edge_radius", 4)),
                        edge_min_gradient=float(self.workspace.algo_settings.get("edge_min_gradient", 0.20)),
                        color_filter=req.color_filter,
                        source="auto",
                        class_id=req.auto_class_id if req.auto_accept else None,
                        status="accepted" if req.auto_accept else "candidate",
                    )
                    if req.auto_accept:
                        # 若原本无已接受实例则直接采用自动标注结果，并自动标记 done / empty
                        final_instances = kept if kept else extracted
                        next_status = "done" if final_instances else "empty"
                    else:
                        final_instances = kept + extracted
                        next_status = existing.get("status", "unsegmented")
                        if next_status == "unsegmented":
                            next_status = "segmented"
                    self.workspace.save_annotation(
                        rel=rel,
                        instances=final_instances,
                        status=next_status,
                        params=dict(self.workspace.algo_settings),
                        width=w,
                        height=h,
                        flush_meta=False,
                    )
                    processed += 1

                elapsed = max(time.perf_counter() - started, 1e-6)
                with self._lock:
                    self.state["processed"] = processed
                    self.state["speed_ips"] = round(processed / elapsed, 2)
                if processed % 20 < bs:
                    self.workspace.flush_project_meta()
        except Exception as exc:
            logger.exception("批量分割失败")
            with self._lock:
                self.state["error"] = str(exc)
        finally:
            if used_gpu:
                self.engine.release_cache()
            self.workspace.flush_project_meta()
            with self._lock:
                self.state["running"] = False
