"""BiRefNet 线程安全推理引擎（支持整图批量推理与局部 ROI 高分辨率重推理）。"""

from __future__ import annotations

import gc
import logging
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger("seglabel.vision.engine")


class BiRefNetEngine:
    """懒加载、线程安全的 BiRefNet 推理引擎，默认 FP32（禁用 TF32）高精度。"""

    def __init__(self, weights_dir: Path, device: str = "auto", half: bool = False):
        self.weights_dir = Path(weights_dir)
        self.requested_device = device
        self.half = half
        self._model = None
        self._transform = None
        self._device: Optional[torch.device] = None
        self._last_used_at: float = 0.0
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device_str(self) -> str:
        if self._device is not None:
            return str(self._device)
        if self.requested_device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return self.requested_device

    def _empty_cuda_cache_locked(self) -> None:
        if self._device is not None and self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def release_cache(self) -> None:
        """归还 PyTorch CUDA 缓存分配器中闲置的峰值显存块给驱动。"""
        with self._lock:
            self._empty_cuda_cache_locked()

    def _unload_locked(self, reason: str = "") -> bool:
        if self._model is None:
            return False
        dev = self._device
        self._model = None
        self._transform = None
        self._last_used_at = 0.0
        gc.collect()
        self._empty_cuda_cache_locked()
        suffix = f" ({reason})" if reason else ""
        logger.info("BiRefNet 模型已从 %s 卸载并释放显存%s", dev, suffix)
        return True

    def unload(self) -> bool:
        """主动卸载已加载的模型并释放显存（下次推理时自动按需重新加载）。"""
        with self._lock:
            return self._unload_locked(reason="手动卸载")

    def unload_if_idle(self, idle_seconds: float) -> bool:
        """若模型已空闲超过 idle_seconds 秒则自动卸载；推理进行中直接跳过不阻塞。"""
        if idle_seconds <= 0:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._model is None or self._last_used_at <= 0.0:
                return False
            idle_for = time.monotonic() - self._last_used_at
            if idle_for < idle_seconds:
                return False
            return self._unload_locked(reason=f"空闲 {int(idle_for)}s 自动卸载")
        finally:
            self._lock.release()

    def ensure_loaded(self, half: Optional[bool] = None) -> None:
        with self._lock:
            self._ensure_loaded_locked(half=half)

    def _ensure_loaded_locked(self, half: Optional[bool] = None) -> None:
        target_half = self.half if half is None else bool(half)
        if self._model is not None and target_half == self.half:
            self._last_used_at = time.monotonic()
            return

        if self._model is not None and target_half != self.half:
            self.half = target_half
            if self._device.type == "cuda":
                self._model = self._model.half() if self.half else self._model.float()
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                self._empty_cuda_cache_locked()
            self._last_used_at = time.monotonic()
            return

        if not (self.weights_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"BiRefNet 权重不存在: {self.weights_dir}")

        name = self.requested_device.lower()
        if name == "auto":
            name = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(name)
        if target_half and device.type != "cuda":
            target_half = False

        if device.type == "cuda" and not target_half:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        logger.info("加载 BiRefNet 权重: %s (device=%s, half=%s)", self.weights_dir, device, target_half)
        model = (
            AutoModelForImageSegmentation.from_pretrained(
                str(self.weights_dir), trust_remote_code=True, local_files_only=True
            )
            .to(device)
            .eval()
        )
        model = model.half() if target_half else model.float()

        self._transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self._model = model
        self._device = device
        self.half = target_half
        self._last_used_at = time.monotonic()
        logger.info("BiRefNet 加载完成")

    def predict_probs_u8(
        self,
        bgr_frames: Sequence[np.ndarray],
        half: Optional[bool] = None,
        clear_cache: bool = True,
    ) -> List[np.ndarray]:
        """对一批 BGR 图像推理，返回与原图同尺寸的 uint8 (0..255) 概率图列表（多线程/多用户安全）。"""
        if not bgr_frames:
            return []
        with self._lock:
            self._ensure_loaded_locked(half=half)
            failed = False
            tensors = None
            batch = None
            outputs = None
            probs_t = None
            try:
                tensors = [
                    self._transform(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                    for f in bgr_frames
                ]
                batch = torch.stack(tensors).to(self._device)
                if self.half:
                    batch = batch.half()
                with torch.inference_mode():
                    outputs = self._model(batch)
                    probs_t = outputs[-1].sigmoid()[:, 0].float()
                    preds = probs_t.cpu().numpy()
            except Exception:
                failed = True
                raise
            finally:
                del probs_t, outputs, batch, tensors
                self._last_used_at = time.monotonic()
                if clear_cache or failed:
                    self._empty_cuda_cache_locked()

        results: List[np.ndarray] = []
        for pred, frame in zip(preds, bgr_frames):
            h, w = frame.shape[:2]
            resized = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
            prob_u8 = np.clip(np.rint(resized * 255.0), 0, 255).astype(np.uint8)
            results.append(prob_u8)
        return results

    def predict_roi_prob_u8(
        self,
        bgr: np.ndarray,
        roi_xyxy: Tuple[float, float, float, float],
        pad_ratio: float = 0.22,
        half: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
        """对局部 ROI 框选区域加背景上下文裁剪并高分辨率重跑 BiRefNet。"""
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = roi_xyxy
        rx0 = max(0, min(w - 1, int(np.floor(min(x1, x2)))))
        ry0 = max(0, min(h - 1, int(np.floor(min(y1, y2)))))
        rx1 = max(rx0 + 2, min(w, int(np.ceil(max(x1, x2)))))
        ry1 = max(ry0 + 2, min(h, int(np.ceil(max(y1, y2)))))

        rw, rh = rx1 - rx0, ry1 - ry0
        pad_x = max(int(round(rw * pad_ratio)), 16)
        pad_y = max(int(round(rh * pad_ratio)), 16)

        cx0 = max(0, rx0 - pad_x)
        cy0 = max(0, ry0 - pad_y)
        cx1 = min(w, rx1 + pad_x)
        cy1 = min(h, ry1 + pad_y)

        crop = bgr[cy0:cy1, cx0:cx1]
        crop_prob_u8 = self.predict_probs_u8([crop], half=half)[0]

        inner_x0, inner_y0 = rx0 - cx0, ry0 - cy0
        inner_x1, inner_y1 = rx1 - cx0, ry1 - cy0
        roi_prob_u8 = crop_prob_u8[inner_y0:inner_y1, inner_x0:inner_x1].copy()
        roi_bgr = bgr[ry0:ry1, rx0:rx1].copy()
        return roi_prob_u8, (rx0, ry0, rx1, ry1), roi_bgr
