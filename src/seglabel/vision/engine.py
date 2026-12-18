"""BiRefNet / BiRefNet_HR 线程安全推理引擎（支持 2048/1024 自动分辨率、安全微批与 ROI 重推理）。"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import sys
import threading
import time
import types
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger("seglabel.vision.engine")


def _detect_model_profile(weights_dir: Path) -> Tuple[str, Tuple[int, int]]:
    """根据权重目录名或 config.json 自动识别模型变体与推荐分辨率。"""
    name_hint = weights_dir.name.lower()
    cfg_file = weights_dir / "config.json"
    repo_hint = ""
    if cfg_file.is_file():
        try:
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            repo_hint = str(cfg_data.get("_name_or_path") or "").lower()
        except Exception:
            pass

    combined = f"{name_hint} {repo_hint}"
    if "birefnet_hr" in combined or "birefnet-hr" in combined or name_hint.endswith("_hr"):
        return "BiRefNet_HR", (2048, 2048)
    if "lite-2k" in combined or "lite_2k" in combined:
        return "BiRefNet_lite-2K", (2560, 1440)
    if "512" in combined:
        return "BiRefNet_512", (512, 512)
    return "BiRefNet", (1024, 1024)


def _normalize_input_size(
    input_size: Optional[Union[int, Tuple[int, int]]],
    fallback: Tuple[int, int],
) -> Tuple[int, int]:
    if input_size is None:
        return fallback
    if isinstance(input_size, int):
        return (int(input_size), int(input_size))
    return (int(input_size[0]), int(input_size[1]))


def _ensure_fallback_shims() -> None:
    """在缺少 transformers 或 einops 的精简环境中，为本地 BiRefNet 代码提供最小内存兼容层。"""
    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ModuleNotFoundError:
            tf_shim = types.ModuleType("transformers")

            class PreTrainedConfig:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            class PreTrainedModel(nn.Module):
                def __init__(self, config, *args, **kwargs):
                    super().__init__()
                    self.config = config

                def post_init(self):
                    if hasattr(self, "_init_weights"):
                        self.apply(self._init_weights)

            tf_shim.PreTrainedConfig = PreTrainedConfig
            tf_shim.PretrainedConfig = PreTrainedConfig
            tf_shim.PreTrainedModel = PreTrainedModel
            sys.modules["transformers"] = tf_shim

    if "einops" not in sys.modules:
        try:
            import einops  # noqa: F401
        except ModuleNotFoundError:
            ein_shim = types.ModuleType("einops")

            def rearrange(tensor: torch.Tensor, pattern: str, hg: int = 1, wg: int = 1) -> torch.Tensor:
                if pattern == "b c (hg h) (wg w) -> (b hg wg) c h w":
                    b, c, H, W = tensor.shape
                    h, w = H // hg, W // wg
                    return (
                        tensor.reshape(b, c, hg, h, wg, w)
                        .permute(0, 2, 4, 1, 3, 5)
                        .reshape(b * hg * wg, c, h, w)
                    )
                if pattern == "b c (hg h) (wg w) -> b (c hg wg) h w":
                    b, c, H, W = tensor.shape
                    h, w = H // hg, W // wg
                    return (
                        tensor.reshape(b, c, hg, h, wg, w)
                        .permute(0, 1, 2, 4, 3, 5)
                        .reshape(b, c * hg * wg, h, w)
                    )
                if pattern == "b c (h hg) (w wg) -> b (c hg wg) h w":
                    b, c, H, W = tensor.shape
                    h, w = H // hg, W // wg
                    return (
                        tensor.reshape(b, c, h, hg, w, wg)
                        .permute(0, 1, 3, 5, 2, 4)
                        .reshape(b, c * hg * wg, h, w)
                    )
                if pattern == "(b hg wg) c h w -> b c (hg h) (wg w)":
                    bhw, c, h, w = tensor.shape
                    b = bhw // (hg * wg)
                    return (
                        tensor.reshape(b, hg, wg, c, h, w)
                        .permute(0, 3, 1, 4, 2, 5)
                        .reshape(b, c, hg * h, wg * w)
                    )
                raise NotImplementedError(f"Unsupported rearrange pattern: {pattern}")

            ein_shim.rearrange = rearrange
            sys.modules["einops"] = ein_shim


def _load_local_birefnet_direct(weights_dir: Path) -> nn.Module:
    """不依赖 transformers AutoModel，直接从本地 BiRefNet 目录 + model.safetensors 严格加载。"""
    from safetensors.torch import load_file

    _ensure_fallback_shims()
    pkg_name = f"_seglabel_birefnet_{abs(hash(str(weights_dir.resolve()))) % 10**9}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(weights_dir)]
        sys.modules[pkg_name] = pkg

    def _load_sub(mod_name: str, path: Path):
        full = f"{pkg_name}.{mod_name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载本地模型模块: {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load_sub("BiRefNet_config", weights_dir / "BiRefNet_config.py")
    net_mod = _load_sub("birefnet", weights_dir / "birefnet.py")
    cfg = cfg_mod.BiRefNetConfig(bb_pretrained=False)
    model = net_mod.BiRefNet(bb_pretrained=False, config=cfg)
    state_dict = load_file(str(weights_dir / "model.safetensors"))
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    return model


class BiRefNetEngine:
    """懒加载、线程安全的 BiRefNet / BiRefNet_HR 推理引擎。"""

    def __init__(
        self,
        weights_dir: Path,
        device: str = "auto",
        half: bool = False,
        input_size: Optional[Union[int, Tuple[int, int]]] = None,
    ):
        self.weights_dir = Path(weights_dir)
        self.requested_device = device
        self.half = bool(half)
        detected_name, detected_size = _detect_model_profile(self.weights_dir)
        self.model_name: str = detected_name
        self.input_size: Tuple[int, int] = _normalize_input_size(input_size, detected_size)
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

    def _safe_micro_batch_size(self) -> int:
        """高分辨率（2048×2048）下自动限制单次前向微批大小，防止显存 OOM。"""
        pixels = self.input_size[0] * self.input_size[1]
        if pixels >= 2048 * 2048:
            return 2 if self.half else 1
        return 8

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
        logger.info("%s 模型已从 %s 卸载并释放显存%s", self.model_name, dev, suffix)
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
            if self._device is not None and self._device.type != "cuda":
                target_half = False
            self.half = target_half
            if self._device is not None and self._device.type == "cuda":
                self._model = self._model.half() if self.half else self._model.float()
                if not self.half:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                self._empty_cuda_cache_locked()
            self._last_used_at = time.monotonic()
            return

        if not (self.weights_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"{self.model_name} 权重不存在: {self.weights_dir}")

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

        logger.info(
            "加载 %s 权重: %s (device=%s, input_size=%dx%d, half=%s)",
            self.model_name,
            self.weights_dir,
            device,
            self.input_size[0],
            self.input_size[1],
            target_half,
        )

        model = None
        try:
            from transformers import AutoModelForImageSegmentation

            model = AutoModelForImageSegmentation.from_pretrained(
                str(self.weights_dir), trust_remote_code=True, local_files_only=True
            )
        except ImportError as exc:
            logger.info("检测到缺少可选包 (%s)，使用本地 safetensors 直连加载 %s", getattr(exc, "name", exc), self.model_name)
            model = _load_local_birefnet_direct(self.weights_dir)

        model = model.to(device).eval()
        model = model.half() if target_half else model.float()

        self._transform = transforms.Compose(
            [
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self._model = model
        self._device = device
        self.half = target_half
        self._last_used_at = time.monotonic()
        logger.info("%s 加载完成", self.model_name)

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
            micro_bs = self._safe_micro_batch_size()
            failed = False
            preds_all: List[np.ndarray] = []
            try:
                for start in range(0, len(bgr_frames), micro_bs):
                    chunk = bgr_frames[start : start + micro_bs]
                    tensors = [
                        self._transform(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                        for f in chunk
                    ]
                    batch = torch.stack(tensors).to(self._device)
                    if self.half:
                        batch = batch.half()
                    try:
                        with torch.inference_mode():
                            outputs = self._model(batch)
                            probs_t = outputs[-1].sigmoid()[:, 0].float()
                            preds = probs_t.cpu().numpy()
                            preds_all.extend(preds)
                    finally:
                        del batch, tensors
            except Exception:
                failed = True
                raise
            finally:
                self._last_used_at = time.monotonic()
                if clear_cache or failed:
                    self._empty_cuda_cache_locked()

        results: List[np.ndarray] = []
        for pred, frame in zip(preds_all, bgr_frames):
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
