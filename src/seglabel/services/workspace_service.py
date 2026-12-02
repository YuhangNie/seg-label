"""工作区与图片数据集服务：支持零参数启动、多数据源动态导入、上传、缓存、标注与 YOLO-seg 导出。"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import threading
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ..core.config import DEFAULT_CLASSES, IMAGE_SUFFIXES, Settings
from ..vision.mask_ops import polygon_stats, polygon_to_yolo_line
from ..vision.renderer import render_instances_overlay


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\u4e00-\u9fff]+", "_", base).strip("._")
    return cleaned or f"file_{int(time.time())}"


def _source_project_slug(source_path: Path) -> str:
    digest = hashlib.sha1(str(source_path.resolve()).encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^a-zA-Z0-9_\-]+", "_", source_path.stem or source_path.name).strip("_")[:24] or "dataset"
    return f"{stem}_{digest}"


def read_image_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def read_image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.size


class RoiCache:
    """LRU 缓存最近的局部 ROI BiRefNet 概率图，用于毫秒级调参重切分。"""

    def __init__(self, max_items: int = 24):
        self.max_items = max_items
        self._data: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, entry: Dict[str, Any]) -> str:
        roi_id = hashlib.sha1(f"{time.time_ns()}_{len(self._data)}".encode()).hexdigest()[:12]
        with self._lock:
            self._data[roi_id] = entry
            self._data.move_to_end(roi_id)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)
        return roi_id

    def get(self, roi_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._data.get(roi_id)
            if item is not None:
                self._data.move_to_end(roi_id)
            return item


class WorkspaceService:
    """管理当前激活的图片数据源（目录 / 单图 / 上传集合）、标注缓存与导出。"""

    def __init__(self, settings: Settings):
        self.config = settings
        self.workspace_root = settings.workspace_dir.resolve()
        self.projects_root = self.workspace_root / "projects"
        self.uploads_images_dir = self.workspace_root / "uploads" / "images"
        self.exports_root = self.workspace_root / "exports"
        self.state_file = self.workspace_root / "state.json"

        for d in (self.workspace_root, self.projects_root, self.uploads_images_dir, self.exports_root):
            d.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.source_type: Optional[str] = None  # None | "image_dir" | "single_image" | "uploads"
        self.source_path: Optional[Path] = None
        self.project_dir: Optional[Path] = None
        self.prob_dir: Optional[Path] = None
        self.ann_dir: Optional[Path] = None
        self.project_file: Optional[Path] = None

        self.classes: List[Dict[str, Any]] = [dict(c) for c in DEFAULT_CLASSES]
        self.algo_settings: Dict[str, Any] = settings.default_algo_params()
        self.image_list: List[str] = []
        self.image_status: Dict[str, Dict[str, Any]] = {}
        self.recent_sources: List[Dict[str, str]] = []
        self._last_active: Optional[Dict[str, str]] = None

        self._load_global_state()
        self._auto_restore_last_source()

    def _load_global_state(self) -> None:
        if self.state_file.is_file():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.recent_sources = data.get("recent_sources") or []
                self._last_active = data.get("last_active")
            except Exception:
                self.recent_sources = []
                self._last_active = None

    def _auto_restore_last_source(self) -> None:
        """服务重启或重新打开时自动恢复该用户上次激活的数据源，确保标注无缝衔接。"""
        if not isinstance(self._last_active, dict):
            return
        stype = self._last_active.get("type")
        raw_path = self._last_active.get("path")
        if not raw_path:
            return
        p = Path(raw_path)
        try:
            if stype == "single_image" and p.is_file():
                self.activate_single_image(p)
            elif stype in ("image_dir", "uploads") and p.is_dir():
                self.activate_image_directory(p, source_type=stype)
        except Exception:
            pass

    def _save_global_state(self) -> None:
        last_active = (
            {"type": self.source_type, "path": str(self.source_path)}
            if (self.source_type and self.source_path)
            else self._last_active
        )
        _atomic_write_json(
            self.state_file,
            {
                "recent_sources": self.recent_sources[:12],
                "last_active": last_active,
                "updated_at": time.time(),
            },
        )

    def _record_recent(self, source_type: str, path: Path) -> None:
        p_str = str(path.resolve())
        self.recent_sources = [r for r in self.recent_sources if r.get("path") != p_str]
        self.recent_sources.insert(0, {"type": source_type, "path": p_str, "name": path.name or p_str})
        self.recent_sources = self.recent_sources[:12]
        self._save_global_state()

    @property
    def is_ready(self) -> bool:
        return self.source_path is not None and self.project_dir is not None

    def _ensure_ready(self) -> None:
        if not self.is_ready:
            raise ValueError("当前尚未导入图片数据源，请先在顶部「导入数据源」选择目录或上传图片")

    def discover_quick_paths(self) -> List[Dict[str, str]]:
        """返回本地常用数据目录与历史记录，方便前端一键填入。"""
        picks: List[Dict[str, str]] = []
        seen = set()
        candidates = [
            ("image_dir", self.config.data_dir / "images", "项目图片库 (data/images)"),
            ("video_dir", self.config.data_dir / "videos", "项目视频库 (data/videos)"),
            ("uploads", self.uploads_images_dir, "已上传图片库"),
        ]
        for kind, path, label in candidates:
            if path.exists():
                p_str = str(path.resolve())
                seen.add(p_str)
                picks.append({"type": kind, "path": p_str, "label": label})
        for rec in self.recent_sources:
            p_str = rec.get("path", "")
            if p_str and p_str not in seen and Path(p_str).exists():
                seen.add(p_str)
                picks.append({"type": rec.get("type", "image_dir"), "path": p_str, "label": rec.get("name", p_str)})
        return picks

    # ----------------------------- 数据源激活与扫描 -----------------------------

    def activate_image_directory(self, dir_path: Path, source_type: str = "image_dir") -> Dict[str, Any]:
        target = Path(dir_path).expanduser().resolve()
        if not target.is_dir():
            raise FileNotFoundError(f"图片目录不存在: {target}")

        with self._lock:
            self.source_type = source_type
            self.source_path = target
            self._init_project_dirs(target)
            self._load_or_init_project_meta()
            self._scan_directory_images()
            if source_type != "uploads":
                self._record_recent("image_dir", target)
            else:
                self._save_global_state()
            return self.get_project_info()

    def activate_single_image(self, file_path: Path) -> Dict[str, Any]:
        target = Path(file_path).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"图片文件不存在: {target}")
        if target.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的图片格式: {target.suffix}")

        with self._lock:
            self.source_type = "single_image"
            self.source_path = target
            self._init_project_dirs(target)
            self._load_or_init_project_meta()
            self._scan_single_image()
            self._record_recent("single_image", target)
            return self.get_project_info()

    def save_uploaded_images(self, files: List[Tuple[str, bytes]]) -> Dict[str, Any]:
        saved_names: List[str] = []
        for orig_name, content in files:
            safe = _safe_filename(orig_name)
            suffix = Path(safe).suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                raise ValueError(f"不支持的图片格式: {orig_name}")
            dst = self.uploads_images_dir / safe
            if dst.exists():
                dst = self.uploads_images_dir / f"{Path(safe).stem}_{int(time.time() * 1000) % 100000}{suffix}"
            dst.write_bytes(content)
            saved_names.append(dst.name)

        info = self.activate_image_directory(self.uploads_images_dir, source_type="uploads")
        info["uploaded"] = saved_names
        return info

    def _init_project_dirs(self, source_path: Path) -> None:
        slug = "uploads_images" if self.source_type == "uploads" else _source_project_slug(source_path)
        self.project_dir = self.projects_root / slug
        self.prob_dir = self.project_dir / "prob_cache"
        self.ann_dir = self.project_dir / "annotations"
        self.project_file = self.project_dir / "project.json"
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.prob_dir.mkdir(parents=True, exist_ok=True)
        self.ann_dir.mkdir(parents=True, exist_ok=True)

    def _load_or_init_project_meta(self) -> None:
        self.classes = [dict(c) for c in DEFAULT_CLASSES]
        self.algo_settings = self.config.default_algo_params()
        self.image_status = {}
        if self.project_file and self.project_file.is_file():
            try:
                data = json.loads(self.project_file.read_text(encoding="utf-8"))
                if isinstance(data.get("classes"), list) and data["classes"]:
                    self.classes = data["classes"]
                if isinstance(data.get("settings"), dict):
                    self.algo_settings.update(data["settings"])
                if isinstance(data.get("image_status"), dict):
                    self.image_status = data["image_status"]
            except Exception:
                pass

    def flush_project_meta(self) -> None:
        if not self.is_ready or not self.project_file:
            return
        with self._lock:
            payload = {
                "source_type": self.source_type,
                "source_path": str(self.source_path),
                "classes": self.classes,
                "settings": self.algo_settings,
                "image_status": self.image_status,
                "updated_at": time.time(),
            }
            _atomic_write_json(self.project_file, payload)

    def _summary_from_ann(self, ann: Dict[str, Any], has_prob: bool) -> Dict[str, Any]:
        insts = ann.get("instances") or []
        accepted = sum(1 for x in insts if x.get("status") == "accepted")
        candidate = sum(1 for x in insts if x.get("status") != "accepted")
        status = ann.get("status") or ("segmented" if has_prob else "unsegmented")
        return {
            "status": status,
            "has_prob": has_prob,
            "accepted_count": accepted,
            "candidate_count": candidate,
        }

    def _sync_status_for_list(self, rels: List[str]) -> None:
        self.image_list = rels
        valid_set = set(rels)
        self.image_status = {k: v for k, v in self.image_status.items() if k in valid_set}
        for rel in rels:
            if rel not in self.image_status:
                has_prob = self.prob_path(rel).is_file()
                ann_p = self.ann_path(rel)
                if ann_p.is_file():
                    try:
                        ann = json.loads(ann_p.read_text(encoding="utf-8"))
                        self.image_status[rel] = self._summary_from_ann(ann, has_prob)
                        continue
                    except Exception:
                        pass
                self.image_status[rel] = {
                    "status": "segmented" if has_prob else "unsegmented",
                    "has_prob": has_prob,
                    "accepted_count": 0,
                    "candidate_count": 0,
                }
        self.flush_project_meta()

    def _scan_directory_images(self) -> int:
        assert self.source_path is not None
        found: List[str] = []
        for cur, dirs, files in os.walk(self.source_path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                    rel = (Path(cur) / name).relative_to(self.source_path).as_posix()
                    found.append(rel)
        found.sort()
        self._sync_status_for_list(found)
        return len(found)

    def _scan_single_image(self) -> int:
        assert self.source_path is not None
        self._sync_status_for_list([self.source_path.name])
        return 1

    def rescan(self) -> int:
        self._ensure_ready()
        with self._lock:
            if self.source_type == "single_image":
                return self._scan_single_image()
            return self._scan_directory_images()

    # ----------------------------- 路径解析与读写 -----------------------------

    def image_path(self, rel: str) -> Path:
        self._ensure_ready()
        assert self.source_path is not None
        if self.source_type == "single_image":
            if rel != self.source_path.name:
                raise FileNotFoundError(f"图片不存在: {rel}")
            return self.source_path
        p = (self.source_path / rel).resolve()
        if not str(p).startswith(str(self.source_path)):
            raise ValueError(f"非法图片路径: {rel}")
        if not p.is_file():
            raise FileNotFoundError(f"图片不存在: {rel}")
        return p

    def _rel_stem(self, rel: str) -> Path:
        rp = Path(rel)
        return rp.parent / rp.stem

    def prob_path(self, rel: str) -> Path:
        self._ensure_ready()
        assert self.prob_dir is not None
        return self.prob_dir / self._rel_stem(rel).with_suffix(".png")

    def ann_path(self, rel: str) -> Path:
        self._ensure_ready()
        assert self.ann_dir is not None
        return self.ann_dir / self._rel_stem(rel).with_suffix(".json")

    def has_prob(self, rel: str) -> bool:
        return self.is_ready and self.prob_path(rel).is_file()

    def save_prob_u8(self, rel: str, prob_u8: np.ndarray) -> Path:
        p = self.prob_path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(p), prob_u8, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"无法写入概率缓存: {p}")
        with self._lock:
            entry = self.image_status.setdefault(
                rel,
                {"status": "segmented", "has_prob": True, "accepted_count": 0, "candidate_count": 0},
            )
            entry["has_prob"] = True
            if entry["status"] == "unsegmented":
                entry["status"] = "segmented"
        return p

    def load_prob_u8(self, rel: str) -> Optional[np.ndarray]:
        if not self.is_ready:
            return None
        p = self.prob_path(rel)
        if not p.is_file():
            return None
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

    def load_annotation(self, rel: str) -> Dict[str, Any]:
        ann_p = self.ann_path(rel)
        has_prob = self.has_prob(rel)
        if ann_p.is_file():
            data = json.loads(ann_p.read_text(encoding="utf-8"))
            data["has_prob"] = has_prob
            return data

        w, h = read_image_size(self.image_path(rel))
        return {
            "image": rel,
            "width": w,
            "height": h,
            "status": "segmented" if has_prob else "unsegmented",
            "has_prob": has_prob,
            "params": dict(self.algo_settings),
            "instances": [],
        }

    def save_annotation(
        self,
        rel: str,
        instances: List[Dict[str, Any]],
        status: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        flush_meta: bool = True,
    ) -> Dict[str, Any]:
        if width is None or height is None:
            width, height = read_image_size(self.image_path(rel))

        normalized: List[Dict[str, Any]] = []
        for inst in instances:
            poly = inst.get("polygon") or []
            if len(poly) < 3:
                continue
            bbox, area = polygon_stats(poly)
            normalized.append(
                {
                    "id": str(inst.get("id") or ""),
                    "class_id": inst.get("class_id"),
                    "status": "accepted" if inst.get("status") == "accepted" else "candidate",
                    "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in poly],
                    "bbox": bbox,
                    "area": area,
                    "source": inst.get("source") or "auto",
                    "edited": bool(inst.get("edited", False)),
                }
            )

        has_prob = self.has_prob(rel)
        if status is None:
            status = "segmented" if has_prob else "unsegmented"

        payload = {
            "image": rel,
            "width": int(width),
            "height": int(height),
            "status": status,
            "has_prob": has_prob,
            "params": params if params is not None else dict(self.algo_settings),
            "instances": normalized,
            "updated_at": time.time(),
        }
        _atomic_write_json(self.ann_path(rel), payload)

        with self._lock:
            self.image_status[rel] = self._summary_from_ann(payload, has_prob)
            if flush_meta:
                self.flush_project_meta()
        return payload

    def render_visualization_png(
        self,
        rel: str,
        show_candidates: bool = True,
        contour_width: int = 2,
        fill_alpha: float = 0.22,
    ) -> Tuple[bytes, str]:
        """渲染当前图片的高清可视化效果图并返回 PNG 字节流与下载文件名。"""
        bgr = read_image_bgr(self.image_path(rel))
        ann = self.load_annotation(rel)
        rendered = render_instances_overlay(
            bgr=bgr,
            instances=ann.get("instances") or [],
            classes=self.classes,
            contour_width=contour_width,
            fill_alpha=fill_alpha,
            show_candidates=show_candidates,
            show_labels=True,
        )
        ok, buf = cv2.imencode(".png", rendered)
        if not ok:
            raise RuntimeError("编码可视化图片失败")
        download_name = f"{Path(rel).stem}_segmented.png"
        return buf.tobytes(), download_name

    # ----------------------------- 配置、统计与导出 -----------------------------

    def update_classes(self, classes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cleaned = [
            {
                "id": int(cls.get("id", idx)),
                "name": str(cls.get("name", f"class_{idx}")).strip() or f"class_{idx}",
                "color": str(cls.get("color", "#10b981")),
            }
            for idx, cls in enumerate(classes)
        ]
        with self._lock:
            self.classes = cleaned
            self.flush_project_meta()
        return cleaned

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k in self.algo_settings.keys():
                if k in patch and patch[k] is not None:
                    self.algo_settings[k] = patch[k]
            self.flush_project_meta()
            return dict(self.algo_settings)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            counts = {"unsegmented": 0, "segmented": 0, "done": 0, "empty": 0}
            has_prob = 0
            total_accepted = 0
            for rel in self.image_list:
                info = self.image_status.get(rel, {})
                st = info.get("status", "unsegmented")
                counts[st] = counts.get(st, 0) + 1
                if info.get("has_prob"):
                    has_prob += 1
                total_accepted += int(info.get("accepted_count", 0))
            return {
                "total": len(self.image_list),
                "has_prob": has_prob,
                "unsegmented": counts["unsegmented"],
                "segmented": counts["segmented"],
                "done": counts["done"],
                "empty": counts["empty"],
                "total_accepted_instances": total_accepted,
            }

    def get_project_info(self) -> Dict[str, Any]:
        return {
            "ready": self.is_ready,
            "source_type": self.source_type,
            "source_path": str(self.source_path) if self.source_path else None,
            "project_dir": str(self.project_dir) if self.project_dir else None,
            "classes": self.classes,
            "settings": self.algo_settings,
            "stats": self.get_stats(),
            "quick_paths": self.discover_quick_paths(),
        }

    def list_images_page(
        self, offset: int = 0, limit: int = 100, status_filter: str = "all", query: str = ""
    ) -> Dict[str, Any]:
        if not self.is_ready:
            return {"total": 0, "offset": offset, "limit": limit, "items": []}
        q = query.strip().lower()
        with self._lock:
            filtered = []
            for idx, rel in enumerate(self.image_list):
                info = self.image_status.get(
                    rel,
                    {"status": "unsegmented", "has_prob": False, "accepted_count": 0, "candidate_count": 0},
                )
                if status_filter != "all" and info.get("status") != status_filter:
                    continue
                if q and q not in rel.lower():
                    continue
                filtered.append(
                    {
                        "index": idx,
                        "name": rel,
                        "status": info.get("status", "unsegmented"),
                        "has_prob": bool(info.get("has_prob", False)),
                        "accepted_count": int(info.get("accepted_count", 0)),
                        "candidate_count": int(info.get("candidate_count", 0)),
                    }
                )
            total_filtered = len(filtered)
            items = filtered[offset : offset + limit]
        return {"total": total_filtered, "offset": offset, "limit": limit, "items": items}

    def export_yolo(
        self,
        output_dir: Optional[Path] = None,
        val_ratio: float = 0.2,
        seed: int = 42,
        copy_images: bool = False,
        include_unconfirmed_with_accepted: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_ready()
        assert self.project_dir is not None
        out_dir = Path(output_dir).expanduser().resolve() if output_dir else (self.exports_root / f"yolo_{self.project_dir.name}").resolve()
        val_ratio = min(max(float(val_ratio), 0.0), 0.5)

        valid_class_ids = {int(c["id"]) for c in self.classes}
        export_items: List[Tuple[str, Dict[str, Any]]] = []

        with self._lock:
            rels = list(self.image_list)

        for rel in rels:
            info = self.image_status.get(rel, {})
            st = info.get("status", "unsegmented")
            should_include = st in ("done", "empty") or (
                include_unconfirmed_with_accepted and int(info.get("accepted_count", 0)) > 0
            )
            if not should_include:
                continue
            export_items.append((rel, self.load_annotation(rel)))

        if not export_items:
            raise ValueError("没有可导出的已确认图片（请先将至少一张图标记为「已确认」或「空图」）")

        for sub in ("images", "labels"):
            target = out_dir / sub
            if target.exists():
                shutil.rmtree(target)

        rng = random.Random(int(seed))
        shuffled = list(export_items)
        rng.shuffle(shuffled)

        if val_ratio > 0 and len(shuffled) >= 2:
            val_count = max(1, int(round(len(shuffled) * val_ratio)))
            val_items = shuffled[:val_count]
            train_items = shuffled[val_count:]
        else:
            train_items = shuffled
            val_items = []

        class_counts: Dict[int, int] = {int(c["id"]): 0 for c in self.classes}
        empty_count = 0
        total_instances = 0

        def _write_split(split_name: str, items: List[Tuple[str, Dict[str, Any]]]) -> int:
            nonlocal empty_count, total_instances
            img_split_dir = out_dir / "images" / split_name
            lbl_split_dir = out_dir / "labels" / split_name
            img_split_dir.mkdir(parents=True, exist_ok=True)
            lbl_split_dir.mkdir(parents=True, exist_ok=True)

            for rel, ann in items:
                src_img = self.image_path(rel)
                rel_path = Path(rel)
                dst_img = img_split_dir / rel_path
                dst_lbl = lbl_split_dir / rel_path.with_suffix(".txt")
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                dst_lbl.parent.mkdir(parents=True, exist_ok=True)

                if copy_images:
                    shutil.copy2(src_img, dst_img)
                else:
                    if dst_img.exists() or dst_img.is_symlink():
                        dst_img.unlink()
                    os.symlink(src_img, dst_img)

                w, h = int(ann.get("width", 0)), int(ann.get("height", 0))
                if w <= 0 or h <= 0:
                    w, h = read_image_size(src_img)

                lines: List[str] = []
                if ann.get("status") != "empty":
                    for inst in ann.get("instances") or []:
                        if inst.get("status") != "accepted":
                            continue
                        cid = inst.get("class_id")
                        if cid is None or int(cid) not in valid_class_ids:
                            continue
                        line = polygon_to_yolo_line(int(cid), inst.get("polygon") or [], w, h)
                        if line:
                            lines.append(line)
                            class_counts[int(cid)] = class_counts.get(int(cid), 0) + 1
                            total_instances += 1

                if not lines:
                    empty_count += 1
                dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            return len(items)

        n_train = _write_split("train", train_items)
        n_val = _write_split("val", val_items) if val_items else 0

        sorted_classes = sorted(self.classes, key=lambda c: int(c["id"]))
        (out_dir / "classes.txt").write_text("\n".join(c["name"] for c in sorted_classes) + "\n", encoding="utf-8")

        yaml_lines = [
            f"path: {out_dir}",
            "train: images/train",
            f"val: {'images/val' if n_val > 0 else 'images/train'}",
            "names:",
        ]
        for c in sorted_classes:
            yaml_lines.append(f"  {int(c['id'])}: {c['name']}")
        (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        return {
            "export_name": out_dir.name,
            "output_dir": str(out_dir),
            "data_yaml": str(out_dir / "data.yaml"),
            "total_images": n_train + n_val,
            "skipped_images": len(rels) - (n_train + n_val),
            "train_images": n_train,
            "val_images": n_val,
            "empty_images": empty_count,
            "total_instances": total_instances,
            "class_counts": {c["name"]: class_counts.get(int(c["id"]), 0) for c in sorted_classes},
        }

    def build_export_zip(self, export_name: str) -> Tuple[Path, str]:
        """将当前用户 exports 下的指定 YOLO 导出目录打包为可移植 ZIP（自动解引用软链接图片）。"""
        safe_name = Path(export_name).name
        target_dir = (self.exports_root / safe_name).resolve()
        if not str(target_dir).startswith(str(self.exports_root)) or not target_dir.is_dir():
            raise FileNotFoundError(f"导出目录不存在: {export_name}")

        zip_path = self.exports_root / f"{safe_name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for cur, _, files in os.walk(target_dir):
                for fname in sorted(files):
                    fpath = Path(cur) / fname
                    rel = fpath.relative_to(target_dir).as_posix()
                    # 使用 resolve() 自动将软链接原图写入压缩包，便于下载到任意机器直接训练
                    real_file = fpath.resolve()
                    if real_file.is_file():
                        zf.write(real_file, arcname=rel)
        return zip_path, f"{safe_name}.zip"
