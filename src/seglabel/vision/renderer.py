"""统一的高清晰度可视化渲染器（供图片效果图下载与视频连续推理帧渲染复用）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    clean = (hex_color or "#10b981").lstrip("#")
    if len(clean) == 3:
        clean = "".join(c * 2 for c in clean)
    try:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        return (b, g, r)
    except Exception:
        return (129, 185, 16)


def _palette_bgr(idx: int) -> Tuple[int, int, int]:
    palette = [
        (129, 185, 16),   # Emerald
        (235, 99, 37),    # Blue
        (246, 130, 59),   # Sky
        (11, 158, 245),   # Amber
        (153, 72, 236),   # Pink
        (247, 85, 168),   # Violet
    ]
    return palette[idx % len(palette)]


def render_instances_overlay(
    bgr: np.ndarray,
    instances: Sequence[Dict[str, Any]],
    classes: Optional[Sequence[Dict[str, Any]]] = None,
    contour_width: int = 2,
    fill_alpha: float = 0.20,
    show_candidates: bool = True,
    show_labels: bool = True,
    hud_text: Optional[str] = None,
) -> np.ndarray:
    """在原图上绘制高精度抗锯齿多边形轮廓、半透明填充与类别标签。"""
    class_map: Dict[int, Dict[str, Any]] = {}
    if classes:
        for c in classes:
            class_map[int(c["id"])] = c

    out = bgr.copy()
    fill_layer = bgr.copy() if fill_alpha > 0 else None

    drawn_items = []
    for idx, inst in enumerate(instances):
        is_accepted = inst.get("status") == "accepted"
        if not is_accepted and not show_candidates:
            continue
        poly = inst.get("polygon") or []
        if len(poly) < 3:
            continue

        cid = inst.get("class_id")
        if is_accepted and cid is not None and int(cid) in class_map:
            cls = class_map[int(cid)]
            color = _hex_to_bgr(str(cls.get("color", "#10b981")))
            label = str(cls.get("name", f"class_{cid}"))
        elif is_accepted:
            color = _palette_bgr(idx)
            label = f"class_{cid}"
        else:
            color = _palette_bgr(idx) if not classes else (11, 158, 245)  # 候选默认琥珀色/多色
            label = f"#{idx + 1}"

        # 连续图像坐标转像素索引绘制（-0.5 与 Canvas 中心完全一致）
        pts = np.rint(np.asarray(poly, dtype=np.float32) - 0.5).astype(np.int32).reshape(-1, 1, 2)
        if fill_layer is not None:
            cv2.fillPoly(fill_layer, [pts], color)
        drawn_items.append((pts, color, label, inst.get("bbox")))

    if fill_layer is not None and drawn_items:
        cv2.addWeighted(fill_layer, float(fill_alpha), out, 1.0 - float(fill_alpha), 0.0, out)

    for pts, color, label, bbox in drawn_items:
        cv2.polylines(out, [pts], True, color, thickness=max(1, int(contour_width)), lineType=cv2.LINE_AA)
        if show_labels and bbox:
            tx = max(2, int(round(bbox[0])))
            ty = max(18, int(round(bbox[1])) - 4)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (tx, ty - th - 6), (tx + tw + 8, ty + 2), color, -1)
            cv2.putText(out, label, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    if hud_text:
        (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        overlay = out.copy()
        cv2.rectangle(overlay, (12, 12), (24 + tw, 24 + th), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
        cv2.putText(out, hud_text, (18, 18 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (248, 250, 252), 1, cv2.LINE_AA)

    return out
