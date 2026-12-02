"""高精度掩码与多边形处理模块（去泛光物理半峰定边 + 4× 亚像素轮廓 + 几何算子）。"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def new_instance_id() -> str:
    return uuid.uuid4().hex[:10]


def image_edge_strength(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(cv2.magnitude(gx, gy) / 512.0, 0.0, 1.0)


def linear_optical_intensity(bgr: np.ndarray) -> np.ndarray:
    """将 sRGB BGR 线性化至物理光强场 (gamma=2.2, Rec.709)，抑制暗部泛光在 sRGB 下的非线性抬升。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    lin = np.power(np.clip(rgb, 0.0, 1.0), 2.2)
    return (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]).astype(np.float32)


def _circular_median3(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 5:
        return arr
    return np.median(np.stack([np.roll(arr, 1), arr, np.roll(arr, -1)], axis=0), axis=0).astype(np.float32)


def _circular_gaussian_smooth(arr: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    n = len(arr)
    if n < 5 or sigma <= 0:
        return arr
    rad = min(int(np.ceil(sigma * 3.0)), n // 2)
    if rad < 1:
        return arr
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([arr[-rad:], arr, arr[:rad]])
    return np.convolve(padded, k, mode="valid").astype(np.float32)


def debloom_normal_fwhm(
    bgr: np.ndarray,
    binary_mask: np.ndarray,
    fwhm_ratio: float = 0.45,
    search_in: float = 7.0,
    search_out: float = 3.0,
    subpixel_scale: int = 4,
    simplify_eps: float = 0.25,
    smooth_sigma: float = 1.2,
    optical_lum: Optional[np.ndarray] = None,
) -> Optional[List[List[float]]]:
    """向量化法线射线物理半峰精修 (Normal-Ray Optical FWHM) + 4× 亚像素外轮廓提取。"""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    nz = cv2.findNonZero(mask_u8)
    if nz is None:
        return None

    h_full, w_full = mask_u8.shape
    x, y, bw, bh = cv2.boundingRect(nz)
    pad = int(np.ceil(max(search_in, search_out))) + 6
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w_full, x + bw + pad), min(h_full, y + bh + pad)

    sub_bin = mask_u8[y0:y1, x0:x1]
    sh, sw = sub_bin.shape
    lum = optical_lum[y0:y1, x0:x1] if optical_lum is not None else linear_optical_intensity(bgr[y0:y1, x0:x1])

    dil = cv2.dilate(sub_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bg_ring = (dil > 0) & (sub_bin == 0)
    bg_floor = float(np.percentile(lum[bg_ring], 20)) if bg_ring.any() else 0.0
    lum_c = np.maximum(lum - bg_floor, 0.0)

    in_vals = lum_c[sub_bin > 0]
    if in_vals.size < 4:
        return None
    global_peak = float(np.percentile(in_vals, 92))
    if global_peak < 1e-4:
        return None

    contours, _ = cv2.findContours(sub_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 8:
        return None

    sdf = cv2.distanceTransform(sub_bin, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - sub_bin, cv2.DIST_L2, 5)
    sdf = cv2.GaussianBlur(sdf, (5, 5), 1.0)
    nx = cv2.Sobel(sdf, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(sdf, cv2.CV_32F, 0, 1, ksize=3)

    xy = cnt[:, 0, :].astype(np.float32)
    ix = np.clip(xy[:, 0].astype(np.intp), 0, sw - 1)
    iy = np.clip(xy[:, 1].astype(np.intp), 0, sh - 1)
    dx, dy = nx[iy, ix], ny[iy, ix]
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    dx /= norm
    dy /= norm

    eff_in = min(float(search_in), max(2.5, min(bw, bh) * 0.35))
    step_sz = 0.25
    steps = np.arange(-float(search_out), eff_in + 1e-5, step_sz, dtype=np.float32)
    n_pts = len(xy)
    n_steps = len(steps)

    sx = np.clip(xy[:, 0, None] + dx[:, None] * steps[None, :], 0, sw - 1).astype(np.float32)
    sy = np.clip(xy[:, 1, None] + dy[:, None] * steps[None, :], 0, sh - 1).astype(np.float32)
    profile = cv2.remap(lum_c, sx, sy, cv2.INTER_LINEAR)

    in_start = int(np.searchsorted(steps, -0.5))
    prof_in = profile[:, in_start:]
    m_in = prof_in.shape[1]
    min_valid_peak = 0.18 * global_peak

    running_max = np.maximum.accumulate(prof_in, axis=1)
    dropped = (running_max >= min_valid_peak) & (prof_in < 0.65 * running_max)
    first_drop = np.where(dropped.any(axis=1), dropped.argmax(axis=1), m_in)

    before_drop = np.arange(m_in)[None, :] < first_drop[:, None]
    masked_in = np.where(before_drop, prof_in, -1.0)
    peak_rel = masked_in.argmax(axis=1)
    p_max = masked_in[np.arange(n_pts), peak_rel]
    peak_k = in_start + peak_rel

    valid_peak = p_max >= min_valid_peak
    ref_peak = np.maximum(p_max, 0.35 * global_peak)
    target_val = float(fwhm_ratio) * ref_peak

    before_peak = np.arange(n_steps)[None, :] <= peak_k[:, None]
    above = profile >= target_val[:, None]
    prev_below = np.zeros_like(above)
    prev_below[:, 1:] = ~above[:, :-1]
    crossings = above & prev_below & before_peak
    has_cross = crossings.any(axis=1)
    cross_k = crossings.argmax(axis=1)

    rows = np.arange(n_pts)
    prev_k = np.maximum(cross_k - 1, 0)
    v_curr = profile[rows, cross_k]
    v_prev = profile[rows, prev_k]
    denom = np.maximum(v_curr - v_prev, 1e-6)
    frac = np.clip((target_val - v_prev) / denom, 0.0, 1.0)
    t_cross = steps[prev_k] + frac * step_sz

    starts_above = (~has_cross) & above[:, 0]
    valid = valid_peak & (has_cross | starts_above)
    if int(valid.sum()) < 4:
        return None

    offsets = np.where(has_cross, t_cross, float(steps[0])).astype(np.float32)
    if not valid.all():
        v_idx = np.flatnonzero(valid)
        ext_idx = np.concatenate([v_idx - n_pts, v_idx, v_idx + n_pts])
        ext_val = np.concatenate([offsets[v_idx], offsets[v_idx], offsets[v_idx]])
        offsets = np.interp(np.arange(n_pts), ext_idx, ext_val).astype(np.float32)

    offsets = _circular_median3(offsets)
    offsets = _circular_gaussian_smooth(offsets, sigma=smooth_sigma)

    moved = np.empty_like(xy)
    moved[:, 0] = np.clip(xy[:, 0] + dx * offsets, 0, sw - 1)
    moved[:, 1] = np.clip(xy[:, 1] + dy * offsets, 0, sh - 1)

    S = max(1, int(subpixel_scale))
    up_mask = np.zeros((sh * S, sw * S), dtype=np.uint8)
    pts_up = np.rint((moved + 0.5) * S - 0.5).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(up_mask, [pts_up], 1)
    if S >= 4:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(up_mask, cv2.MORPH_OPEN, k_open)
        if opened.any():
            up_mask = opened

    up_cnts, _ = cv2.findContours(up_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not up_cnts:
        return None
    best_cnt = max(up_cnts, key=cv2.contourArea)
    out_xy = best_cnt.reshape(-1, 2).astype(np.float32)
    out_xy = (out_xy + 0.5) / float(S)
    out_xy[:, 0] += x0
    out_xy[:, 1] += y0

    if simplify_eps > 0:
        approx = cv2.approxPolyDP(out_xy.reshape(-1, 1, 2), float(simplify_eps), True)
        if len(approx) >= 3:
            out_xy = approx.reshape(-1, 2)

    return [[round(float(px), 2), round(float(py), 2)] for px, py in out_xy]


def refine_binary_outer(
    bgr: np.ndarray,
    binary_mask: np.ndarray,
    radius: int = 4,
    min_gradient: float = 0.20,
    strength: Optional[np.ndarray] = None,
) -> np.ndarray:
    """传统梯度法线峰值搜索（适用于非发光普通目标）。"""
    binary = (binary_mask > 0).astype(np.uint8)
    if binary.max() == 0 or binary.min() == 1:
        return binary * 255
    if strength is None:
        strength = image_edge_strength(bgr)

    nz = cv2.findNonZero(binary)
    if nz is None:
        return binary * 255
    x, y, bw, bh = cv2.boundingRect(nz)
    h_full, w_full = binary.shape
    pad = radius + 3
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + bw + pad, w_full), min(y + bh + pad, h_full)

    sub_bin = binary[y0:y1, x0:x1]
    sub_str = strength[y0:y1, x0:x1]

    signed = cv2.distanceTransform(sub_bin, cv2.DIST_L2, 3) - cv2.distanceTransform(
        1 - sub_bin, cv2.DIST_L2, 3
    )
    nx = cv2.Sobel(signed, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(signed, cv2.CV_32F, 0, 1, ksize=3)

    contours, _ = cv2.findContours(sub_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return binary * 255

    h, w = sub_bin.shape
    steps = np.arange(-radius, radius + 1, dtype=np.float32)
    moved = []
    for contour in contours:
        if len(contour) < 8:
            moved.append(contour)
            continue
        xy = contour[:, 0, :].astype(np.float32)
        ix = np.clip(xy[:, 0].astype(np.intp), 0, w - 1)
        iy = np.clip(xy[:, 1].astype(np.intp), 0, h - 1)
        dx, dy = nx[iy, ix], ny[iy, ix]
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        dx, dy = dx / norm, dy / norm

        sample_x = np.clip(xy[:, 0, None] + dx[:, None] * steps, 0, w - 1).astype(np.float32)
        sample_y = np.clip(xy[:, 1, None] + dy[:, None] * steps, 0, h - 1).astype(np.float32)
        edges = cv2.remap(sub_str, sample_x, sample_y, cv2.INTER_LINEAR)
        scores = edges - 0.25 * np.abs(steps)[None, :] / max(radius, 1)
        best = scores.argmax(axis=1)
        offsets = steps[best]
        offsets[edges[np.arange(len(xy)), best] < min_gradient] = 0.0
        offsets = (2.0 * offsets + np.roll(offsets, 1) + np.roll(offsets, -1)) / 4.0
        xy[:, 0] = np.clip(xy[:, 0] + dx * offsets, 0, w - 1)
        xy[:, 1] = np.clip(xy[:, 1] + dy * offsets, 0, h - 1)
        moved.append(np.rint(xy).astype(np.int32).reshape(-1, 1, 2))

    out_sub = np.zeros_like(sub_bin)
    cv2.drawContours(out_sub, moved, -1, 1, thickness=cv2.FILLED)
    refined = np.zeros((h_full, w_full), dtype=np.uint8)
    refined[y0:y1, x0:x1] = out_sub * 255
    return refined


def simplify_contour(contour: np.ndarray, epsilon: float = 0.25, center_offset: float = 0.5) -> List[List[float]]:
    """将 OpenCV 像素索引轮廓简化为连续图像坐标 [[x, y], ...]。"""
    eps = float(epsilon) if epsilon > 0 else 0.01
    approx = cv2.approxPolyDP(contour, eps, True)
    if len(approx) >= 3:
        contour = approx
    pts = contour.reshape(-1, 2)
    return [[round(float(x) + center_offset, 2), round(float(y) + center_offset, 2)] for x, y in pts]


def polygon_stats(polygon: Sequence[Sequence[float]]) -> Tuple[List[float], float]:
    if len(polygon) < 3:
        return [0.0, 0.0, 0.0, 0.0], 0.0
    arr = np.asarray(polygon, dtype=np.float32)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    area = float(cv2.contourArea(arr))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], round(area, 2)


def make_instance(
    polygon: List[List[float]],
    class_id: Optional[int] = None,
    status: str = "candidate",
    source: str = "auto",
    edited: bool = False,
    instance_id: Optional[str] = None,
) -> Dict[str, Any]:
    bbox, area = polygon_stats(polygon)
    return {
        "id": instance_id or new_instance_id(),
        "class_id": class_id,
        "status": status,
        "polygon": polygon,
        "bbox": bbox,
        "area": area,
        "source": source,
        "edited": edited,
    }


def _passes_color_filter(hsv: np.ndarray, comp_mask: np.ndarray, color_filter: str) -> bool:
    if color_filter in (None, "", "all"):
        return True
    nz = cv2.findNonZero(comp_mask)
    if nz is None:
        return False
    x, y, bw, bh = cv2.boundingRect(nz)
    sub_mask = comp_mask[y : y + bh, x : x + bw] > 0
    sub_hsv = hsv[y : y + bh, x : x + bw]
    h_ch = sub_hsv[:, :, 0][sub_mask]
    s_ch = sub_hsv[:, :, 1][sub_mask]
    v_ch = sub_hsv[:, :, 2][sub_mask]

    colored = (v_ch >= 50) & (s_ch >= 45)
    total_bright = int((v_ch >= 50).sum())
    if total_bright == 0 or int(colored.sum()) == 0:
        return False
    if float(colored.sum()) / float(total_bright) < 0.15:
        return False

    hc = h_ch[colored]
    denom = max(int(colored.sum()), 1)
    blue_cnt = int(((hc >= 85) & (hc <= 135)).sum())
    red_cnt = int(((hc <= 10) | (hc >= 165)).sum())

    if color_filter == "blue":
        return (blue_cnt / denom) >= 0.45
    if color_filter == "red":
        return (red_cnt / denom) >= 0.45
    if color_filter == "blue_red":
        return ((blue_cnt + red_cnt) / denom) >= 0.45
    return True


def binary_to_instances(
    binary: np.ndarray,
    bgr: Optional[np.ndarray] = None,
    min_area: int = 60,
    simplify_eps: float = 0.25,
    refine_mode: str = "fwhm",
    edge_refine: bool = True,
    fwhm_ratio: float = 0.45,
    fwhm_search_in: float = 7.0,
    fwhm_search_out: float = 3.0,
    subpixel_scale: int = 4,
    edge_radius: int = 4,
    edge_min_gradient: float = 0.20,
    color_filter: str = "all",
    source: str = "auto",
    class_id: Optional[int] = None,
    status: str = "candidate",
    offset_xy: Tuple[int, int] = (0, 0),
) -> List[Dict[str, Any]]:
    """从二值掩码提取连通域外轮廓并执行去泛光半峰/梯度精修。"""
    mask_u8 = (binary > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []

    eff_mode = refine_mode if (edge_refine and bgr is not None) else "none"
    optical_lum = linear_optical_intensity(bgr) if (eff_mode == "fwhm" and bgr is not None) else None
    grad_strength = image_edge_strength(bgr) if (eff_mode == "gradient" and bgr is not None) else None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if (bgr is not None and color_filter not in (None, "", "all")) else None

    ox, oy = offset_xy
    instances: List[Dict[str, Any]] = []

    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue

        comp_mask = None
        if hsv is not None or eff_mode in ("fwhm", "gradient"):
            comp_mask = np.zeros_like(mask_u8)
            cv2.drawContours(comp_mask, [cnt], -1, 1, thickness=cv2.FILLED)

        if hsv is not None and not _passes_color_filter(hsv, comp_mask, color_filter):
            continue

        poly: Optional[List[List[float]]] = None
        if eff_mode == "fwhm" and bgr is not None:
            poly = debloom_normal_fwhm(
                bgr=bgr,
                binary_mask=comp_mask,
                fwhm_ratio=fwhm_ratio,
                search_in=fwhm_search_in,
                search_out=fwhm_search_out,
                subpixel_scale=subpixel_scale,
                simplify_eps=simplify_eps,
                optical_lum=optical_lum,
            )
            if poly is not None:
                _, refined_area = polygon_stats(poly)
                if refined_area < max(min_area * 0.4, 12):
                    continue
        elif eff_mode == "gradient" and bgr is not None:
            refined = refine_binary_outer(
                bgr, comp_mask, radius=edge_radius, min_gradient=edge_min_gradient, strength=grad_strength
            )
            sub_cnts, _ = cv2.findContours(
                (refined > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if not sub_cnts:
                continue
            cnt = max(sub_cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) < min_area:
                continue

        if poly is None:
            poly = simplify_contour(cnt, simplify_eps)
        if len(poly) < 3:
            continue

        if ox != 0 or oy != 0:
            poly = [[round(p[0] + ox, 2), round(p[1] + oy, 2)] for p in poly]
        instances.append(make_instance(poly, class_id=class_id, status=status, source=source, edited=False))

    instances.sort(key=lambda item: item["area"], reverse=True)
    return instances


def prob_to_instances(
    prob_u8: np.ndarray,
    bgr: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    min_area: int = 60,
    simplify_eps: float = 0.25,
    refine_mode: str = "fwhm",
    edge_refine: bool = True,
    fwhm_ratio: float = 0.45,
    fwhm_search_in: float = 7.0,
    fwhm_search_out: float = 3.0,
    subpixel_scale: int = 4,
    edge_radius: int = 4,
    edge_min_gradient: float = 0.20,
    color_filter: str = "all",
    source: str = "auto",
    class_id: Optional[int] = None,
    status: str = "candidate",
) -> List[Dict[str, Any]]:
    thr_val = max(1, min(255, int(round(float(threshold) * 255.0))))
    binary = (prob_u8 >= thr_val).astype(np.uint8)
    return binary_to_instances(
        binary=binary,
        bgr=bgr,
        min_area=min_area,
        simplify_eps=simplify_eps,
        refine_mode=refine_mode,
        edge_refine=edge_refine,
        fwhm_ratio=fwhm_ratio,
        fwhm_search_in=fwhm_search_in,
        fwhm_search_out=fwhm_search_out,
        subpixel_scale=subpixel_scale,
        edge_radius=edge_radius,
        edge_min_gradient=edge_min_gradient,
        color_filter=color_filter,
        source=source,
        class_id=class_id,
        status=status,
    )


def merge_polygons(
    polygons: Sequence[Sequence[Sequence[float]]],
    height: int,
    width: int,
    mode: str = "tight",
    simplify_eps: float = 0.25,
    bridge_width: int = 2,
) -> Optional[List[List[float]]]:
    valid = [p for p in polygons if len(p) >= 3]
    if not valid:
        return None
    if len(valid) == 1:
        return [[round(float(x), 2), round(float(y), 2)] for x, y in valid[0]]

    if mode == "convex":
        all_pts = np.vstack([np.asarray(p, dtype=np.float32) for p in valid])
        hull = cv2.convexHull(all_pts)
        pts = hull.reshape(-1, 2)
        return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]

    all_pts = np.vstack([np.asarray(p, dtype=np.float32) for p in valid])
    pad = max(bridge_width + 4, 8)
    x0 = max(int(np.floor(all_pts[:, 0].min())) - pad, 0)
    y0 = max(int(np.floor(all_pts[:, 1].min())) - pad, 0)
    x1 = min(int(np.ceil(all_pts[:, 0].max())) + pad + 1, width)
    y1 = min(int(np.ceil(all_pts[:, 1].max())) + pad + 1, height)
    sub_w, sub_h = max(x1 - x0, 1), max(y1 - y0, 1)

    canvas = np.zeros((sub_h, sub_w), dtype=np.uint8)
    for poly in valid:
        pts = np.rint(np.asarray(poly, dtype=np.float32) - np.array([x0 + 0.5, y0 + 0.5], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(canvas, [pts], 1)

    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    if len(contours) > 1:
        comp_pts = []
        for cnt in contours:
            pts = cnt.reshape(-1, 2)
            if len(pts) > 400:
                pts = pts[:: max(len(pts) // 400, 1)]
            comp_pts.append(pts.astype(np.float32))

        connected = {0}
        remaining = set(range(1, len(comp_pts)))
        bw = max(int(bridge_width), 2)

        while remaining:
            best_dist = float("inf")
            best_pair = None
            best_j = -1
            for i in connected:
                pa = comp_pts[i]
                for j in remaining:
                    pb = comp_pts[j]
                    diff = pa[:, None, :] - pb[None, :, :]
                    d2 = (diff[:, :, 0] ** 2) + (diff[:, :, 1] ** 2)
                    idx = int(np.argmin(d2))
                    dist = float(d2.flat[idx])
                    if dist < best_dist:
                        best_dist = dist
                        ia, ib = divmod(idx, pb.shape[0])
                        best_pair = (
                            (int(round(pa[ia, 0])), int(round(pa[ia, 1]))),
                            (int(round(pb[ib, 0])), int(round(pb[ib, 1]))),
                        )
                        best_j = j
            if best_pair is not None:
                cv2.line(canvas, best_pair[0], best_pair[1], 1, thickness=bw)
            connected.add(best_j)
            remaining.remove(best_j)

        contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None

    merged_cnt = max(contours, key=cv2.contourArea)
    poly = simplify_contour(merged_cnt, simplify_eps)
    if len(poly) < 3:
        return None
    return [[round(p[0] + x0, 2), round(p[1] + y0, 2)] for p in poly]


def apply_brush_strokes(
    polygon: Optional[Sequence[Sequence[float]]],
    strokes: Sequence[Dict[str, Any]],
    height: int,
    width: int,
    simplify_eps: float = 0.25,
    min_area: int = 16,
) -> List[List[List[float]]]:
    mask = np.zeros((height, width), dtype=np.uint8)
    if polygon and len(polygon) >= 3:
        pts = np.rint(np.asarray(polygon, dtype=np.float32) - 0.5).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)

    for stroke in strokes:
        mode = stroke.get("mode", "add")
        radius = max(int(round(float(stroke.get("radius", 8)))), 1)
        points = stroke.get("points") or []
        val = 255 if mode == "add" else 0
        prev = None
        for pt in points:
            cx, cy = int(round(float(pt[0]) - 0.5)), int(round(float(pt[1]) - 0.5))
            cv2.circle(mask, (cx, cy), radius, val, thickness=-1)
            if prev is not None:
                cv2.line(mask, prev, (cx, cy), val, thickness=radius * 2)
            prev = (cx, cy)

    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    results: List[List[List[float]]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < min_area:
            continue
        poly = simplify_contour(cnt, simplify_eps)
        if len(poly) >= 3:
            results.append(poly)
    return results


def refine_single_polygon(
    bgr: np.ndarray,
    polygon: Sequence[Sequence[float]],
    refine_mode: str = "fwhm",
    fwhm_ratio: float = 0.45,
    fwhm_search_in: float = 7.0,
    fwhm_search_out: float = 3.0,
    subpixel_scale: int = 4,
    radius: int = 4,
    min_gradient: float = 0.20,
    simplify_eps: float = 0.25,
) -> Optional[List[List[float]]]:
    if len(polygon) < 3:
        return None
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.rint(np.asarray(polygon, dtype=np.float32) - 0.5).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)

    if refine_mode == "fwhm":
        return debloom_normal_fwhm(
            bgr=bgr,
            binary_mask=mask,
            fwhm_ratio=fwhm_ratio,
            search_in=fwhm_search_in,
            search_out=fwhm_search_out,
            subpixel_scale=subpixel_scale,
            simplify_eps=simplify_eps,
        )

    refined = refine_binary_outer(bgr, mask, radius=radius, min_gradient=min_gradient)
    contours, _ = cv2.findContours((refined > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    poly = simplify_contour(cnt, simplify_eps)
    return poly if len(poly) >= 3 else None


def simplify_polygon_points(polygon: Sequence[Sequence[float]], epsilon: float) -> List[List[float]]:
    if len(polygon) < 3 or epsilon <= 0:
        return [[round(float(x), 2), round(float(y), 2)] for x, y in polygon]
    arr = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(arr, float(epsilon), True)
    if len(approx) < 3:
        return [[round(float(x), 2), round(float(y), 2)] for x, y in polygon]
    pts = approx.reshape(-1, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


def polygon_to_yolo_line(
    class_id: int,
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Optional[str]:
    if len(polygon) < 3 or width <= 0 or height <= 0:
        return None
    arr = np.asarray(polygon, dtype=np.float32)
    if cv2.contourArea(arr) <= 0.0:
        return None
    coords: List[str] = []
    for x, y in polygon:
        nx = min(max(float(x) / float(width), 0.0), 1.0)
        ny = min(max(float(y) / float(height), 0.0), 1.0)
        coords.append(f"{nx:.6f}")
        coords.append(f"{ny:.6f}")
    return f"{int(class_id)} " + " ".join(coords)
