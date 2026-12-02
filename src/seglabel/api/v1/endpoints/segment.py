"""分割推理、实时去泛光重阈值、ROI 局部重跑、批量任务与几何算子端点。"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from ....schemas.segmentation import (
    BatchStartRequest,
    BrushRequest,
    EdgeSnapRequest,
    MergeRequest,
    RethresholdRequest,
    RoiInferRequest,
    RoiRethresholdRequest,
    SegmentSingleRequest,
    SimplifyRequest,
)
from ....services.workspace_service import read_image_bgr
from ....vision.mask_ops import (
    apply_brush_strokes,
    binary_to_instances,
    merge_polygons,
    polygon_stats,
    prob_to_instances,
    refine_single_polygon,
    simplify_polygon_points,
)
from ...deps import ServiceContainer, get_container

router = APIRouter(tags=["segmentation"])


@router.post("/segment/single")
def segment_single(req: SegmentSingleRequest, c: ServiceContainer = Depends(get_container)):
    try:
        img_path = c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))

    bgr = read_image_bgr(img_path)
    h, w = bgr.shape[:2]

    prob_u8 = None if req.force_infer else c.workspace.load_prob_u8(req.image)
    if prob_u8 is None or prob_u8.shape[:2] != (h, w):
        prob_u8 = c.engine.predict_probs_u8([bgr], half=req.half)[0]
        c.workspace.save_prob_u8(req.image, prob_u8)

    s = c.workspace.algo_settings
    threshold = req.threshold if req.threshold is not None else float(s["threshold"])
    min_area = req.min_area if req.min_area is not None else int(s["min_area"])
    simplify_eps = req.simplify_eps if req.simplify_eps is not None else float(s["simplify_eps"])
    refine_mode = req.refine_mode if req.refine_mode is not None else str(s.get("refine_mode", "fwhm"))
    edge_refine = req.edge_refine if req.edge_refine is not None else (refine_mode != "none")
    fwhm_ratio = req.fwhm_ratio if req.fwhm_ratio is not None else float(s.get("fwhm_ratio", 0.45))
    fwhm_search_in = req.fwhm_search_in if req.fwhm_search_in is not None else float(s.get("fwhm_search_in", 7.0))
    fwhm_search_out = req.fwhm_search_out if req.fwhm_search_out is not None else float(s.get("fwhm_search_out", 3.0))
    subpixel_scale = req.subpixel_scale if req.subpixel_scale is not None else int(s.get("subpixel_scale", 4))
    edge_radius = req.edge_radius if req.edge_radius is not None else int(s.get("edge_radius", 4))
    edge_min_gradient = req.edge_min_gradient if req.edge_min_gradient is not None else float(s.get("edge_min_gradient", 0.20))
    color_filter = req.color_filter if req.color_filter is not None else str(s.get("color_filter", "all"))

    candidates = prob_to_instances(
        prob_u8=prob_u8,
        bgr=bgr,
        threshold=threshold,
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
        source="auto",
    )

    existing = c.workspace.load_annotation(req.image)
    kept = [] if req.replace_all else [x for x in (existing.get("instances") or []) if x.get("status") == "accepted"]
    next_status = existing.get("status", "unsegmented")
    if next_status == "unsegmented":
        next_status = "segmented"

    params = {
        "threshold": threshold,
        "min_area": min_area,
        "simplify_eps": simplify_eps,
        "refine_mode": refine_mode,
        "edge_refine": edge_refine,
        "fwhm_ratio": fwhm_ratio,
        "fwhm_search_in": fwhm_search_in,
        "fwhm_search_out": fwhm_search_out,
        "subpixel_scale": subpixel_scale,
        "edge_radius": edge_radius,
        "edge_min_gradient": edge_min_gradient,
        "color_filter": color_filter,
    }
    saved = c.workspace.save_annotation(
        rel=req.image, instances=kept + candidates, status=next_status, params=params, width=w, height=h
    )
    return {"annotation": saved, "stats": c.workspace.get_stats(), "model_loaded": c.engine.is_loaded}


@router.post("/segment/rethreshold")
def segment_rethreshold(req: RethresholdRequest, c: ServiceContainer = Depends(get_container)):
    try:
        img_path = c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))

    prob_u8 = c.workspace.load_prob_u8(req.image)
    if prob_u8 is None:
        raise HTTPException(400, "该图片尚未运行 BiRefNet，请先点击「分割当前图」")

    need_bgr = (req.edge_refine and req.refine_mode != "none") or req.color_filter != "all"
    bgr = read_image_bgr(img_path) if need_bgr else None
    h, w = prob_u8.shape[:2]

    candidates = prob_to_instances(
        prob_u8=prob_u8,
        bgr=bgr,
        threshold=req.threshold,
        min_area=req.min_area,
        simplify_eps=req.simplify_eps,
        refine_mode=req.refine_mode,
        edge_refine=req.edge_refine and req.refine_mode != "none",
        fwhm_ratio=req.fwhm_ratio,
        fwhm_search_in=req.fwhm_search_in,
        fwhm_search_out=req.fwhm_search_out,
        subpixel_scale=req.subpixel_scale,
        edge_radius=req.edge_radius,
        edge_min_gradient=req.edge_min_gradient,
        color_filter=req.color_filter,
        source="auto",
    )

    existing = c.workspace.load_annotation(req.image)
    kept = (
        [x for x in (existing.get("instances") or []) if x.get("status") == "accepted"]
        if req.preserve_accepted
        else []
    )
    next_status = existing.get("status", "segmented")
    if next_status == "unsegmented":
        next_status = "segmented"

    params = req.model_dump(exclude={"image", "preserve_accepted"})
    saved = c.workspace.save_annotation(
        rel=req.image, instances=kept + candidates, status=next_status, params=params, width=w, height=h
    )
    return {"annotation": saved, "stats": c.workspace.get_stats()}


@router.post("/segment/batch/start")
def batch_start(req: BatchStartRequest, c: ServiceContainer = Depends(get_container)):
    try:
        return c.batch.start(req)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.get("/segment/batch/status")
def batch_status(c: ServiceContainer = Depends(get_container)):
    return {"batch": c.batch.status(), "stats": c.workspace.get_stats()}


@router.post("/segment/batch/cancel")
def batch_cancel(c: ServiceContainer = Depends(get_container)):
    return {"batch": c.batch.cancel()}


@router.post("/ops/merge")
def op_merge(req: MergeRequest, c: ServiceContainer = Depends(get_container)):
    try:
        c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    ann = c.workspace.load_annotation(req.image)
    merged = merge_polygons(
        polygons=req.polygons,
        height=int(ann["height"]),
        width=int(ann["width"]),
        mode=req.mode,
        simplify_eps=req.simplify_eps,
        bridge_width=req.bridge_width,
    )
    if not merged:
        raise HTTPException(400, "无法合并所选多边形")
    bbox, area = polygon_stats(merged)
    return {"polygon": merged, "bbox": bbox, "area": area}


@router.post("/ops/brush")
def op_brush(req: BrushRequest, c: ServiceContainer = Depends(get_container)):
    try:
        c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    ann = c.workspace.load_annotation(req.image)
    polys = apply_brush_strokes(
        polygon=req.polygon,
        strokes=req.strokes,
        height=int(ann["height"]),
        width=int(ann["width"]),
        simplify_eps=req.simplify_eps,
        min_area=req.min_area,
    )
    return {
        "polygons": [
            {"polygon": poly, "bbox": polygon_stats(poly)[0], "area": polygon_stats(poly)[1]}
            for poly in polys
        ]
    }


@router.post("/ops/edge-snap")
def op_edge_snap(req: EdgeSnapRequest, c: ServiceContainer = Depends(get_container)):
    try:
        img_path = c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    bgr = read_image_bgr(img_path)
    refined = refine_single_polygon(
        bgr=bgr,
        polygon=req.polygon,
        refine_mode=req.refine_mode,
        fwhm_ratio=req.fwhm_ratio,
        fwhm_search_in=req.fwhm_search_in,
        fwhm_search_out=req.fwhm_search_out,
        subpixel_scale=req.subpixel_scale,
        radius=req.radius,
        min_gradient=req.min_gradient,
        simplify_eps=req.simplify_eps,
    )
    if not refined:
        raise HTTPException(400, "定边精修未产生有效轮廓")
    bbox, area = polygon_stats(refined)
    return {"polygon": refined, "bbox": bbox, "area": area}


@router.post("/ops/simplify")
def op_simplify(req: SimplifyRequest):
    poly = simplify_polygon_points(req.polygon, req.epsilon)
    bbox, area = polygon_stats(poly)
    return {"polygon": poly, "bbox": bbox, "area": area}


@router.post("/ops/roi-infer")
def op_roi_infer(req: RoiInferRequest, c: ServiceContainer = Depends(get_container)):
    if len(req.roi) != 4:
        raise HTTPException(400, "roi 必须是 [x1, y1, x2, y2]")
    try:
        img_path = c.workspace.image_path(req.image)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))

    bgr = read_image_bgr(img_path)
    roi_prob_u8, roi_box, roi_bgr = c.engine.predict_roi_prob_u8(
        bgr=bgr,
        roi_xyxy=(req.roi[0], req.roi[1], req.roi[2], req.roi[3]),
        pad_ratio=req.pad_ratio,
        half=req.half,
    )
    roi_id = c.roi_cache.put(
        {"image": req.image, "roi_prob_u8": roi_prob_u8, "roi_box": roi_box, "roi_bgr": roi_bgr}
    )

    thr_val = max(1, min(255, int(round(req.threshold * 255.0))))
    binary = (roi_prob_u8 >= thr_val).astype(np.uint8)
    instances = binary_to_instances(
        binary=binary,
        bgr=roi_bgr if (req.edge_refine and req.refine_mode != "none") else None,
        min_area=req.min_area,
        simplify_eps=req.simplify_eps,
        refine_mode=req.refine_mode,
        edge_refine=req.edge_refine and req.refine_mode != "none",
        fwhm_ratio=req.fwhm_ratio,
        subpixel_scale=req.subpixel_scale,
        source="roi_crop",
        class_id=req.class_id,
        status="accepted" if req.class_id is not None else "candidate",
        offset_xy=(roi_box[0], roi_box[1]),
    )
    return {"roi_id": roi_id, "roi_box": list(roi_box), "instances": instances}


@router.post("/ops/roi-rethreshold")
def op_roi_rethreshold(req: RoiRethresholdRequest, c: ServiceContainer = Depends(get_container)):
    entry = c.roi_cache.get(req.roi_id)
    if entry is None:
        raise HTTPException(404, "ROI 缓存已过期，请重新框选")
    thr_val = max(1, min(255, int(round(req.threshold * 255.0))))
    binary = (entry["roi_prob_u8"] >= thr_val).astype(np.uint8)
    roi_box = entry["roi_box"]
    instances = binary_to_instances(
        binary=binary,
        bgr=entry["roi_bgr"] if (req.edge_refine and req.refine_mode != "none") else None,
        min_area=req.min_area,
        simplify_eps=req.simplify_eps,
        refine_mode=req.refine_mode,
        edge_refine=req.edge_refine and req.refine_mode != "none",
        fwhm_ratio=req.fwhm_ratio,
        subpixel_scale=req.subpixel_scale,
        source="roi_crop",
        class_id=req.class_id,
        status="accepted" if req.class_id is not None else "candidate",
        offset_xy=(roi_box[0], roi_box[1]),
    )
    return {"roi_id": req.roi_id, "roi_box": list(roi_box), "instances": instances}
