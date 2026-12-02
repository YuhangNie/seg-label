/** 高精度 HTML5 Canvas 渲染、平滑视角控制（触控板/鼠标自适应、右键平移、一键聚焦、导航缩略图）与几何交互控制器 */
window.CanvasController = (() => {
  function hexToRgba(hex, alpha) {
    const clean = (hex || "#94a3b8").replace("#", "");
    const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
    const num = parseInt(full, 16);
    return `rgba(${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}, ${alpha})`;
  }

  function computeBboxArea(poly) {
    if (!poly || poly.length < 3) return { bbox: [0, 0, 0, 0], area: 0 };
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, area2 = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x1, y1] = poly[i];
      const [x2, y2] = poly[(i + 1) % poly.length];
      if (x1 < minX) minX = x1;
      if (y1 < minY) minY = y1;
      if (x1 > maxX) maxX = x1;
      if (y1 > maxY) maxY = y1;
      area2 += x1 * y2 - x2 * y1;
    }
    return { bbox: [minX, minY, maxX, maxY], area: Math.round(Math.abs(area2) * 0.5) };
  }

  function pointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function distToSegment(px, py, ax, ay, bx, by) {
    const dx = bx - ax, dy = by - ay;
    const len2 = dx * dx + dy * dy;
    let t = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    const projX = ax + t * dx, projY = ay + t * dy;
    return { dist: Math.hypot(px - projX, py - projY), proj: [projX, projY] };
  }

  function create({ canvas, wrapper, state, callbacks }) {
    const ctx = canvas.getContext("2d");

    // 视角动画与缩略图导航内部状态
    let animFrame = null;
    let minimapRect = null; // {x, y, w, h}
    let draggingMinimap = false;
    let rightPanState = null; // {sx, sy, ix, iy, ox, oy, moved}
    let lastWheelPanTs = 0;

    function screenToImage(sx, sy) {
      return [(sx - state.offsetX) / state.scale, (sy - state.offsetY) / state.scale];
    }

    function imageToScreen(ix, iy) {
      return [ix * state.scale + state.offsetX, iy * state.scale + state.offsetY];
    }

    function clampImg(x, y) {
      return [Math.max(0, Math.min(state.imgW, x)), Math.max(0, Math.min(state.imgH, y))];
    }

    function getFitScale() {
      if (!state.imgW || !state.imgH) return 1;
      const rect = wrapper.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return 1;
      const pad = 28;
      return Math.max(0.05, Math.min((rect.width - pad * 2) / state.imgW, (rect.height - pad * 2) / state.imgH));
    }

    /** 防止把整张图片完全拖出画布丢失视野 */
    function clampOffsets() {
      if (!state.imgW || !state.imgH) return;
      const rect = wrapper.getBoundingClientRect();
      const dw = state.imgW * state.scale;
      const dh = state.imgH * state.scale;
      const margin = Math.min(90, dw * 0.45, dh * 0.45);
      const minX = margin - dw;
      const maxX = rect.width - margin;
      const minY = margin - dh;
      const maxY = rect.height - margin;
      state.offsetX = Math.max(minX, Math.min(maxX, state.offsetX));
      state.offsetY = Math.max(minY, Math.min(maxY, state.offsetY));
    }

    function cancelAnim() {
      if (animFrame !== null) {
        cancelAnimationFrame(animFrame);
        animFrame = null;
      }
    }

    function animateViewTo(targetScale, targetOx, targetOy, durationMs = 170) {
      cancelAnim();
      const s0 = state.scale, ox0 = state.offsetX, oy0 = state.offsetY;
      const start = performance.now();
      const tick = (now) => {
        const t = Math.min(1, (now - start) / durationMs);
        const ease = 1 - Math.pow(1 - t, 3); // cubic ease-out
        state.scale = s0 + (targetScale - s0) * ease;
        state.offsetX = ox0 + (targetOx - ox0) * ease;
        state.offsetY = oy0 + (targetOy - oy0) * ease;
        clampOffsets();
        callbacks.onZoomChange(state.scale);
        draw();
        if (t < 1) animFrame = requestAnimationFrame(tick);
        else animFrame = null;
      };
      animFrame = requestAnimationFrame(tick);
    }

    function fitView(animate = false) {
      if (!state.imgW || !state.imgH) return;
      const rect = wrapper.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const s = getFitScale();
      const ox = (rect.width - state.imgW * s) / 2;
      const oy = (rect.height - state.imgH * s) / 2;
      if (animate) {
        animateViewTo(s, ox, oy);
      } else {
        cancelAnim();
        state.scale = s;
        state.offsetX = ox;
        state.offsetY = oy;
        callbacks.onZoomChange(state.scale);
        draw();
      }
    }

    /** 以指定屏幕点（默认当前光标或画布中心）为锚点缩放 */
    function zoomBy(factor, anchorScreen = null, animate = false) {
      if (!state.imgEl) return;
      const rect = wrapper.getBoundingClientRect();
      const [sx, sy] = anchorScreen || state.mouseScreen || [rect.width / 2, rect.height / 2];
      const [ix, iy] = screenToImage(sx, sy);
      const nextScale = Math.max(0.08, Math.min(25, state.scale * factor));
      const nextOx = sx - ix * nextScale;
      const nextOy = sy - iy * nextScale;
      if (animate) {
        animateViewTo(nextScale, nextOx, nextOy, 130);
      } else {
        cancelAnim();
        state.scale = nextScale;
        state.offsetX = nextOx;
        state.offsetY = nextOy;
        clampOffsets();
        callbacks.onZoomChange(state.scale);
        draw();
      }
    }

    /** 缩放到绝对倍率（如 1.0 = 100% 原图比例） */
    function setZoom(targetScale, anchorScreen = null, animate = true) {
      if (!state.imgEl) return;
      const rect = wrapper.getBoundingClientRect();
      const [sx, sy] = anchorScreen || state.mouseScreen || [rect.width / 2, rect.height / 2];
      const [ix, iy] = screenToImage(sx, sy);
      const nextScale = Math.max(0.08, Math.min(25, targetScale));
      const nextOx = sx - ix * nextScale;
      const nextOy = sy - iy * nextScale;
      if (animate) animateViewTo(nextScale, nextOx, nextOy, 160);
      else {
        cancelAnim();
        state.scale = nextScale;
        state.offsetX = nextOx;
        state.offsetY = nextOy;
        clampOffsets();
        callbacks.onZoomChange(state.scale);
        draw();
      }
    }

    /** 平滑聚焦到指定外接框 [x1, y1, x2, y2] */
    function focusBbox(bbox, animate = true) {
      if (!state.imgEl || !bbox) return;
      const rect = wrapper.getBoundingClientRect();
      const bw = Math.max(bbox[2] - bbox[0], 12);
      const bh = Math.max(bbox[3] - bbox[1], 12);
      const cx = (bbox[0] + bbox[2]) / 2;
      const cy = (bbox[1] + bbox[3]) / 2;
      // 保留约 40% 周边上下文，便于看清边缘，最高 14x
      const targetScale = Math.max(
        getFitScale(),
        Math.min(14, (rect.width * 0.58) / bw, (rect.height * 0.58) / bh)
      );
      const targetOx = rect.width / 2 - cx * targetScale;
      const targetOy = rect.height / 2 - cy * targetScale;
      if (animate) animateViewTo(targetScale, targetOx, targetOy, 190);
      else {
        cancelAnim();
        state.scale = targetScale;
        state.offsetX = targetOx;
        state.offsetY = targetOy;
        clampOffsets();
        callbacks.onZoomChange(state.scale);
        draw();
      }
    }

    /** 智能聚焦：有选中实例则聚焦选中实例；无选中则在 4x 光标放大与适应全图间切换 */
    function focusSelection() {
      if (!state.imgEl) return;
      const selected = state.instances.filter((x) => state.selectedIds.has(x.id) && x.bbox);
      if (selected.length) {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const inst of selected) {
          minX = Math.min(minX, inst.bbox[0]);
          minY = Math.min(minY, inst.bbox[1]);
          maxX = Math.max(maxX, inst.bbox[2]);
          maxY = Math.max(maxY, inst.bbox[3]);
        }
        focusBbox([minX, minY, maxX, maxY], true);
        return;
      }
      const fitS = getFitScale();
      if (state.scale > fitS * 1.6) {
        fitView(true);
      } else {
        setZoom(Math.max(fitS * 4, 2.5), state.mouseScreen, true);
      }
    }

    function getVisibleInstances() {
      return state.instances.filter((inst) => state.showCandidates || inst.status === "accepted");
    }

    function hitTestInstance(ix, iy) {
      const hits = [];
      for (const inst of getVisibleInstances()) {
        const b = inst.bbox;
        if (b && (ix < b[0] - 2 || ix > b[2] + 2 || iy < b[1] - 2 || iy > b[3] + 2)) continue;
        if (pointInPolygon(ix, iy, inst.polygon)) hits.push(inst);
      }
      if (!hits.length) return null;
      hits.sort((a, b) => (a.area || 0) - (b.area || 0));
      return hits[0];
    }

    function getSingleSelected() {
      if (state.selectedIds.size !== 1) return null;
      const id = Array.from(state.selectedIds)[0];
      return state.instances.find((x) => x.id === id) || null;
    }

    function findVertexHit(sx, sy, inst) {
      let bestIdx = -1, bestDist = 9.0;
      for (let i = 0; i < inst.polygon.length; i++) {
        const [vx, vy] = imageToScreen(inst.polygon[i][0], inst.polygon[i][1]);
        const d = Math.hypot(sx - vx, sy - vy);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      return bestIdx;
    }

    function updateCursor() {
      if (state.panning || (rightPanState && rightPanState.moved) || draggingMinimap) {
        canvas.style.cursor = "grabbing";
      } else if (state.spaceDown || state.tool === "pan") {
        canvas.style.cursor = "grab";
      } else if (state.tool === "select") {
        canvas.style.cursor = "default";
      } else {
        canvas.style.cursor = "crosshair";
      }
    }

    function drawPolyPath(poly) {
      if (!poly || poly.length < 2) return;
      ctx.beginPath();
      const [x0, y0] = imageToScreen(poly[0][0], poly[0][1]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < poly.length; i++) {
        const [xi, yi] = imageToScreen(poly[i][0], poly[i][1]);
        ctx.lineTo(xi, yi);
      }
      ctx.closePath();
    }

    function drawMinimap(rect) {
      const fitS = getFitScale();
      if (!state.imgEl || state.scale <= fitS * 1.25 || rect.width < 420 || rect.height < 300) {
        minimapRect = null;
        return;
      }
      const maxW = 148;
      const aspect = state.imgH / Math.max(state.imgW, 1);
      const mw = maxW;
      const mh = Math.min(115, Math.round(maxW * aspect));
      const pad = 14;
      const mx = pad;
      const my = rect.height - mh - pad;
      minimapRect = { x: mx, y: my, w: mw, h: mh };

      ctx.save();
      // 外框与阴影
      ctx.shadowColor = "rgba(15, 23, 42, 0.20)";
      ctx.shadowBlur = 12;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(mx - 3, my - 3, mw + 6, mh + 6);
      ctx.shadowBlur = 0;

      ctx.drawImage(state.imgEl, mx, my, mw, mh);

      // 计算当前视口在原图上的可见矩形
      const [vx0, vy0] = screenToImage(0, 0);
      const [vx1, vy1] = screenToImage(rect.width, rect.height);
      const rx0 = mx + (Math.max(0, vx0) / state.imgW) * mw;
      const ry0 = my + (Math.max(0, vy0) / state.imgH) * mh;
      const rx1 = mx + (Math.min(state.imgW, vx1) / state.imgW) * mw;
      const ry1 = my + (Math.min(state.imgH, vy1) / state.imgH) * mh;

      // 遮罩非视口区域，突出当前视野框
      ctx.fillStyle = "rgba(15, 23, 42, 0.35)";
      ctx.fillRect(mx, my, mw, Math.max(0, ry0 - my));
      ctx.fillRect(mx, ry1, mw, Math.max(0, my + mh - ry1));
      ctx.fillRect(mx, ry0, Math.max(0, rx0 - mx), Math.max(0, ry1 - ry0));
      ctx.fillRect(rx1, ry0, Math.max(0, mx + mw - rx1), Math.max(0, ry1 - ry0));

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(rx0, ry0, Math.max(4, rx1 - rx0), Math.max(4, ry1 - ry0));

      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.strokeRect(mx - 3, my - 3, mw + 6, mh + 6);
      ctx.restore();
    }

    function teleportViaMinimap(sx, sy) {
      if (!minimapRect || !state.imgEl) return;
      const rect = wrapper.getBoundingClientRect();
      const nx = Math.max(0, Math.min(1, (sx - minimapRect.x) / minimapRect.w));
      const ny = Math.max(0, Math.min(1, (sy - minimapRect.y) / minimapRect.h));
      const targetIx = nx * state.imgW;
      const targetIy = ny * state.imgH;
      cancelAnim();
      state.offsetX = rect.width / 2 - targetIx * state.scale;
      state.offsetY = rect.height / 2 - targetIy * state.scale;
      clampOffsets();
      draw();
    }

    function hitMinimap(sx, sy) {
      if (!minimapRect) return false;
      return (
        sx >= minimapRect.x - 4 &&
        sx <= minimapRect.x + minimapRect.w + 4 &&
        sy >= minimapRect.y - 4 &&
        sy <= minimapRect.y + minimapRect.h + 4
      );
    }

    function draw() {
      const rect = wrapper.getBoundingClientRect();
      ctx.clearRect(0, 0, rect.width, rect.height);
      if (!state.imgEl) return;

      const dw = state.imgW * state.scale;
      const dh = state.imgH * state.scale;
      ctx.save();
      ctx.shadowColor = "rgba(15, 23, 42, 0.14)";
      ctx.shadowBlur = 18;
      ctx.shadowOffsetY = 4;
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(state.offsetX, state.offsetY, dw, dh);
      ctx.restore();

      ctx.imageSmoothingEnabled = state.scale < 3.5;
      ctx.drawImage(state.imgEl, state.offsetX, state.offsetY, dw, dh);

      if (state.showProbOverlay && state.probOverlayImg) {
        ctx.save();
        ctx.globalAlpha = 0.62;
        ctx.drawImage(state.probOverlayImg, state.offsetX, state.offsetY, dw, dh);
        ctx.restore();
      }

      for (const inst of getVisibleInstances()) {
        const isSelected = state.selectedIds.has(inst.id);
        const isAccepted = inst.status === "accepted";
        const cls = isAccepted ? callbacks.getClassInfo(inst.class_id) : null;
        const color = cls ? cls.color : "#f59e0b";

        ctx.save();
        drawPolyPath(inst.polygon);
        ctx.fillStyle = hexToRgba(color, isSelected ? 0.28 : isAccepted ? 0.16 : 0.08);
        ctx.fill();

        ctx.lineWidth = isSelected ? 2.4 : isAccepted ? 1.8 : 1.25;
        ctx.strokeStyle = isSelected ? "#ffffff" : color;
        if (!isAccepted && !isSelected) ctx.setLineDash([5, 4]);
        ctx.stroke();

        if (isSelected) {
          ctx.setLineDash([]);
          ctx.lineWidth = 1.25;
          ctx.strokeStyle = color;
          ctx.stroke();
        }
        ctx.restore();

        if ((isAccepted || isSelected) && inst.bbox) {
          const [sx, sy] = imageToScreen(inst.bbox[0], inst.bbox[1]);
          const text = cls ? cls.name : "候选";
          ctx.save();
          ctx.font = "600 11px sans-serif";
          const tw = ctx.measureText(text).width + 8;
          ctx.fillStyle = hexToRgba(color, 0.92);
          ctx.fillRect(sx, Math.max(2, sy - 17), tw, 15);
          ctx.fillStyle = "#ffffff";
          ctx.fillText(text, sx + 4, Math.max(13, sy - 6));
          ctx.restore();
        }
      }

      if (state.tool === "vertex") {
        const sel = getSingleSelected();
        if (sel) {
          ctx.save();
          for (const pt of sel.polygon) {
            const [vx, vy] = imageToScreen(pt[0], pt[1]);
            ctx.beginPath();
            ctx.arc(vx, vy, 3.8, 0, Math.PI * 2);
            ctx.fillStyle = "#ffffff";
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = "#2563eb";
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      if (state.roiPreview) {
        const [rx0, ry0, rx1, ry1] = state.roiPreview.roi_box;
        const [sx0, sy0] = imageToScreen(rx0, ry0);
        const [sx1, sy1] = imageToScreen(rx1, ry1);
        ctx.save();
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
        ctx.setLineDash([]);
        for (const inst of state.roiPreview.instances || []) {
          drawPolyPath(inst.polygon);
          ctx.fillStyle = "rgba(37, 99, 235, 0.25)";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#38bdf8";
          ctx.stroke();
        }
        ctx.restore();
      }

      const box = state.marquee || state.roiDrag;
      if (box) {
        const [sx0, sy0] = imageToScreen(Math.min(box.x1, box.x2), Math.min(box.y1, box.y2));
        const [sx1, sy1] = imageToScreen(Math.max(box.x1, box.x2), Math.max(box.y1, box.y2));
        ctx.save();
        ctx.strokeStyle = "#2563eb";
        ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
        ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
        ctx.restore();
      }

      if (state.brushStroke && state.brushStroke.points.length) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = state.brushStroke.radius * 2 * state.scale;
        ctx.strokeStyle = state.brushStroke.mode === "add" ? "rgba(16, 185, 129, 0.55)" : "rgba(220, 38, 38, 0.55)";
        ctx.beginPath();
        state.brushStroke.points.forEach(([px, py], i) => {
          const [sx, sy] = imageToScreen(px, py);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
        ctx.restore();
      }

      if ((state.tool === "brush" || state.tool === "eraser") && state.mouseScreen) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(state.mouseScreen[0], state.mouseScreen[1], state.brushRadius * state.scale, 0, Math.PI * 2);
        ctx.strokeStyle = state.tool === "brush" ? "#10b981" : "#dc2626";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      if (state.tool === "polygon" && state.polyDraft.length) {
        ctx.save();
        ctx.beginPath();
        state.polyDraft.forEach(([px, py], i) => {
          const [sx, sy] = imageToScreen(px, py);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        if (state.mouseImg) {
          const [mx, my] = imageToScreen(state.mouseImg[0], state.mouseImg[1]);
          ctx.lineTo(mx, my);
        }
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 2;
        ctx.stroke();
        state.polyDraft.forEach(([px, py], i) => {
          const [sx, sy] = imageToScreen(px, py);
          ctx.beginPath();
          ctx.arc(sx, sy, i === 0 ? 5 : 3.2, 0, Math.PI * 2);
          ctx.fillStyle = i === 0 ? "#f59e0b" : "#10b981";
          ctx.fill();
        });
        ctx.restore();
      }

      // 放大时自动绘制左下角可交互导航缩略图
      drawMinimap(rect);
    }

    function getPos(e) {
      const r = canvas.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }

    canvas.addEventListener("mousedown", (e) => {
      if (!state.imgEl) return;
      const [sx, sy] = getPos(e);
      const [ix, iy] = screenToImage(sx, sy);

      // 点击左下角导航缩略图 -> 直接定位视角
      if (e.button === 0 && hitMinimap(sx, sy)) {
        draggingMinimap = true;
        teleportViaMinimap(sx, sy);
        updateCursor();
        e.preventDefault();
        return;
      }

      // 中键 / 空格+左键 / 抓手工具左键 -> 平移视角
      if (e.button === 1 || (e.button === 0 && (state.spaceDown || state.tool === "pan"))) {
        cancelAnim();
        state.panning = true;
        state.panStart = { sx, sy, ox: state.offsetX, oy: state.offsetY };
        updateCursor();
        e.preventDefault();
        return;
      }

      // 右键：按住拖动 (>4px) 随时平移视角；短按 (<4px) 在快筛/顶点模式下执行删除
      if (e.button === 2) {
        e.preventDefault();
        cancelAnim();
        rightPanState = { sx, sy, ix, iy, ox: state.offsetX, oy: state.offsetY, moved: false };
        return;
      }

      if (e.button !== 0) return;

      if (state.tool === "select") {
        const hit = hitTestInstance(ix, iy);
        if (hit) {
          if (e.shiftKey) {
            if (state.selectedIds.has(hit.id)) state.selectedIds.delete(hit.id);
            else state.selectedIds.add(hit.id);
          } else {
            state.selectedIds = new Set([hit.id]);
          }
          callbacks.onSelectionChange();
        } else {
          if (!e.shiftKey) state.selectedIds.clear();
          state.marquee = { x1: ix, y1: iy, x2: ix, y2: iy };
          callbacks.onSelectionChange();
        }
      } else if (state.tool === "quick") {
        const hit = hitTestInstance(ix, iy);
        if (hit) {
          callbacks.onQuickAssign(hit);
        } else {
          state.marquee = { x1: ix, y1: iy, x2: ix, y2: iy };
        }
      } else if (state.tool === "roi") {
        callbacks.clearRoiPreview();
        const [cx, cy] = clampImg(ix, iy);
        state.roiDrag = { x1: cx, y1: cy, x2: cx, y2: cy };
      } else if (state.tool === "vertex") {
        const sel = getSingleSelected();
        if (sel) {
          const vIdx = findVertexHit(sx, sy, sel);
          if (vIdx !== -1) {
            callbacks.pushUndo();
            state.draggingVertex = { inst: sel, idx: vIdx };
            return;
          }
        }
        const hit = hitTestInstance(ix, iy);
        if (hit) {
          state.selectedIds = new Set([hit.id]);
          callbacks.onSelectionChange();
        }
      } else if (state.tool === "brush" || state.tool === "eraser") {
        const [cx, cy] = clampImg(ix, iy);
        state.brushStroke = { mode: state.tool === "brush" ? "add" : "erase", radius: state.brushRadius, points: [[cx, cy]] };
        draw();
      } else if (state.tool === "polygon") {
        const [cx, cy] = clampImg(ix, iy);
        if (state.polyDraft.length >= 3) {
          const [fx, fy] = imageToScreen(state.polyDraft[0][0], state.polyDraft[0][1]);
          if (Math.hypot(sx - fx, sy - fy) < 10) {
            callbacks.onFinishPolygon();
            return;
          }
        }
        state.polyDraft.push([cx, cy]);
        draw();
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!state.imgEl) return;
      const [sx, sy] = getPos(e);
      const [ix, iy] = screenToImage(sx, sy);
      state.mouseScreen = [sx, sy];
      state.mouseImg = [ix, iy];
      callbacks.onCursorMove(ix, iy);

      if (draggingMinimap) {
        teleportViaMinimap(sx, sy);
        return;
      }

      if (rightPanState) {
        const dx = sx - rightPanState.sx;
        const dy = sy - rightPanState.sy;
        if (!rightPanState.moved && Math.hypot(dx, dy) > 4) {
          rightPanState.moved = true;
          updateCursor();
        }
        if (rightPanState.moved) {
          state.offsetX = rightPanState.ox + dx;
          state.offsetY = rightPanState.oy + dy;
          clampOffsets();
          draw();
        }
        return;
      }

      if (state.panning && state.panStart) {
        state.offsetX = state.panStart.ox + (sx - state.panStart.sx);
        state.offsetY = state.panStart.oy + (sy - state.panStart.sy);
        clampOffsets();
        draw();
        return;
      }
      if (state.marquee) {
        state.marquee.x2 = ix;
        state.marquee.y2 = iy;
        draw();
        return;
      }
      if (state.roiDrag) {
        const [cx, cy] = clampImg(ix, iy);
        state.roiDrag.x2 = cx;
        state.roiDrag.y2 = cy;
        draw();
        return;
      }
      if (state.draggingVertex) {
        const [cx, cy] = clampImg(ix, iy);
        const { inst, idx } = state.draggingVertex;
        inst.polygon[idx] = [Math.round(cx * 100) / 100, Math.round(cy * 100) / 100];
        Object.assign(inst, computeBboxArea(inst.polygon), { edited: true });
        draw();
        return;
      }
      if (state.brushStroke) {
        const [cx, cy] = clampImg(ix, iy);
        const pts = state.brushStroke.points;
        const last = pts[pts.length - 1];
        if (!last || Math.hypot(cx - last[0], cy - last[1]) >= 1.5) pts.push([cx, cy]);
        draw();
        return;
      }
      if (state.tool === "brush" || state.tool === "eraser" || state.tool === "polygon") draw();
    });

    window.addEventListener("mouseup", () => {
      if (draggingMinimap) {
        draggingMinimap = false;
        updateCursor();
        return;
      }

      if (rightPanState) {
        const rp = rightPanState;
        rightPanState = null;
        updateCursor();
        if (!rp.moved) {
          // 右键短按：保持快筛删实例 & 顶点删点
          if (state.tool === "quick") {
            const hit = hitTestInstance(rp.ix, rp.iy);
            if (hit) callbacks.onDeleteSingle(hit.id);
          } else if (state.tool === "vertex") {
            const sel = getSingleSelected();
            if (sel && sel.polygon.length > 3) {
              const vIdx = findVertexHit(rp.sx, rp.sy, sel);
              if (vIdx !== -1) {
                callbacks.pushUndo();
                sel.polygon.splice(vIdx, 1);
                Object.assign(sel, computeBboxArea(sel.polygon), { edited: true });
                callbacks.onMutated();
              }
            }
          }
        }
        return;
      }

      if (state.panning) {
        state.panning = false;
        state.panStart = null;
        updateCursor();
        return;
      }
      if (state.marquee) {
        const { x1, y1, x2, y2 } = state.marquee;
        state.marquee = null;
        const mx0 = Math.min(x1, x2), mx1 = Math.max(x1, x2);
        const my0 = Math.min(y1, y2), my1 = Math.max(y1, y2);
        if (mx1 - mx0 > 4 && my1 - my0 > 4) {
          for (const inst of getVisibleInstances()) {
            const b = inst.bbox;
            if (b && !(b[2] < mx0 || b[0] > mx1 || b[3] < my0 || b[1] > my1)) state.selectedIds.add(inst.id);
          }
        }
        callbacks.onSelectionChange();
        return;
      }
      if (state.roiDrag) {
        const { x1, y1, x2, y2 } = state.roiDrag;
        state.roiDrag = null;
        draw();
        callbacks.onRoiSelect(x1, y1, x2, y2);
        return;
      }
      if (state.draggingVertex) {
        state.draggingVertex = null;
        callbacks.onMutated();
        return;
      }
      if (state.brushStroke) {
        const stroke = state.brushStroke;
        state.brushStroke = null;
        draw();
        callbacks.onBrushCommit(stroke);
      }
    });

    canvas.addEventListener("dblclick", (e) => {
      if (!state.imgEl) return;
      const [sx, sy] = getPos(e);
      const [ix, iy] = screenToImage(sx, sy);

      if (state.tool === "polygon") {
        callbacks.onFinishPolygon();
        return;
      }
      if (state.tool === "vertex") {
        const sel = getSingleSelected();
        if (!sel || sel.polygon.length < 3) return;
        let bestEdge = -1, bestDist = 10 / state.scale, bestProj = null;
        for (let i = 0; i < sel.polygon.length; i++) {
          const a = sel.polygon[i], b = sel.polygon[(i + 1) % sel.polygon.length];
          const res = distToSegment(ix, iy, a[0], a[1], b[0], b[1]);
          if (res.dist < bestDist) {
            bestDist = res.dist;
            bestEdge = i;
            bestProj = res.proj;
          }
        }
        if (bestEdge !== -1 && bestProj) {
          callbacks.pushUndo();
          sel.polygon.splice(bestEdge + 1, 0, [Math.round(bestProj[0] * 100) / 100, Math.round(bestProj[1] * 100) / 100]);
          sel.edited = true;
          callbacks.onMutated();
        }
        return;
      }

      // 选择 / 抓手模式下双击目标直接聚焦放大，双击空白处复位适应全图
      if (state.tool === "select" || state.tool === "pan") {
        const hit = hitTestInstance(ix, iy);
        if (hit && hit.bbox) {
          state.selectedIds = new Set([hit.id]);
          callbacks.onSelectionChange();
          focusBbox(hit.bbox, true);
        } else {
          fitView(true);
        }
      }
    });

    /**
     * 丝滑触控板 + 鼠标滚轮适配（Figma 风格）：
     * - 双指捏合 (ctrlKey) / Ctrl+滚轮：丝滑比例缩放（以光标为锚点）
     * - 触控板双指滑动（含横向 deltaX 或精细小步长 deltaY）或「触控板模式」：平滑平移视角
     * - 普通鼠标滚轮（离散步进）或「鼠标缩放模式」：平滑比例缩放（按幅度计算，绝不暴跳）
     */
    canvas.addEventListener("wheel", (e) => {
      if (!state.imgEl) return;
      e.preventDefault();
      cancelAnim();

      const [sx, sy] = getPos(e);
      const navMode = state.navMode || "auto"; // auto | trackpad | mouse
      const now = performance.now();

      // 规范化 delta（处理 Firefox/Windows 行模式 deltaMode=1）
      const unit = e.deltaMode === 1 ? 24 : e.deltaMode === 2 ? 320 : 1;
      const dx = e.deltaX * unit;
      const dy = e.deltaY * unit;

      // 1. 双指捏合 (macOS 触控板) 或按住 Ctrl/Cmd + 滚轮 -> 始终精准缩放
      if (e.ctrlKey || e.metaKey) {
        const clamped = Math.max(-80, Math.min(80, dy));
        const factor = Math.exp(-clamped * 0.0085);
        zoomBy(factor, [sx, sy], false);
        return;
      }

      // 2. 判断当前事件是触控板双指平移还是鼠标滚轮缩放
      const looksLikeTrackpad =
        Math.abs(dx) > 0 ||
        (e.deltaMode === 0 && (Math.abs(dy) < 48 || now - lastWheelPanTs < 140));

      const shouldPan = navMode === "trackpad" || (navMode === "auto" && looksLikeTrackpad);

      if (shouldPan) {
        lastWheelPanTs = now;
        state.offsetX -= dx;
        state.offsetY -= dy;
        clampOffsets();
        draw();
        return;
      }

      // 3. 普通鼠标滚轮：平滑比例缩放（不再按事件次数暴跳）
      const clamped = Math.max(-160, Math.min(160, dy));
      const factor = Math.exp(-clamped * 0.0016);
      zoomBy(factor, [sx, sy], false);
    }, { passive: false });

    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    const resize = () => {
      const rect = wrapper.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    };
    new ResizeObserver(resize).observe(wrapper);
    resize();

    return { draw, fitView, zoomBy, setZoom, focusBbox, focusSelection, updateCursor, computeBboxArea, hexToRgba };
  }

  return { create, computeBboxArea, hexToRgba };
})();
