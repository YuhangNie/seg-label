/** 高精度 HTML5 Canvas 渲染与几何交互控制器 */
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

    function screenToImage(sx, sy) {
      return [(sx - state.offsetX) / state.scale, (sy - state.offsetY) / state.scale];
    }

    function imageToScreen(ix, iy) {
      return [ix * state.scale + state.offsetX, iy * state.scale + state.offsetY];
    }

    function clampImg(x, y) {
      return [Math.max(0, Math.min(state.imgW, x)), Math.max(0, Math.min(state.imgH, y))];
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

    function fitView() {
      if (!state.imgW || !state.imgH) return;
      const rect = wrapper.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const pad = 28;
      state.scale = Math.max(0.05, Math.min((rect.width - pad * 2) / state.imgW, (rect.height - pad * 2) / state.imgH));
      state.offsetX = (rect.width - state.imgW * state.scale) / 2;
      state.offsetY = (rect.height - state.imgH * state.scale) / 2;
      callbacks.onZoomChange(state.scale);
      draw();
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

    function draw() {
      const rect = wrapper.getBoundingClientRect();
      ctx.clearRect(0, 0, rect.width, rect.height);
      if (!state.imgEl) return;

      // 浅色画布上给图片加细腻投影框，视觉干净柔和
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
    }

    function getPos(e) {
      const r = canvas.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }

    canvas.addEventListener("mousedown", (e) => {
      if (!state.imgEl) return;
      const [sx, sy] = getPos(e);
      const [ix, iy] = screenToImage(sx, sy);

      if (e.button === 1 || (state.spaceDown && e.button === 0)) {
        state.panning = true;
        state.panStart = { sx, sy, ox: state.offsetX, oy: state.offsetY };
        e.preventDefault();
        return;
      }

      if (e.button === 2) {
        e.preventDefault();
        if (state.tool === "quick") {
          const hit = hitTestInstance(ix, iy);
          if (hit) callbacks.onDeleteSingle(hit.id);
        } else if (state.tool === "vertex") {
          const sel = getSingleSelected();
          if (sel && sel.polygon.length > 3) {
            const vIdx = findVertexHit(sx, sy, sel);
            if (vIdx !== -1) {
              callbacks.pushUndo();
              sel.polygon.splice(vIdx, 1);
              Object.assign(sel, computeBboxArea(sel.polygon), { edited: true });
              callbacks.onMutated();
            }
          }
        }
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

      if (state.panning && state.panStart) {
        state.offsetX = state.panStart.ox + (sx - state.panStart.sx);
        state.offsetY = state.panStart.oy + (sy - state.panStart.sy);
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
      if (state.panning) {
        state.panning = false;
        state.panStart = null;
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
      }
    });

    canvas.addEventListener("wheel", (e) => {
      if (!state.imgEl) return;
      e.preventDefault();
      const [sx, sy] = getPos(e);
      const [ix, iy] = screenToImage(sx, sy);
      const next = Math.max(0.1, Math.min(25, state.scale * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
      state.offsetX = sx - ix * next;
      state.offsetY = sy - iy * next;
      state.scale = next;
      callbacks.onZoomChange(next);
      draw();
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

    return { draw, fitView, computeBboxArea, hexToRgba };
  }

  return { create, computeBboxArea, hexToRgba };
})();
