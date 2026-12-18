/** SegLabel 主应用入口：协调图片标注工作台、视频推理工作台与多源导入 */
(() => {
  "use strict";

  const api = window.SegAPI;
  const $ = (id) => document.getElementById(id);

  const state = {
    view: "images", // images | videos
    ready: false,
    sourcePath: null,
    sourceType: null,
    quickPaths: [],
    classes: [],
    settings: {
      threshold: 0.5,
      min_area: 60,
      simplify_eps: 0.25,
      refine_mode: "fwhm",
      edge_refine: true,
      fwhm_ratio: 0.45,
      fwhm_search_in: 7.0,
      fwhm_search_out: 3.0,
      subpixel_scale: 4,
      edge_radius: 4,
      edge_min_gradient: 0.2,
      color_filter: "all",
    },

    pageOffset: 0,
    pageLimit: 100,
    pageTotal: 0,
    statusFilter: "all",
    searchQuery: "",
    imageItems: [],

    currentImage: null,
    imgEl: null,
    imgW: 0,
    imgH: 0,
    probOverlayImg: null,
    probOverlayLoadedFor: null,
    annotationStatus: "unsegmented",
    hasProb: false,
    instances: [],
    selectedIds: new Set(),

    tool: "select",
    activeClassId: 0,
    brushRadius: 10,
    showProbOverlay: false,
    showCandidates: true,
    autoInferOnNav: false,

    scale: 1,
    offsetX: 0,
    offsetY: 0,
    navMode: localStorage.getItem("seglabel_nav_mode") || "auto", // auto | trackpad | mouse

    spaceDown: false,
    panning: false,
    panStart: null,
    mouseImg: null,
    mouseScreen: null,
    marquee: null,
    roiDrag: null,
    roiPreview: null,
    draggingVertex: null,
    brushStroke: null,
    polyDraft: [],

    undoStack: [],
    redoStack: [],
    saveTimer: null,
    rethresholdTimer: null,
    roiThrTimer: null,
  };

  let canvasCtrl = null;
  let videoStudio = null;
  let lastExportName = null;

  // ----------------------------- 基础工具 -----------------------------
  function toast(msg, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function setLoading(show, text = "推理中...") {
    $("loadingText").textContent = text;
    $("canvasLoading").classList.toggle("hidden", !show);
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function uid() {
    return Math.random().toString(16).slice(2, 12);
  }

  function getClassInfo(cid) {
    return state.classes.find((c) => Number(c.id) === Number(cid)) || null;
  }

  function getSingleSelected() {
    if (state.selectedIds.size !== 1) return null;
    const id = Array.from(state.selectedIds)[0];
    return state.instances.find((x) => x.id === id) || null;
  }

  function loadHtmlImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`无法加载图像: ${src}`));
      img.src = src;
    });
  }

  function openModal(id) {
    $(id).classList.remove("hidden");
  }
  function closeModal(id) {
    $(id).classList.add("hidden");
  }

  // ----------------------------- 视图切换与数据源导入 -----------------------------
  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    $("viewImages").classList.toggle("hidden", viewName !== "images");
    $("viewVideos").classList.toggle("hidden", viewName !== "videos");
    if (viewName === "videos") {
      videoStudio.refresh();
    } else {
      videoStudio.stopPlay();
      if (state.imgEl) setTimeout(() => canvasCtrl.fitView(), 30);
    }
  }

  function openImportModal(tab = "path") {
    document.querySelectorAll(".modal-tab").forEach((b) => b.classList.toggle("active", b.dataset.importTab === tab));
    $("importTabPath").classList.toggle("hidden", tab !== "path");
    $("importTabUpload").classList.toggle("hidden", tab !== "upload");
    renderQuickPaths();
    openModal("modalImport");
    if (tab === "path") setTimeout(() => $("importPathInput").focus(), 40);
  }

  function renderQuickPaths() {
    const chips = $("emptyQuickChips");
    const list = $("modalQuickPaths");
    chips.innerHTML = "";
    list.innerHTML = "";
    for (const item of state.quickPaths) {
      // 空状态快捷按钮
      if (item.type !== "video_dir" && item.type !== "video_file") {
        const chip = document.createElement("button");
        chip.className = "quick-chip";
        chip.textContent = item.label;
        chip.addEventListener("click", () => runImportPath(item.path));
        chips.appendChild(chip);
      }
      // 弹窗快捷列表
      const row = document.createElement("div");
      row.className = "quick-row";
      const badge = item.type.includes("video") ? "视频" : "图片";
      row.innerHTML = `
        <div>
          <div style="font-weight:600;font-size:12.5px">${item.label}</div>
          <div class="quick-row-path">${item.path}</div>
        </div>
        <span class="tag">${badge}</span>
      `;
      row.addEventListener("click", () => runImportPath(item.path));
      list.appendChild(row);
    }
  }

  async function runImportPath(rawPath) {
    const p = (rawPath || "").trim();
    if (!p) {
      toast("请输入路径", "error");
      return;
    }
    try {
      const res = await api.importPath(p);
      closeModal("modalImport");
      if (res.kind === "video_file" || res.kind === "video_dir") {
        const autoId = res.video ? res.video.id : (res.imported && res.imported[0] ? res.imported[0].id : null);
        videoStudio.setVideos(res.videos, autoId);
        switchView("videos");
        toast(res.kind === "video_dir" ? `已导入 ${res.imported.length} 个视频` : `已导入视频: ${res.video.name}`, "success");
      } else {
        await applyProjectInfo(res.project, true);
        switchView("images");
        toast(`已导入 ${res.project.stats.total} 张图片`, "success");
      }
    } catch (err) {
      toast(`导入失败: ${err.message}`, "error");
    }
  }

  async function handleUploadImages(fileList) {
    if (!fileList || !fileList.length) return;
    try {
      const res = await api.uploadImages(fileList);
      closeModal("modalImport");
      await applyProjectInfo(res.project, true, res.project.uploaded && res.project.uploaded[0]);
      switchView("images");
      toast(`已上传 ${fileList.length} 张图片`, "success");
    } catch (err) {
      toast(`上传图片失败: ${err.message}`, "error");
    }
  }

  async function handleUploadVideo(file) {
    if (!file) return;
    try {
      toast("视频上传中，请稍候...");
      const res = await api.uploadVideo(file);
      closeModal("modalImport");
      videoStudio.setVideos(res.videos, res.video.id);
      switchView("videos");
      toast(`已上传视频: ${res.video.name}`, "success");
    } catch (err) {
      toast(`上传视频失败: ${err.message}`, "error");
    }
  }

  // ----------------------------- 项目状态与应用 -----------------------------
  async function applyProjectInfo(proj, reloadList = false, selectSpecific = null) {
    state.ready = Boolean(proj.ready);
    state.sourcePath = proj.source_path;
    state.sourceType = proj.source_type;
    state.quickPaths = proj.quick_paths || [];
    state.classes = proj.classes || [];
    if (state.classes.length && !state.classes.some((c) => Number(c.id) === Number(state.activeClassId))) {
      state.activeClassId = state.classes[0].id;
    }
    Object.assign(state.settings, proj.settings || {});
    syncSlidersFromParams(state.settings);
    renderClassGrid();
    renderQuickPaths();
    updateGlobalStats(proj.stats);

    if (proj.device) {
      const modelTag = proj.model_name
        ? `${proj.model_name}${Array.isArray(proj.input_size) && proj.input_size[0] ? ` ${proj.input_size[0]}` : ""} · `
        : "";
      $("devicePill").textContent = `${modelTag}${proj.device}${proj.half ? " FP16" : " FP32"}`;
    }

    $("sourceDot").classList.toggle("ready", state.ready);
    if (state.ready && state.sourcePath) {
      const tail = state.sourcePath.split("/").filter(Boolean).pop() || state.sourcePath;
      $("sourceLabel").textContent = `${tail} (${proj.stats.total})`;
    } else {
      $("sourceLabel").textContent = "导入数据源";
    }
    $("progressPill").classList.toggle("hidden", !state.ready);
    $("imageEmptyStage").classList.toggle("hidden", state.ready);
    $("imageStudio").classList.toggle("hidden", !state.ready);

    if (state.ready && reloadList) {
      await loadImagePage(0);
      if (selectSpecific && state.imageItems.some((x) => x.name === selectSpecific)) {
        await selectImage(selectSpecific);
      } else if (state.imageItems.length) {
        await selectImage(state.imageItems[0].name);
      }
    }
  }

  function updateGlobalStats(stats) {
    if (!stats) return;
    $("statDone").textContent = String((stats.done || 0) + (stats.empty || 0));
    $("statTotal").textContent = String(stats.total || 0);
    $("statInst").textContent = String(stats.total_accepted_instances || 0);
  }

  async function loadImagePage(offset) {
    state.pageOffset = Math.max(0, offset);
    const data = await api.listImages(state.pageOffset, state.pageLimit, state.statusFilter, state.searchQuery);
    state.pageTotal = data.total;
    state.imageItems = data.items;
    renderImageList();
  }

  function renderImageList() {
    const el = $("imageList");
    el.innerHTML = "";
    for (const item of state.imageItems) {
      const row = document.createElement("div");
      row.className = `file-item${item.name === state.currentImage ? " active" : ""}`;
      row.innerHTML = `
        <span class="dot dot-${item.status}" title="${item.status}"></span>
        <span class="file-name" title="${item.name}">${item.name}</span>
        <span class="file-badge">${item.accepted_count}/${item.candidate_count}</span>
      `;
      row.addEventListener("click", () => selectImage(item.name));
      el.appendChild(row);
    }
    const s = state.pageTotal ? state.pageOffset + 1 : 0;
    const e = Math.min(state.pageOffset + state.pageLimit, state.pageTotal);
    $("pageInfo").textContent = `${s}-${e} / ${state.pageTotal}`;
    $("btnPagePrev").disabled = state.pageOffset <= 0;
    $("btnPageNext").disabled = state.pageOffset + state.pageLimit >= state.pageTotal;
  }

  function updateImageListItemLocal(name, ann) {
    const item = state.imageItems.find((x) => x.name === name);
    if (!item) return;
    item.status = ann.status;
    item.has_prob = ann.has_prob;
    item.accepted_count = (ann.instances || []).filter((x) => x.status === "accepted").length;
    item.candidate_count = (ann.instances || []).filter((x) => x.status !== "accepted").length;
    renderImageList();
  }

  async function selectImage(name) {
    if (state.currentImage && state.saveTimer) await saveCurrentAnnotation();
    clearRoiPreview();
    state.polyDraft = [];
    state.undoStack = [];
    state.redoStack = [];
    state.selectedIds.clear();
    state.currentImage = name;
    state.probOverlayImg = null;
    state.probOverlayLoadedFor = null;
    renderImageList();

    $("statusImageName").textContent = name;
    setLoading(true, "加载图片...");
    try {
      const [ann, imgEl] = await Promise.all([api.getAnnotation(name), loadHtmlImage(api.imageFileUrl(name))]);
      state.imgEl = imgEl;
      state.imgW = imgEl.naturalWidth;
      state.imgH = imgEl.naturalHeight;
      $("statusImageSize").textContent = `${state.imgW} × ${state.imgH}`;

      applyAnnotationPayload(ann);
      canvasCtrl.fitView();
      if (state.showProbOverlay && state.hasProb) loadProbOverlay(name);
      if (state.autoInferOnNav && !state.hasProb) {
        setLoading(false);
        await runSegmentSingle(false, false);
        return;
      }
    } catch (err) {
      toast(`加载图片失败: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  function applyAnnotationPayload(ann) {
    state.annotationStatus = ann.status || "unsegmented";
    state.hasProb = Boolean(ann.has_prob);
    state.instances = ann.instances || [];
    if (ann.params) syncSlidersFromParams(ann.params);
    const badge = $("probCacheBadge");
    badge.textContent = state.hasProb ? "已缓存" : "未缓存";
    badge.className = `tag${state.hasProb ? " tag-ok" : ""}`;
    pruneSelection();
    renderAll();
  }

  async function loadProbOverlay(name) {
    if (!state.hasProb) return;
    try {
      const img = await loadHtmlImage(api.probOverlayUrl(name));
      if (state.currentImage === name) {
        state.probOverlayImg = img;
        state.probOverlayLoadedFor = name;
        canvasCtrl.draw();
      }
    } catch (_) {}
  }

  async function navigateImage(delta) {
    if (!state.imageItems.length) return;
    const idx = state.imageItems.findIndex((x) => x.name === state.currentImage);
    const nextIdx = idx === -1 ? 0 : idx + delta;
    if (nextIdx >= 0 && nextIdx < state.imageItems.length) {
      await selectImage(state.imageItems[nextIdx].name);
    } else if (nextIdx >= state.imageItems.length && state.pageOffset + state.pageLimit < state.pageTotal) {
      await loadImagePage(state.pageOffset + state.pageLimit);
      if (state.imageItems.length) await selectImage(state.imageItems[0].name);
    } else if (nextIdx < 0 && state.pageOffset > 0) {
      await loadImagePage(Math.max(0, state.pageOffset - state.pageLimit));
      if (state.imageItems.length) await selectImage(state.imageItems[state.imageItems.length - 1].name);
    } else {
      toast(delta > 0 ? "已是最后一张" : "已是第一张");
    }
  }

  // ----------------------------- 撤销重做 & 自动保存 -----------------------------
  function pushUndo() {
    state.undoStack.push(deepClone(state.instances));
    if (state.undoStack.length > 40) state.undoStack.shift();
    state.redoStack = [];
  }

  function undo() {
    if (!state.undoStack.length) return;
    state.redoStack.push(deepClone(state.instances));
    state.instances = state.undoStack.pop();
    pruneSelection();
    renderAll();
    scheduleSave();
  }

  function redo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(deepClone(state.instances));
    state.instances = state.redoStack.pop();
    pruneSelection();
    renderAll();
    scheduleSave();
  }

  function pruneSelection() {
    const valid = new Set(state.instances.map((x) => x.id));
    for (const id of Array.from(state.selectedIds)) if (!valid.has(id)) state.selectedIds.delete(id);
  }

  function scheduleSave() {
    if (state.saveTimer) clearTimeout(state.saveTimer);
    state.saveTimer = setTimeout(() => saveCurrentAnnotation(), 250);
  }

  async function saveCurrentAnnotation(overrideStatus = null) {
    if (!state.currentImage) return;
    if (state.saveTimer) {
      clearTimeout(state.saveTimer);
      state.saveTimer = null;
    }
    try {
      const res = await api.saveAnnotation({
        image: state.currentImage,
        status: overrideStatus || state.annotationStatus,
        params: getCurrentSliderParams(),
        instances: state.instances,
      });
      state.annotationStatus = res.annotation.status;
      updateGlobalStats(res.stats);
      updateImageListItemLocal(state.currentImage, res.annotation);
    } catch (err) {
      toast(`保存失败: ${err.message}`, "error");
    }
  }

  // ----------------------------- 参数控制与 BiRefNet 分割 -----------------------------
  function syncSlidersFromParams(p) {
    if (p.threshold != null) {
      $("sliderThreshold").value = p.threshold;
      $("valThreshold").textContent = Number(p.threshold).toFixed(2);
    }
    if (p.min_area != null) {
      $("sliderMinArea").value = p.min_area;
      $("valMinArea").textContent = String(p.min_area);
    }
    if (p.simplify_eps != null) {
      $("sliderSimplifyEps").value = p.simplify_eps;
      $("valSimplifyEps").textContent = Number(p.simplify_eps).toFixed(2);
    }
    if (p.refine_mode != null) {
      $("selectRefineMode").value = p.refine_mode;
      $("fwhmSliderGroup").classList.toggle("hidden", p.refine_mode !== "fwhm");
    }
    if (p.fwhm_ratio != null) {
      $("sliderFwhmRatio").value = p.fwhm_ratio;
      $("valFwhmRatio").textContent = Number(p.fwhm_ratio).toFixed(2);
      $("roiFwhmSlider").value = p.fwhm_ratio;
      $("roiFwhmVal").textContent = Number(p.fwhm_ratio).toFixed(2);
    }
    if (p.color_filter != null) $("selectColorFilter").value = p.color_filter;
  }

  function getCurrentSliderParams() {
    const refineMode = $("selectRefineMode").value;
    return {
      threshold: parseFloat($("sliderThreshold").value),
      min_area: parseInt($("sliderMinArea").value, 10),
      simplify_eps: parseFloat($("sliderSimplifyEps").value),
      refine_mode: refineMode,
      edge_refine: refineMode !== "none",
      fwhm_ratio: parseFloat($("sliderFwhmRatio").value),
      fwhm_search_in: state.settings.fwhm_search_in ?? 7.0,
      fwhm_search_out: state.settings.fwhm_search_out ?? 3.0,
      subpixel_scale: state.settings.subpixel_scale ?? 4,
      edge_radius: state.settings.edge_radius ?? 4,
      edge_min_gradient: state.settings.edge_min_gradient ?? 0.2,
      color_filter: $("selectColorFilter").value,
    };
  }

  async function runSegmentSingle(forceInfer = false, replaceAll = false) {
    if (!state.currentImage) return;
    setLoading(true, forceInfer ? "BiRefNet 重新推理中..." : "BiRefNet 预分割中...");
    try {
      const res = await api.segmentSingle({
        image: state.currentImage,
        force_infer: forceInfer,
        replace_all: replaceAll,
        ...getCurrentSliderParams(),
      });
      pushUndo();
      applyAnnotationPayload(res.annotation);
      updateGlobalStats(res.stats);
      updateImageListItemLocal(state.currentImage, res.annotation);
      if (state.showProbOverlay) loadProbOverlay(state.currentImage);
      toast(`分割完成：${res.annotation.instances.length} 个实例`, "success");
    } catch (err) {
      toast(`分割失败: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  function triggerLiveRethreshold() {
    if (!state.currentImage || !state.hasProb) return;
    if (state.rethresholdTimer) clearTimeout(state.rethresholdTimer);
    state.rethresholdTimer = setTimeout(async () => {
      try {
        const res = await api.rethreshold({
          image: state.currentImage,
          preserve_accepted: true,
          ...getCurrentSliderParams(),
        });
        applyAnnotationPayload(res.annotation);
        updateGlobalStats(res.stats);
        updateImageListItemLocal(state.currentImage, res.annotation);
      } catch (err) {
        toast(err.message, "error");
      }
    }, 50);
  }

  // ----------------------------- ROI 局部重跑 -----------------------------
  async function runRoiInfer(x1, y1, x2, y2) {
    if (!state.currentImage || Math.abs(x2 - x1) < 8 || Math.abs(y2 - y1) < 8) return;
    setLoading(true, "局部区域高分辨率重跑中...");
    try {
      const p = getCurrentSliderParams();
      const res = await api.opRoiInfer({
        image: state.currentImage,
        roi: [x1, y1, x2, y2],
        threshold: parseFloat($("roiThrSlider").value) || p.threshold,
        min_area: 20,
        simplify_eps: p.simplify_eps,
        refine_mode: p.refine_mode,
        edge_refine: p.edge_refine,
        fwhm_ratio: parseFloat($("roiFwhmSlider").value) || p.fwhm_ratio,
        subpixel_scale: p.subpixel_scale,
        class_id: state.activeClassId,
      });
      state.roiPreview = res;
      $("roiClassSelect").value = String(state.activeClassId);
      $("roiFloating").classList.remove("hidden");
      canvasCtrl.draw();
    } catch (err) {
      toast(`局部重跑失败: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  function triggerRoiRethreshold() {
    if (!state.roiPreview) return;
    if (state.roiThrTimer) clearTimeout(state.roiThrTimer);
    state.roiThrTimer = setTimeout(async () => {
      if (!state.roiPreview) return;
      try {
        const p = getCurrentSliderParams();
        state.roiPreview = await api.opRoiRethreshold({
          roi_id: state.roiPreview.roi_id,
          threshold: parseFloat($("roiThrSlider").value),
          min_area: 20,
          simplify_eps: p.simplify_eps,
          refine_mode: p.refine_mode,
          edge_refine: p.edge_refine,
          fwhm_ratio: parseFloat($("roiFwhmSlider").value),
          subpixel_scale: p.subpixel_scale,
          class_id: parseInt($("roiClassSelect").value, 10),
        });
        canvasCtrl.draw();
      } catch (err) {
        toast(err.message, "error");
      }
    }, 40);
  }

  function acceptRoiPreview() {
    if (!state.roiPreview) return;
    const cid = parseInt($("roiClassSelect").value, 10);
    const added = (state.roiPreview.instances || []).map((inst) => ({
      ...inst, class_id: cid, status: "accepted", source: "roi_crop", edited: true,
    }));
    if (!added.length) {
      toast("当前阈值下区域内无实例，请调低阈值", "error");
      return;
    }
    pushUndo();
    state.instances.push(...added);
    state.selectedIds = new Set(added.map((x) => x.id));
    clearRoiPreview();
    renderAll();
    scheduleSave();
    toast(`已添加 ${added.length} 个局部高清实例`, "success");
  }

  function clearRoiPreview() {
    state.roiPreview = null;
    state.roiDrag = null;
    $("roiFloating").classList.add("hidden");
    if (canvasCtrl) canvasCtrl.draw();
  }

  // ----------------------------- 实例编辑动作 -----------------------------
  function assignClassToSelected(classId) {
    if (!state.selectedIds.size) return;
    pushUndo();
    for (const inst of state.instances) {
      if (state.selectedIds.has(inst.id)) {
        inst.class_id = classId;
        inst.status = "accepted";
      }
    }
    renderAll();
    scheduleSave();
  }

  function deleteSelected() {
    if (!state.selectedIds.size) return;
    pushUndo();
    state.instances = state.instances.filter((x) => !state.selectedIds.has(x.id));
    state.selectedIds.clear();
    renderAll();
    scheduleSave();
  }

  function keepOnlySelected() {
    if (!state.selectedIds.size) {
      toast("请先选中需要保留的轮廓", "error");
      return;
    }
    const before = state.instances.length;
    const kept = state.instances.filter((x) => state.selectedIds.has(x.id) || x.status === "accepted");
    if (kept.length === before) {
      toast("没有需要删除的其他轮廓");
      return;
    }
    pushUndo();
    state.instances = kept;
    pruneSelection();
    renderAll();
    scheduleSave();
    toast(`已保留所选，删除了其余 ${before - kept.length} 个轮廓`, "success");
  }

  function clearAllCandidates() {
    const kept = state.instances.filter((x) => x.status === "accepted");
    if (kept.length === state.instances.length) return;
    pushUndo();
    state.instances = kept;
    pruneSelection();
    renderAll();
    scheduleSave();
  }

  async function mergeSelected(mode) {
    const selected = state.instances.filter((x) => state.selectedIds.has(x.id));
    if (selected.length < 2) {
      toast("请先选中至少 2 个实例（框选或 Shift+点选）", "error");
      return;
    }
    try {
      const p = getCurrentSliderParams();
      const res = await api.opMerge({
        image: state.currentImage,
        polygons: selected.map((x) => x.polygon),
        mode,
        simplify_eps: p.simplify_eps,
        bridge_width: 2,
      });
      pushUndo();
      const firstAcc = selected.find((x) => x.class_id != null);
      const merged = {
        id: uid(),
        class_id: firstAcc ? firstAcc.class_id : state.activeClassId,
        status: "accepted",
        polygon: res.polygon,
        bbox: res.bbox,
        area: res.area,
        source: "merged",
        edited: true,
      };
      state.instances = state.instances.filter((x) => !state.selectedIds.has(x.id));
      state.instances.push(merged);
      state.selectedIds = new Set([merged.id]);
      renderAll();
      scheduleSave();
      toast(`已合并 ${selected.length} 个实例`, "success");
    } catch (err) {
      toast(`合并失败: ${err.message}`, "error");
    }
  }

  async function edgeSnapSelected() {
    const selected = state.instances.filter((x) => state.selectedIds.has(x.id));
    if (!selected.length) {
      toast("请先选中至少 1 个实例", "error");
      return;
    }
    try {
      const p = getCurrentSliderParams();
      const mode = p.refine_mode === "none" ? "fwhm" : p.refine_mode;
      const results = await Promise.all(
        selected.map((inst) =>
          api.opEdgeSnap({
            image: state.currentImage,
            polygon: inst.polygon,
            refine_mode: mode,
            fwhm_ratio: p.fwhm_ratio,
            fwhm_search_in: p.fwhm_search_in,
            fwhm_search_out: p.fwhm_search_out,
            subpixel_scale: p.subpixel_scale,
            radius: p.edge_radius,
            min_gradient: p.edge_min_gradient,
            simplify_eps: p.simplify_eps,
          })
        )
      );
      pushUndo();
      selected.forEach((inst, i) => {
        inst.polygon = results[i].polygon;
        inst.bbox = results[i].bbox;
        inst.area = results[i].area;
        inst.edited = true;
      });
      renderAll();
      scheduleSave();
      toast(`已完成 ${selected.length} 个实例的去泛光精修`, "success");
    } catch (err) {
      toast(`精修失败: ${err.message}`, "error");
    }
  }

  async function commitBrushStroke(stroke) {
    if (!state.currentImage || !stroke.points.length) return;
    const target = getSingleSelected();
    if (!target && stroke.mode === "erase") {
      toast("橡皮擦请先选中 1 个实例", "error");
      return;
    }
    try {
      const p = getCurrentSliderParams();
      const res = await api.opBrush({
        image: state.currentImage,
        polygon: target ? target.polygon : null,
        strokes: [stroke],
        simplify_eps: p.simplify_eps,
        min_area: 16,
      });
      const polys = res.polygons || [];
      pushUndo();
      if (target) {
        const idx = state.instances.findIndex((x) => x.id === target.id);
        if (!polys.length) {
          state.instances.splice(idx, 1);
          state.selectedIds.clear();
        } else {
          const reps = polys.map((item, i) => ({
            id: i === 0 ? target.id : uid(),
            class_id: target.class_id ?? state.activeClassId,
            status: "accepted",
            polygon: item.polygon,
            bbox: item.bbox,
            area: item.area,
            source: target.source,
            edited: true,
          }));
          state.instances.splice(idx, 1, ...reps);
          state.selectedIds = new Set([reps[0].id]);
          if (reps.length > 1) toast(`已拆分为 ${reps.length} 个实例`, "success");
        }
      } else if (polys.length) {
        const created = polys.map((item) => ({
          id: uid(), class_id: state.activeClassId, status: "accepted",
          polygon: item.polygon, bbox: item.bbox, area: item.area, source: "manual", edited: true,
        }));
        state.instances.push(...created);
        state.selectedIds = new Set([created[0].id]);
      }
      renderAll();
      scheduleSave();
    } catch (err) {
      toast(`画笔更新失败: ${err.message}`, "error");
    }
  }

  function finishManualPolygon() {
    if (state.polyDraft.length < 3) {
      state.polyDraft = [];
      canvasCtrl.draw();
      return;
    }
    const { bbox, area } = window.CanvasController.computeBboxArea(state.polyDraft);
    pushUndo();
    const inst = {
      id: uid(),
      class_id: state.activeClassId,
      status: "accepted",
      polygon: state.polyDraft.map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100]),
      bbox,
      area,
      source: "manual",
      edited: true,
    };
    state.instances.push(inst);
    state.selectedIds = new Set([inst.id]);
    state.polyDraft = [];
    renderAll();
    scheduleSave();
  }

  async function confirmAndNext() {
    if (!state.currentImage) return;
    const acc = state.instances.filter((x) => x.status === "accepted");
    await saveCurrentAnnotation(acc.length > 0 ? "done" : "empty");
    await navigateImage(1);
  }

  async function markEmptyAndNext() {
    if (!state.currentImage) return;
    pushUndo();
    state.instances = [];
    state.selectedIds.clear();
    renderAll();
    await saveCurrentAnnotation("empty");
    await navigateImage(1);
  }

  // ----------------------------- 渲染右侧栏 -----------------------------
  function renderClassGrid() {
    const grid = $("classGrid");
    const roiSel = $("roiClassSelect");
    const batchSel = $("batchAutoClass");
    grid.innerHTML = "";
    roiSel.innerHTML = "";
    if (batchSel) batchSel.innerHTML = "";
    state.classes.forEach((cls, idx) => {
      const btn = document.createElement("button");
      btn.className = `class-tab${Number(cls.id) === Number(state.activeClassId) ? " active" : ""}`;
      btn.innerHTML = `<span class="swatch" style="background:${cls.color}"></span><span>${cls.name}</span><span class="kbd">${idx + 1}</span>`;
      btn.addEventListener("click", () => {
        state.activeClassId = Number(cls.id);
        renderClassGrid();
        if (state.tool !== "quick" && state.selectedIds.size > 0) {
          assignClassToSelected(Number(cls.id));
        }
      });
      grid.appendChild(btn);

      const opt = document.createElement("option");
      opt.value = String(cls.id);
      opt.textContent = cls.name;
      roiSel.appendChild(opt);

      if (batchSel) {
        const opt2 = document.createElement("option");
        opt2.value = String(cls.id);
        opt2.textContent = `自动归为: ${cls.name}`;
        batchSel.appendChild(opt2);
      }
    });
    roiSel.value = String(state.activeClassId);
    if (batchSel) batchSel.value = String(state.activeClassId);
  }

  function setTool(toolName) {
    state.tool = toolName;
    if (toolName !== "polygon") state.polyDraft = [];
    document.querySelectorAll(".tb-btn[data-tool]").forEach((b) => b.classList.toggle("active", b.dataset.tool === toolName));
    $("brushHud").classList.toggle("hidden", toolName !== "brush" && toolName !== "eraser");
    if (canvasCtrl) {
      canvasCtrl.updateCursor();
      canvasCtrl.draw();
    }
  }

  function renderInstanceList() {
    const list = $("instanceList");
    list.innerHTML = "";
    const accepted = state.instances.filter((x) => x.status === "accepted");
    const candidates = state.instances.filter((x) => x.status !== "accepted");
    $("cntAccepted").textContent = String(accepted.length);
    $("cntCandidate").textContent = String(candidates.length);
    $("selectedCount").textContent = String(state.selectedIds.size);

    for (const inst of [...accepted, ...candidates]) {
      const cls = inst.status === "accepted" ? getClassInfo(inst.class_id) : null;
      const color = cls ? cls.color : "#d97706";
      const label = cls ? cls.name : "待筛选";
      const row = document.createElement("div");
      row.className = `inst-row${state.selectedIds.has(inst.id) ? " selected" : ""}`;
      row.innerHTML = `
        <span class="inst-badge" style="background:${window.CanvasController.hexToRgba(color, 0.14)};color:${color}">${label}</span>
        <span>${inst.polygon.length}点</span>
        <span class="inst-info">${Math.round(inst.area || 0)}px²</span>
        <button class="inst-rm" title="删除">×</button>
      `;
      row.addEventListener("click", (e) => {
        if (e.target.classList.contains("inst-rm")) return;
        if (e.shiftKey) {
          if (state.selectedIds.has(inst.id)) state.selectedIds.delete(inst.id);
          else state.selectedIds.add(inst.id);
        } else {
          state.selectedIds = new Set([inst.id]);
        }
        renderAll();
      });
      row.addEventListener("dblclick", (e) => {
        if (e.target.classList.contains("inst-rm")) return;
        state.selectedIds = new Set([inst.id]);
        renderAll();
        if (inst.bbox && canvasCtrl) canvasCtrl.focusBbox(inst.bbox, true);
      });
      row.querySelector(".inst-rm").addEventListener("click", (e) => {
        e.stopPropagation();
        pushUndo();
        state.instances = state.instances.filter((x) => x.id !== inst.id);
        state.selectedIds.delete(inst.id);
        renderAll();
        scheduleSave();
      });
      list.appendChild(row);
    }
  }

  function renderAll() {
    renderInstanceList();
    if (canvasCtrl) canvasCtrl.draw();
  }

  // ----------------------------- 批量任务与弹窗逻辑 -----------------------------
  async function pollBatchStatus() {
    try {
      const res = await api.batchStatus();
      updateGlobalStats(res.stats);
      const b = res.batch;
      const banner = $("batchBanner");
      if (b.running) {
        banner.classList.remove("hidden");
        const pct = b.total > 0 ? Math.round((b.processed / b.total) * 100) : 0;
        $("batchBannerText").textContent = `批量处理 ${b.processed}/${b.total} (${b.speed_ips}张/秒)`;
        $("batchProgressFill").style.width = `${pct}%`;
        setTimeout(pollBatchStatus, 900);
      } else if (!banner.classList.contains("hidden")) {
        banner.classList.add("hidden");
        if (b.error) toast(`批量处理出错: ${b.error}`, "error");
        else if (b.processed > 0) {
          toast(`批量处理完成（${b.processed} 张）`, "success");
          await loadImagePage(state.pageOffset);
          if (state.currentImage) await selectImage(state.currentImage);
        }
      }
    } catch (_) {}
  }

  function appendClassRow(cls) {
    const row = document.createElement("div");
    row.className = "class-editor-row";
    row.innerHTML = `
      <input type="number" class="cls-id" value="${cls.id}" style="width:60px" />
      <input type="text" class="cls-name" value="${cls.name}" placeholder="类别名称" />
      <input type="color" class="cls-color" value="${cls.color || "#10b981"}" />
      <button class="btn btn-danger-soft btn-xs cls-del">删</button>
    `;
    row.querySelector(".cls-del").addEventListener("click", () => row.remove());
    $("classEditorList").appendChild(row);
  }

  // ----------------------------- 初始化与事件绑定 -----------------------------
  async function init() {
    canvasCtrl = window.CanvasController.create({
      canvas: $("mainCanvas"),
      wrapper: $("canvasWrapper"),
      state,
      callbacks: {
        getClassInfo,
        pushUndo,
        clearRoiPreview,
        onZoomChange: (s) => {
          const pct = `${Math.round(s * 100)}%`;
          $("statusZoom").textContent = pct;
          $("btnZoomReset").textContent = pct;
        },
        onCursorMove: (x, y) => { $("statusCursor").textContent = `XY: ${Math.round(x)}, ${Math.round(y)}`; },
        onSelectionChange: () => renderAll(),
        onMutated: () => { renderAll(); scheduleSave(); },
        onDeleteSingle: (id) => {
          pushUndo();
          state.instances = state.instances.filter((x) => x.id !== id);
          state.selectedIds.delete(id);
          renderAll();
          scheduleSave();
        },
        onQuickAssign: (hit) => {
          pushUndo();
          hit.class_id = state.activeClassId;
          hit.status = "accepted";
          state.selectedIds = new Set([hit.id]);
          renderAll();
          scheduleSave();
        },
        onRoiSelect: runRoiInfer,
        onBrushCommit: commitBrushStroke,
        onFinishPolygon: finishManualPolygon,
      },
    });

    videoStudio = window.VideoStudio.create({
      api,
      toast,
      onOpenImport: (tab) => openImportModal(tab),
      onFrameExtracted: async (proj) => {
        await applyProjectInfo(proj, true, proj.uploaded && proj.uploaded[0]);
        switchView("images");
      },
    });

    bindEvents();

    try {
      $("userLabel").textContent = `用户: ${api.getUserId()}`;
      const proj = await api.getProject();
      await applyProjectInfo(proj, Boolean(proj.ready));
      if (proj.videos) videoStudio.setVideos(proj.videos);
      pollBatchStatus();
    } catch (err) {
      toast(`服务连接失败: ${err.message}`, "error");
    }
  }

  function renderExistingUsersList(users) {
    const list = $("existingUsersList");
    list.innerHTML = "";
    for (const u of users || []) {
      const row = document.createElement("div");
      row.className = "quick-row";
      const isCurrent = u.user_id === api.getUserId();
      row.innerHTML = `
        <div>
          <div style="font-weight:600;font-size:12.5px">${u.user_id}${isCurrent ? "（当前）" : ""}</div>
          <div class="quick-row-path">${u.source_path || (u.ready ? "已有工作区数据" : "尚未导入数据源")}</div>
        </div>
        <span class="tag${isCurrent ? " tag-ok" : ""}">${isCurrent ? "当前" : "切换"}</span>
      `;
      row.addEventListener("click", () => {
        if (!isCurrent) switchUserSession(u.user_id);
      });
      list.appendChild(row);
    }
    if (!list.children.length) list.innerHTML = `<div class="muted-xs">暂无其他用户空间</div>`;
  }

  async function openUserModal() {
    $("renameUserInput").value = api.getUserId();
    $("userIdInput").value = "";
    $("existingUsersList").innerHTML = `<div class="muted-xs">加载中...</div>`;
    openModal("modalUser");
    try {
      const res = await api.listUsers();
      renderExistingUsersList(res.users);
    } catch (_) {
      $("existingUsersList").innerHTML = "";
    }
  }

  async function renameCurrentUserSession(rawNewUid) {
    const clean = (rawNewUid || "").trim();
    if (!clean) {
      toast("请输入新的用户名", "error");
      return;
    }
    try {
      if (state.currentImage && state.saveTimer) await saveCurrentAnnotation();
      const res = await api.renameUser(clean);
      const finalUid = api.setUserId(res.user_id);
      $("userLabel").textContent = `用户: ${finalUid}`;
      closeModal("modalUser");
      await applyProjectInfo(res.project, Boolean(res.project.ready), state.currentImage);
      videoStudio.setVideos(res.project.videos || []);
      toast(`已将当前空间重命名为「${finalUid}」，全部标注数据已保留`, "success");
    } catch (err) {
      toast(`重命名失败: ${err.message}`, "error");
    }
  }

  async function switchUserSession(rawUid) {
    try {
      const uid = api.setUserId(rawUid);
      $("userLabel").textContent = `用户: ${uid}`;
      closeModal("modalUser");
      // 重置前端状态并加载目标用户独立工作区
      state.currentImage = null;
      state.imgEl = null;
      state.instances = [];
      state.selectedIds.clear();
      state.undoStack = [];
      state.redoStack = [];
      clearRoiPreview();
      const proj = await api.getProject();
      await applyProjectInfo(proj, Boolean(proj.ready));
      videoStudio.setVideos(proj.videos || []);
      await videoStudio.refresh();
      pollBatchStatus();
      toast(`已切换至独立工作空间: ${uid}`, "success");
    } catch (err) {
      toast(`切换失败: ${err.message}`, "error");
    }
  }

  function bindEvents() {
    document.querySelectorAll(".mode-tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
    document.querySelectorAll(".modal-tab").forEach((b) =>
      b.addEventListener("click", () => openImportModal(b.dataset.importTab))
    );
    document.querySelectorAll("[data-close]").forEach((b) =>
      b.addEventListener("click", () => closeModal(b.dataset.close))
    );

    $("btnOpenUser").addEventListener("click", openUserModal);
    $("btnCleanupUsers").addEventListener("click", async () => {
      try {
        const res = await api.cleanupEmptyUsers();
        renderExistingUsersList(res.users);
        toast(res.count > 0 ? `已清理 ${res.count} 个未导入数据源的空空间` : "没有可清理的空空间", "success");
      } catch (err) {
        toast(`清理失败: ${err.message}`, "error");
      }
    });
    $("btnRenameUser").addEventListener("click", () => renameCurrentUserSession($("renameUserInput").value));
    $("renameUserInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") renameCurrentUserSession($("renameUserInput").value);
    });
    $("btnSwitchUser").addEventListener("click", () => switchUserSession($("userIdInput").value));
    $("userIdInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") switchUserSession($("userIdInput").value);
    });
    $("btnOpenImport").addEventListener("click", () => openImportModal("path"));
    $("btnEmptyImport").addEventListener("click", () => openImportModal("path"));
    $("btnEmptyUpload").addEventListener("click", () => openImportModal("upload"));

    $("btnSubmitImportPath").addEventListener("click", () => runImportPath($("importPathInput").value));
    $("importPathInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runImportPath($("importPathInput").value);
    });

    // 上传与拖拽支持
    $("uploadImagesInput").addEventListener("change", (e) => handleUploadImages(e.target.files));
    $("uploadVideoInput").addEventListener("change", (e) => handleUploadVideo(e.target.files[0]));
    [
      [$("dropImages"), (files) => handleUploadImages(files)],
      [$("dropVideo"), (files) => handleUploadVideo(files[0])],
    ].forEach(([zone, handler]) => {
      zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
      zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
      zone.addEventListener("drop", (e) => {
        e.preventDefault();
        zone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files.length) handler(e.dataTransfer.files);
      });
    });

    // 工具条
    document.querySelectorAll(".tb-btn[data-tool]").forEach((b) =>
      b.addEventListener("click", () => setTool(b.dataset.tool))
    );
    $("btnToggleProb").addEventListener("click", () => {
      state.showProbOverlay = !state.showProbOverlay;
      $("btnToggleProb").classList.toggle("active", state.showProbOverlay);
      if (state.showProbOverlay && state.currentImage && state.probOverlayLoadedFor !== state.currentImage) {
        loadProbOverlay(state.currentImage);
      }
      canvasCtrl.draw();
    });
    $("btnToggleCandidates").addEventListener("click", () => {
      state.showCandidates = !state.showCandidates;
      $("btnToggleCandidates").classList.toggle("active", state.showCandidates);
      canvasCtrl.draw();
    });
    $("btnFitView").addEventListener("click", () => canvasCtrl.fitView(true));
    $("btnFocusSel").addEventListener("click", () => canvasCtrl.focusSelection());
    $("btnZoomIn").addEventListener("click", () => canvasCtrl.zoomBy(1.35, null, true));
    $("btnZoomOut").addEventListener("click", () => canvasCtrl.zoomBy(1 / 1.35, null, true));
    $("btnZoomReset").addEventListener("click", () => canvasCtrl.setZoom(1.0, null, true));

    const navLabels = { auto: "手势: 自动", trackpad: "手势: 触控板", mouse: "手势: 鼠标" };
    const navOrder = ["auto", "trackpad", "mouse"];
    const syncNavBtn = () => {
      $("btnNavMode").textContent = navLabels[state.navMode] || navLabels.auto;
    };
    syncNavBtn();
    $("btnNavMode").addEventListener("click", () => {
      const next = navOrder[(navOrder.indexOf(state.navMode) + 1) % navOrder.length];
      state.navMode = next;
      localStorage.setItem("seglabel_nav_mode", next);
      syncNavBtn();
      const desc = next === "auto"
        ? "自动适配：双指平移 / 捏合缩放 / 鼠标滚轮缩放"
        : next === "trackpad"
        ? "触控板模式：双指滑动平移，双指捏合缩放"
        : "鼠标模式：滚轮直接缩放，右键按住拖动平移";
      toast(desc);
    });

    $("btnUndo").addEventListener("click", undo);
    $("btnRedo").addEventListener("click", redo);
    $("btnDownloadVis").addEventListener("click", async () => {
      if (!state.currentImage) return;
      if (state.saveTimer) await saveCurrentAnnotation();
      window.location.href = api.visualizeImageUrl(state.currentImage, state.showCandidates);
    });

    // 左侧导航
    $("chkAutoInfer").addEventListener("change", (e) => { state.autoInferOnNav = e.target.checked; });
    $("filterStatus").addEventListener("change", (e) => { state.statusFilter = e.target.value; loadImagePage(0); });
    let qTimer = null;
    $("filterQuery").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      if (qTimer) clearTimeout(qTimer);
      qTimer = setTimeout(() => loadImagePage(0), 200);
    });
    $("btnPagePrev").addEventListener("click", () => loadImagePage(state.pageOffset - state.pageLimit));
    $("btnPageNext").addEventListener("click", () => loadImagePage(state.pageOffset + state.pageLimit));
    $("btnPrevImg").addEventListener("click", () => navigateImage(-1));
    $("btnNextImg").addEventListener("click", () => navigateImage(1));

    // 右侧分割与参数
    $("btnSegmentSingle").addEventListener("click", () => runSegmentSingle(false, false));
    $("btnForceInfer").addEventListener("click", () => runSegmentSingle(true, false));
    $("btnLockSettings").addEventListener("click", async () => {
      try {
        const p = getCurrentSliderParams();
        const res = await api.updateSettings(p);
        Object.assign(state.settings, res.settings);
        toast(`已锁定全局默认：${p.refine_mode.toUpperCase()} / FWHM=${p.fwhm_ratio.toFixed(2)}`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("selectRefineMode").addEventListener("change", (e) => {
      $("fwhmSliderGroup").classList.toggle("hidden", e.target.value !== "fwhm");
      triggerLiveRethreshold();
    });
    $("selectColorFilter").addEventListener("change", triggerLiveRethreshold);
    $("sliderFwhmRatio").addEventListener("input", (e) => {
      $("valFwhmRatio").textContent = Number(e.target.value).toFixed(2);
      triggerLiveRethreshold();
    });
    $("sliderThreshold").addEventListener("input", (e) => {
      $("valThreshold").textContent = Number(e.target.value).toFixed(2);
      triggerLiveRethreshold();
    });
    $("sliderMinArea").addEventListener("input", (e) => {
      $("valMinArea").textContent = String(e.target.value);
      triggerLiveRethreshold();
    });
    $("sliderSimplifyEps").addEventListener("input", (e) => {
      $("valSimplifyEps").textContent = Number(e.target.value).toFixed(2);
      triggerLiveRethreshold();
    });

    // ROI 浮层
    $("roiThrSlider").addEventListener("input", (e) => {
      $("roiThrVal").textContent = Number(e.target.value).toFixed(2);
      triggerRoiRethreshold();
    });
    $("roiFwhmSlider").addEventListener("input", (e) => {
      $("roiFwhmVal").textContent = Number(e.target.value).toFixed(2);
      triggerRoiRethreshold();
    });
    $("roiClassSelect").addEventListener("change", triggerRoiRethreshold);
    $("btnRoiAccept").addEventListener("click", acceptRoiPreview);
    $("btnRoiCancel").addEventListener("click", clearRoiPreview);

    // 实例操作
    $("btnKeepSelected").addEventListener("click", keepOnlySelected);
    $("btnMergeTight").addEventListener("click", () => mergeSelected("tight"));
    $("btnMergeConvex").addEventListener("click", () => mergeSelected("convex"));
    $("btnEdgeSnap").addEventListener("click", edgeSnapSelected);
    $("btnClearCandidates").addEventListener("click", clearAllCandidates);
    $("btnDeleteSel").addEventListener("click", deleteSelected);
    $("btnConfirmNext").addEventListener("click", confirmAndNext);
    $("btnMarkEmpty").addEventListener("click", markEmptyAndNext);

    // 批量弹窗
    const openBatchModalWithPreset = (presetAllAuto = false) => {
      const p = getCurrentSliderParams();
      $("batchThreshold").value = p.threshold;
      $("batchMinArea").value = p.min_area;
      $("batchSimplifyEps").value = p.simplify_eps;
      $("batchRefineMode").value = p.refine_mode;
      $("batchFwhmRatio").value = p.fwhm_ratio;
      $("batchColorFilter").value = p.color_filter;
      $("batchMode").value = presetAllAuto ? "all" : "unsegmented";
      $("batchRangeRow").classList.add("hidden");
      $("batchAutoAccept").checked = presetAllAuto;
      $("batchAutoClass").value = String(state.activeClassId);
      $("batchAutoClass").disabled = !presetAllAuto;
      $("batchSkipConfirmed").checked = true;
      openModal("modalBatch");
    };
    $("btnOpenBatch").addEventListener("click", () => openBatchModalWithPreset(false));
    $("btnQuickBatchAll").addEventListener("click", () => openBatchModalWithPreset(true));
    $("batchAutoAccept").addEventListener("change", (e) => {
      $("batchAutoClass").disabled = !e.target.checked;
    });
    $("batchMode").addEventListener("change", (e) => {
      $("batchRangeRow").classList.toggle("hidden", e.target.value !== "range");
    });
    $("btnStartBatch").addEventListener("click", async () => {
      const refineMode = $("batchRefineMode").value;
      try {
        const res = await api.batchStart({
          mode: $("batchMode").value,
          start_idx: parseInt($("batchStartIdx").value, 10) || 0,
          end_idx: parseInt($("batchEndIdx").value, 10) || null,
          batch_size: parseInt($("batchSize").value, 10) || 2,
          half: $("batchHalf").value === "true",
          overwrite_prob: $("batchOverwriteProb").checked,
          threshold: parseFloat($("batchThreshold").value) || 0.5,
          min_area: parseInt($("batchMinArea").value, 10) || 60,
          simplify_eps: parseFloat($("batchSimplifyEps").value),
          refine_mode: refineMode,
          edge_refine: refineMode !== "none",
          fwhm_ratio: parseFloat($("batchFwhmRatio").value) || 0.45,
          subpixel_scale: state.settings.subpixel_scale ?? 4,
          color_filter: $("batchColorFilter").value,
          auto_accept: $("batchAutoAccept").checked,
          auto_class_id: parseInt($("batchAutoClass").value, 10) || 0,
          skip_confirmed: $("batchSkipConfirmed").checked,
        });
        closeModal("modalBatch");
        if (res.message) toast(res.message);
        else {
          toast(`后台批量任务已启动（共 ${res.total} 张）`, "success");
          pollBatchStatus();
        }
      } catch (err) {
        toast(`启动失败: ${err.message}`, "error");
      }
    });
    $("btnBannerCancel").addEventListener("click", async () => {
      await api.batchCancel();
      toast("已请求停止批量任务");
    });

    // 类别弹窗
    $("btnOpenClasses").addEventListener("click", () => {
      $("classEditorList").innerHTML = "";
      state.classes.forEach(appendClassRow);
      openModal("modalClasses");
    });
    $("btnAddClassRow").addEventListener("click", () => {
      const n = document.querySelectorAll(".class-editor-row").length;
      appendClassRow({ id: n, name: `class_${n}`, color: "#8b5cf6" });
    });
    $("btnSaveClasses").addEventListener("click", async () => {
      const rows = Array.from(document.querySelectorAll(".class-editor-row"));
      const classes = rows.map((r, i) => ({
        id: parseInt(r.querySelector(".cls-id").value, 10) || i,
        name: r.querySelector(".cls-name").value.trim() || `class_${i}`,
        color: r.querySelector(".cls-color").value || "#10b981",
      }));
      try {
        const res = await api.updateClasses(classes);
        state.classes = res.classes;
        renderClassGrid();
        renderAll();
        closeModal("modalClasses");
        toast("类别已更新", "success");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // 导出 YOLO 弹窗
    $("btnOpenExport").addEventListener("click", () => {
      if (!state.ready) {
        toast("请先导入图片数据源", "error");
        return;
      }
      lastExportName = null;
      $("btnDownloadExportZip").classList.add("hidden");
      $("exportResult").classList.add("hidden");
      openModal("modalExport");
    });
    $("btnDownloadExportZip").addEventListener("click", () => {
      if (!lastExportName) return;
      window.location.href = api.exportYoloZipUrl(lastExportName);
    });
    $("btnRunExport").addEventListener("click", async () => {
      const btn = $("btnRunExport");
      btn.disabled = true;
      try {
        const customDir = $("exportDir").value.trim() || null;
        const res = await api.exportYolo({
          output_dir: customDir,
          val_ratio: parseFloat($("exportValRatio").value),
          seed: parseInt($("exportSeed").value, 10) || 42,
          copy_images: $("exportCopyImages").checked,
          include_unconfirmed_with_accepted: $("exportIncludePartial").checked,
        });
        const lines = [
          `导出成功！（仅导出已确认/空图，未确认已跳过 ${res.skipped_images ?? 0} 张）`,
          `输出目录: ${res.output_dir}`,
          `配置文件: ${res.data_yaml}`,
          `导出图片: ${res.total_images} (train ${res.train_images} / val ${res.val_images} / 空图 ${res.empty_images})`,
          `总实例数: ${res.total_instances}`,
          ...Object.entries(res.class_counts).map(([k, v]) => `  - ${k}: ${v}`),
        ];
        $("exportResult").textContent = lines.join("\n");
        $("exportResult").classList.remove("hidden");
        if (!customDir && res.export_name) {
          lastExportName = res.export_name;
          $("btnDownloadExportZip").classList.remove("hidden");
        }
        toast("YOLO-seg 数据集导出成功", "success");
      } catch (err) {
        toast(`导出失败: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });

    // 全局快捷键（仅在图片标注视图生效）
    window.addEventListener("keydown", (e) => {
      if (state.view !== "images" || !state.ready) return;
      const tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;

      if (e.code === "Space") {
        state.spaceDown = true;
        if (canvasCtrl) canvasCtrl.updateCursor();
        e.preventDefault();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo(); else undo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
        return;
      }

      const key = e.key.toLowerCase();
      if (key >= "1" && key <= "9") {
        const idx = parseInt(key, 10) - 1;
        if (idx < state.classes.length) {
          const cid = state.classes[idx].id;
          state.activeClassId = cid;
          renderClassGrid();
          if (state.selectedIds.size > 0) assignClassToSelected(cid);
        }
        return;
      }

      switch (key) {
        case "q": setTool("select"); break;
        case "g": setTool("pan"); break;
        case "w": setTool("quick"); break;
        case "r": setTool("roi"); break;
        case "v": setTool("vertex"); break;
        case "b": setTool("brush"); break;
        case "e": setTool("eraser"); break;
        case "p": setTool("polygon"); break;
        case "f": canvasCtrl.fitView(true); break;
        case "z": canvasCtrl.focusSelection(); break;
        case "=":
        case "+": canvasCtrl.zoomBy(1.35, state.mouseScreen, true); break;
        case "-":
        case "_": canvasCtrl.zoomBy(1 / 1.35, state.mouseScreen, true); break;
        case "0": canvasCtrl.setZoom(1.0, state.mouseScreen, true); break;
        case "h": $("btnToggleProb").click(); break;
        case "t": $("btnToggleCandidates").click(); break;
        case "i": runSegmentSingle(false, false); break;
        case "m": mergeSelected("tight"); break;
        case "c": clearAllCandidates(); break;
        case "a": navigateImage(-1); break;
        case "d": navigateImage(1); break;
        case "n": markEmptyAndNext(); break;
        case "x":
        case "delete": deleteSelected(); break;
        case "[":
          state.brushRadius = Math.max(2, state.brushRadius - 2);
          $("brushRadiusVal").textContent = String(state.brushRadius);
          canvasCtrl.draw();
          break;
        case "]":
          state.brushRadius = Math.min(60, state.brushRadius + 2);
          $("brushRadiusVal").textContent = String(state.brushRadius);
          canvasCtrl.draw();
          break;
        case "backspace":
          if (state.tool === "polygon" && state.polyDraft.length) {
            state.polyDraft.pop();
            canvasCtrl.draw();
          } else {
            deleteSelected();
          }
          break;
        case "enter":
          if (state.roiPreview) acceptRoiPreview();
          else if (state.tool === "polygon" && state.polyDraft.length >= 3) finishManualPolygon();
          else confirmAndNext();
          break;
        case "escape":
          if (state.roiPreview) clearRoiPreview();
          else if (state.polyDraft.length) { state.polyDraft = []; canvasCtrl.draw(); }
          else { state.selectedIds.clear(); renderAll(); }
          break;
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        state.spaceDown = false;
        if (canvasCtrl) canvasCtrl.updateCursor();
      }
    });
    window.addEventListener("blur", () => {
      state.spaceDown = false;
      state.panning = false;
      if (canvasCtrl) canvasCtrl.updateCursor();
    });
  }

  init();
})();
