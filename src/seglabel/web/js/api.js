/** 统一 HTTP API 客户端（/api/v1，自动携带多用户隔离标识 X-User-Id / user_id） */
window.SegAPI = (() => {
  const BASE = "/api/v1";
  const STORAGE_KEY = "seglabel_user_id";

  function sanitizeUserId(raw) {
    const cleaned = String(raw || "").trim().replace(/[^a-zA-Z0-9_\-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "").slice(0, 32);
    return cleaned || "";
  }

  function ensureUserId() {
    let uid = sanitizeUserId(localStorage.getItem(STORAGE_KEY));
    if (!uid) {
      const rand = Math.random().toString(16).slice(2, 8);
      uid = `user_${rand}`;
      localStorage.setItem(STORAGE_KEY, uid);
    }
    return uid;
  }

  function getUserId() {
    return ensureUserId();
  }

  function setUserId(raw) {
    const clean = sanitizeUserId(raw);
    if (!clean) throw new Error("用户标识仅支持字母、数字、下划线或连字符");
    localStorage.setItem(STORAGE_KEY, clean);
    return clean;
  }

  function withUserQuery(url) {
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}user_id=${encodeURIComponent(getUserId())}`;
  }

  async function request(path, opts = {}) {
    const isForm = opts.body instanceof FormData;
    const baseHeaders = { "X-User-Id": getUserId() };
    const headers = isForm
      ? { ...baseHeaders, ...(opts.headers || {}) }
      : { ...baseHeaders, "Content-Type": "application/json", ...(opts.headers || {}) };
    const res = await fetch(`${BASE}${path}`, { ...opts, headers });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  return {
    BASE,
    getUserId,
    setUserId,
    listUsers: () => request("/users"),
    cleanupEmptyUsers: () => request("/users/cleanup", { method: "POST" }),
    renameUser: (newUserId) =>
      request("/users/rename", { method: "POST", body: JSON.stringify({ new_user_id: newUserId }) }),
    getProject: () => request("/project"),
    importPath: (path, hint = null) =>
      request(`/sources/import-path${hint ? `?hint=${encodeURIComponent(hint)}` : ""}`, {
        method: "POST",
        body: JSON.stringify({ path }),
      }),
    uploadImages: (fileList) => {
      const fd = new FormData();
      for (const f of fileList) fd.append("files", f);
      return request("/sources/upload-images", { method: "POST", body: fd });
    },
    uploadVideo: (file) => {
      const fd = new FormData();
      fd.append("file", file);
      return request("/sources/upload-video", { method: "POST", body: fd });
    },

    listImages: (offset, limit, status, query) => {
      const qs = new URLSearchParams({ offset: String(offset), limit: String(limit), status, query });
      return request(`/images?${qs.toString()}`);
    },
    imageFileUrl: (name) => withUserQuery(`${BASE}/images/file?name=${encodeURIComponent(name)}`),
    probOverlayUrl: (name) => withUserQuery(`${BASE}/images/prob-overlay?name=${encodeURIComponent(name)}&t=${Date.now()}`),
    visualizeImageUrl: (name, showCandidates = true) =>
      withUserQuery(`${BASE}/images/visualize?name=${encodeURIComponent(name)}&show_candidates=${showCandidates}`),

    getAnnotation: (name) => request(`/annotations?name=${encodeURIComponent(name)}`),
    saveAnnotation: (payload) => request("/annotations", { method: "PUT", body: JSON.stringify(payload) }),
    updateClasses: (classes) => request("/project/classes", { method: "PUT", body: JSON.stringify({ classes }) }),
    updateSettings: (settings) => request("/project/settings", { method: "PUT", body: JSON.stringify(settings) }),
    exportYolo: (payload) => request("/export/yolo", { method: "POST", body: JSON.stringify(payload) }),
    exportYoloZipUrl: (exportName) => withUserQuery(`${BASE}/export/yolo/download?name=${encodeURIComponent(exportName)}`),

    segmentSingle: (payload) => request("/segment/single", { method: "POST", body: JSON.stringify(payload) }),
    rethreshold: (payload) => request("/segment/rethreshold", { method: "POST", body: JSON.stringify(payload) }),
    batchStart: (payload) => request("/segment/batch/start", { method: "POST", body: JSON.stringify(payload) }),
    batchStatus: () => request("/segment/batch/status"),
    batchCancel: () => request("/segment/batch/cancel", { method: "POST" }),

    opMerge: (payload) => request("/ops/merge", { method: "POST", body: JSON.stringify(payload) }),
    opBrush: (payload) => request("/ops/brush", { method: "POST", body: JSON.stringify(payload) }),
    opEdgeSnap: (payload) => request("/ops/edge-snap", { method: "POST", body: JSON.stringify(payload) }),
    opSimplify: (payload) => request("/ops/simplify", { method: "POST", body: JSON.stringify(payload) }),
    opRoiInfer: (payload) => request("/ops/roi-infer", { method: "POST", body: JSON.stringify(payload) }),
    opRoiRethreshold: (payload) => request("/ops/roi-rethreshold", { method: "POST", body: JSON.stringify(payload) }),

    listVideos: () => request("/videos"),
    startVideoJob: (payload) => request("/videos/jobs", { method: "POST", body: JSON.stringify(payload) }),
    getVideoJob: (jobId) => request(`/videos/jobs/${encodeURIComponent(jobId)}`),
    cancelVideoJob: (jobId) => request(`/videos/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
    videoFrameUrl: (jobId, index = null) =>
      withUserQuery(`${BASE}/videos/jobs/${encodeURIComponent(jobId)}/frame${index != null ? `?index=${index}&t=${Date.now()}` : `?t=${Date.now()}`}`),
    videoDownloadUrl: (jobId) => withUserQuery(`${BASE}/videos/jobs/${encodeURIComponent(jobId)}/download`),
    extractVideoFrame: (jobId, frameIndex) =>
      request(`/videos/jobs/${encodeURIComponent(jobId)}/extract-frame`, {
        method: "POST",
        body: JSON.stringify({ frame_index: frameIndex }),
      }),
  };
})();
