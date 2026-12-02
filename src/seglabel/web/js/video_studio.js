/** 视频连续推理工作台模块：视频列表、实时预览、逐帧播放/拖拽、MP4 与帧下载 */
window.VideoStudio = (() => {
  function create({ api, toast, onOpenImport, onFrameExtracted }) {
    const $ = (id) => document.getElementById(id);

    const vstate = {
      videos: [],
      jobs: [],
      selectedVideoId: null,
      activeJobId: null,
      currentFrameIdx: 0,
      playing: false,
      playTimer: null,
      pollTimer: null,
      loadingFrame: false,
    };

    function getActiveJob() {
      return vstate.jobs.find((j) => j.job_id === vstate.activeJobId) || null;
    }

    async function refresh() {
      try {
        const data = await api.listVideos();
        vstate.videos = data.videos || [];
        vstate.jobs = data.jobs || [];
        if (!vstate.selectedVideoId && vstate.videos.length) {
          vstate.selectedVideoId = vstate.videos[0].id;
        }
        renderLists();
        const running = vstate.jobs.find((j) => j.status === "running");
        if (running) {
          vstate.activeJobId = running.job_id;
          pollJob(running.job_id);
        }
      } catch (err) {
        toast(`加载视频列表失败: ${err.message}`, "error");
      }
    }

    function setVideos(videos, autoSelectId = null) {
      vstate.videos = videos || [];
      if (autoSelectId) vstate.selectedVideoId = autoSelectId;
      else if (!vstate.selectedVideoId && vstate.videos.length) vstate.selectedVideoId = vstate.videos[0].id;
      renderLists();
    }

    function renderLists() {
      const vl = $("videoList");
      if (!vstate.videos.length) {
        vl.innerHTML = `<div class="empty-inline">暂未导入视频，点击右上角导入路径或上传</div>`;
      } else {
        vl.innerHTML = "";
        for (const v of vstate.videos) {
          const div = document.createElement("div");
          div.className = `video-item${v.id === vstate.selectedVideoId ? " active" : ""}`;
          div.innerHTML = `
            <div class="video-item-title" title="${v.path}">${v.name}</div>
            <div class="video-item-meta">${v.width}×${v.height} · ${v.fps}fps · ${v.frame_count}帧 (${v.duration_s}s)</div>
          `;
          div.addEventListener("click", () => {
            vstate.selectedVideoId = v.id;
            renderLists();
          });
          vl.appendChild(div);
        }
      }

      const jl = $("videoJobsList");
      if (!vstate.jobs.length) {
        jl.innerHTML = `<div class="empty-inline">暂无推理任务</div>`;
      } else {
        jl.innerHTML = "";
        for (const j of vstate.jobs) {
          const div = document.createElement("div");
          div.className = `job-item${j.job_id === vstate.activeJobId ? " active" : ""}`;
          const statusMap = { running: "推理中", completed: "已完成", cancelled: "已停止", failed: "失败" };
          div.innerHTML = `
            <div class="job-item-title">${j.video_name}</div>
            <div class="job-item-meta">${statusMap[j.status] || j.status} · ${j.processed_frames}帧 · ${j.speed_fps}fps · 均${j.avg_instances}实例</div>
          `;
          div.addEventListener("click", () => selectJob(j.job_id));
          jl.appendChild(div);
        }
      }
    }

    function selectJob(jobId) {
      stopPlay();
      vstate.activeJobId = jobId;
      vstate.currentFrameIdx = 0;
      renderLists();
      const job = getActiveJob();
      if (!job) return;
      updateStageForJob(job);
      if (job.status === "running") {
        pollJob(jobId);
      } else if (job.processed_frames > 0) {
        showFrame(0);
      }
    }

    function updateStageForJob(job) {
      $("vidStageTitle").textContent = `${job.video_name}（${job.params.refine_mode.toUpperCase()} · FWHM ${job.params.fwhm_ratio}）`;
      $("vidStageMeta").textContent =
        `状态：${job.status} · 已处理 ${job.processed_frames} 帧 · 速度 ${job.speed_fps} 帧/秒 · 平均 ${job.avg_instances} 实例/帧`;

      const isRunning = job.status === "running";
      $("btnStartVideoJob").disabled = isRunning;
      $("btnCancelVideoJob").classList.toggle("hidden", !isRunning);
      $("vidProgressWrap").classList.toggle("hidden", !isRunning);

      if (isRunning) {
        const pct = job.total_frames > 0 ? Math.min(100, Math.round((job.processed_frames / job.total_frames) * 100)) : 0;
        $("vidProgressText").textContent = `连续推理中：${job.processed_frames} / ${job.total_frames || "?"} 帧 (${job.speed_fps} fps)`;
        $("vidProgressPct").textContent = `${pct}%`;
        $("vidProgressFill").style.width = `${pct}%`;
      }

      const playable = !isRunning && job.processed_frames > 0;
      $("btnDownloadVideo").disabled = !playable;
      $("btnDownloadVideoFrame").disabled = !playable;
      $("btnExtractFrame").disabled = !playable;
      $("btnVidPlay").disabled = !playable;
      $("btnVidStepPrev").disabled = !playable;
      $("btnVidStepNext").disabled = !playable;
      $("vidScrubber").disabled = !playable;

      if (playable) {
        $("vidScrubber").max = String(Math.max(0, job.processed_frames - 1));
        $("vidScrubber").value = String(vstate.currentFrameIdx);
        $("vidFrameCounter").textContent = `${vstate.currentFrameIdx + 1} / ${job.processed_frames}`;
      }
    }

    async function showFrame(idx) {
      const job = getActiveJob();
      if (!job || job.processed_frames <= 0) return;
      const clamped = Math.max(0, Math.min(idx, job.processed_frames - 1));
      vstate.currentFrameIdx = clamped;
      $("vidScrubber").value = String(clamped);
      $("vidFrameCounter").textContent = `${clamped + 1} / ${job.processed_frames}`;

      const img = $("videoPreviewImg");
      img.src = api.videoFrameUrl(job.job_id, job.status === "running" ? null : clamped);
      img.classList.remove("hidden");
      $("videoPlaceholder").classList.add("hidden");
    }

    function stopPlay() {
      vstate.playing = false;
      if (vstate.playTimer) {
        clearTimeout(vstate.playTimer);
        vstate.playTimer = null;
      }
      $("btnVidPlay").textContent = "播放";
    }

    function stepPlayback() {
      if (!vstate.playing) return;
      const job = getActiveJob();
      if (!job || job.status === "running" || job.processed_frames <= 1) {
        stopPlay();
        return;
      }
      const next = (vstate.currentFrameIdx + 1) % job.processed_frames;
      const img = $("videoPreviewImg");
      const interval = Math.max(40, Math.round(1000 / Math.min(job.output_fps || 20, 24)));
      const started = performance.now();
      img.onload = () => {
        img.onload = null;
        if (!vstate.playing) return;
        const delay = Math.max(15, interval - (performance.now() - started));
        vstate.playTimer = setTimeout(stepPlayback, delay);
      };
      showFrame(next);
    }

    function togglePlay() {
      if (vstate.playing) {
        stopPlay();
      } else {
        vstate.playing = true;
        $("btnVidPlay").textContent = "暂停";
        stepPlayback();
      }
    }

    async function startJob() {
      if (!vstate.selectedVideoId) {
        toast("请先导入并选中一个视频", "error");
        return;
      }
      const maxF = $("vidMaxFrames").value.trim();
      const payload = {
        video_id: vstate.selectedVideoId,
        batch_size: 4,
        half: $("vidHalf").value === "true",
        stride: parseInt($("vidStride").value, 10) || 1,
        start_frame: parseInt($("vidStartFrame").value, 10) || 0,
        max_frames: maxF ? parseInt(maxF, 10) : null,
        threshold: 0.5,
        min_area: 60,
        simplify_eps: 0.25,
        refine_mode: $("vidRefineMode").value,
        fwhm_ratio: parseFloat($("vidFwhmRatio").value) || 0.45,
        color_filter: $("vidColorFilter").value,
        contour_width: 2,
        fill_alpha: 0.2,
      };
      try {
        stopPlay();
        const job = await api.startVideoJob(payload);
        vstate.jobs.unshift(job);
        vstate.activeJobId = job.job_id;
        vstate.currentFrameIdx = 0;
        renderLists();
        updateStageForJob(job);
        toast("视频连续推理已启动", "success");
        pollJob(job.job_id);
      } catch (err) {
        toast(`启动失败: ${err.message}`, "error");
      }
    }

    async function pollJob(jobId) {
      if (vstate.pollTimer) clearTimeout(vstate.pollTimer);
      try {
        const job = await api.getVideoJob(jobId);
        const idx = vstate.jobs.findIndex((x) => x.job_id === jobId);
        if (idx >= 0) vstate.jobs[idx] = job;
        else vstate.jobs.unshift(job);
        renderLists();
        if (vstate.activeJobId === jobId) {
          updateStageForJob(job);
          if (job.processed_frames > 0) {
            if (job.status === "running") {
              const img = $("videoPreviewImg");
              img.src = api.videoFrameUrl(jobId, null);
              img.classList.remove("hidden");
              $("videoPlaceholder").classList.add("hidden");
            } else {
              showFrame(0);
            }
          }
        }
        if (job.status === "running") {
          vstate.pollTimer = setTimeout(() => pollJob(jobId), 700);
        } else if (job.status === "completed") {
          toast(`视频推理完成：共 ${job.processed_frames} 帧，可播放或下载 MP4`, "success");
        } else if (job.status === "failed") {
          toast(`视频推理出错: ${job.error}`, "error");
        }
      } catch (_) {}
    }

    // 绑定事件
    $("vidFwhmRatio").addEventListener("input", (e) => {
      $("vidFwhmVal").textContent = Number(e.target.value).toFixed(2);
    });
    $("btnVideoImport").addEventListener("click", () => onOpenImport("path"));
    $("btnStartVideoJob").addEventListener("click", startJob);
    $("btnCancelVideoJob").addEventListener("click", async () => {
      if (!vstate.activeJobId) return;
      await api.cancelVideoJob(vstate.activeJobId);
      toast("已请求停止视频推理");
    });
    $("btnVidPlay").addEventListener("click", togglePlay);
    $("btnVidStepPrev").addEventListener("click", () => { stopPlay(); showFrame(vstate.currentFrameIdx - 1); });
    $("btnVidStepNext").addEventListener("click", () => { stopPlay(); showFrame(vstate.currentFrameIdx + 1); });
    $("vidScrubber").addEventListener("input", (e) => { stopPlay(); showFrame(parseInt(e.target.value, 10)); });

    $("btnDownloadVideo").addEventListener("click", () => {
      if (!vstate.activeJobId) return;
      window.location.href = api.videoDownloadUrl(vstate.activeJobId);
    });
    $("btnDownloadVideoFrame").addEventListener("click", () => {
      if (!vstate.activeJobId) return;
      const a = document.createElement("a");
      a.href = api.videoFrameUrl(vstate.activeJobId, vstate.currentFrameIdx);
      a.download = `frame_${vstate.currentFrameIdx}.jpg`;
      a.click();
    });
    $("btnExtractFrame").addEventListener("click", async () => {
      if (!vstate.activeJobId) return;
      try {
        const res = await api.extractVideoFrame(vstate.activeJobId, vstate.currentFrameIdx);
        toast("已提取该原帧至图片标注工作区", "success");
        onFrameExtracted(res.project);
      } catch (err) {
        toast(`抽帧失败: ${err.message}`, "error");
      }
    });

    return { refresh, setVideos, stopPlay };
  }

  return { create };
})();
