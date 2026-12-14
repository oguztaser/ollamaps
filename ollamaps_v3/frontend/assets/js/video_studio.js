(() => {
  const VidState = {
    mode: "text-to-video",
    modelId: "",
    originalPrompt: "",
    enhancedPrompt: "",
    useEnhancement: true,
    enhancerModel: "",
    refImagePath: "",
    refVideoPath: "",
    latestOutput: null,
    capabilities: null,
  };

  function prefill(promptText, originalText, modelId) {
    VidState.enhancedPrompt = promptText || "";
    VidState.originalPrompt = originalText || promptText || "";
    if (modelId) VidState.modelId = modelId;
  }

  async function render() {
    const canvas = document.getElementById("main-canvas");
    canvas.dataset.tabReady = "";
    canvas.innerHTML = `
      <header class="page-header bordered"><h1 class="page-title">Video Studio</h1></header>
      <div class="page-body"><div class="centered-col wide"><div class="muted-hint">Loading Video Studio...</div></div></div>
    `;
    const [modelsRes, recRes, histRes, sysRes] = await Promise.all([
      API.call("list_models", "all", ""),
      API.call("get_video_recommended_models"),
      API.call("get_video_history"),
      API.call("get_system_overview", false),
    ]);
    if (AppState.activeTab !== "video") return;

    const allModels = modelsRes.models || [];
    const localVideoModels = allModels.filter((m) => m.category === "video");
    const ollamaModels = allModels.filter((m) => (m.category === "ollama" || m.category === "hf_gguf") && m.status === "useful");
    const recModels = recRes.models || [];
    const cfg = sysRes.settings?.video || {};

    const candidateIds = [...new Set([
      ...localVideoModels.map((m) => m.id),
      ...recModels.map((m) => m.repo_id),
    ])];

    if (!VidState.modelId) {
      VidState.modelId = localVideoModels[0]?.id || cfg.default_model || candidateIds[0] || "";
    }
    if (!VidState.enhancerModel && ollamaModels.length) {
      VidState.enhancerModel = ollamaModels[0].id;
    }

    const modelOptions = candidateIds
      .map((id) => {
        const downloaded = localVideoModels.some((m) => m.id === id);
        return `<option value="${UI.escapeHtml(id)}" ${id === VidState.modelId ? "selected" : ""}>${UI.escapeHtml(id)}${downloaded ? " (Local)" : " (Not downloaded)"}</option>`;
      })
      .join("");

    const enhancerOptions = ollamaModels.length
      ? ollamaModels
          .map((m) => `<option value="${UI.escapeHtml(m.id)}" ${m.id === VidState.enhancerModel ? "selected" : ""}>${UI.escapeHtml(m.id)}</option>`)
          .join("")
      : `<option value="">No active Ollama LLM</option>`;

    const localBadge = localVideoModels.some((m) => m.id === VidState.modelId)
      ? `<span class="badge success">Downloaded Locally</span>`
      : `<span class="badge warning">Not Downloaded</span>`;

    canvas.innerHTML = `
      <header class="page-header bordered">
        <div style="display:flex;align-items:center;gap:12px;">
          <h1 class="page-title">Video Studio</h1>
          ${localBadge}
        </div>
        <button id="vid-hub-btn" class="btn btn-sm">${UI.iconSvg("search", 13)} Browse HF Video Models</button>
      </header>
      <div class="page-body">
        <div class="centered-col wide">
          <div class="studio-grid">
            <div style="display:flex;flex-direction:column;gap:14px;">
              <div class="card" style="display:flex;flex-direction:column;gap:12px;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
                  <div class="segmented" id="vid-mode-seg">
                    <button class="segmented-btn ${VidState.mode === "text-to-video" ? "active" : ""}" data-vid-mode="text-to-video">Text-to-Video</button>
                    <button class="segmented-btn ${VidState.mode === "image-to-video" ? "active" : ""}" data-vid-mode="image-to-video">Image-to-Video</button>
                    <button class="segmented-btn ${VidState.mode === "video-to-video" ? "active" : ""}" data-vid-mode="video-to-video">Video-to-Video</button>
                  </div>
                  <select id="vid-model-select" class="select" style="width:280px;">${modelOptions}</select>
                </div>

                <div id="vid-cap-banner" class="alert">
                  ${UI.iconSvg("cpu", 15)}
                  <span>Inspecting pipeline compatibility and VRAM/RAM requirements...</span>
                </div>

                <div>
                  <label class="field-label">Video Prompt</label>
                  <textarea id="vid-prompt-input" class="textarea" placeholder="Describe subject motion, scene, camera movement, and lighting...">${UI.escapeHtml(VidState.enhancedPrompt || VidState.originalPrompt)}</textarea>
                </div>

                <div class="card" style="background:var(--bg-sidebar);padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <div style="display:flex;align-items:center;gap:8px;">
                      ${UI.iconSvg("sparkles", 14)}
                      <span style="font-size:12.5px;font-weight:600;">LLM Prompt Enhancement</span>
                      <label class="switch">
                        <input id="vid-enh-toggle" type="checkbox" ${VidState.useEnhancement ? "checked" : ""} />
                        <span class="switch-slider"></span>
                      </label>
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                      <select id="vid-enh-model" class="select" style="width:165px;height:30px;padding:0 8px;font-size:12px;">${enhancerOptions}</select>
                      <button id="vid-enhance-btn" class="btn btn-sm">${UI.iconSvg("sparkles", 12)} Enhance</button>
                      <button id="vid-restore-btn" class="btn btn-sm">${UI.iconSvg("rotate-ccw", 12)} Original</button>
                      <button id="vid-copy-btn" class="btn btn-sm">${UI.iconSvg("copy", 12)} Copy</button>
                    </div>
                  </div>
                </div>

                <div id="vid-neg-wrap">
                  <label class="field-label">Negative Prompt</label>
                  <input id="vid-neg-input" class="input" placeholder="Optional artifacts to suppress..." />
                </div>

                <div id="vid-ref-image-panel" style="display:none;flex-direction:column;gap:6px;">
                  <label class="field-label">Reference Image (Image-to-Video Conditioning)</label>
                  <div class="path-row">
                    <button id="vid-ref-img-btn" class="btn btn-sm">${UI.iconSvg("image", 13)} Choose Image</button>
                    <button id="vid-ref-img-clear" class="btn btn-sm" ${VidState.refImagePath ? "" : "style='display:none;'"}>Clear</button>
                    <span id="vid-ref-img-name" class="muted-hint">${UI.escapeHtml(VidState.refImagePath || "No reference image selected")}</span>
                  </div>
                </div>

                <div id="vid-ref-video-panel" style="display:none;flex-direction:column;gap:6px;">
                  <label class="field-label">Reference Video (Video-to-Video Conditioning)</label>
                  <div class="path-row">
                    <button id="vid-ref-vid-btn" class="btn btn-sm">${UI.iconSvg("video", 13)} Choose Video</button>
                    <button id="vid-ref-vid-clear" class="btn btn-sm" ${VidState.refVideoPath ? "" : "style='display:none;'"}>Clear</button>
                    <span id="vid-ref-vid-name" class="muted-hint">${UI.escapeHtml(VidState.refVideoPath || "No reference video selected")}</span>
                  </div>
                </div>

                <div id="vid-progress-wrap" style="display:none;flex-direction:column;gap:6px;">
                  <div id="vid-progress-msg" class="muted-hint">Initializing video pipeline...</div>
                  <div class="progress-track"><div id="vid-progress-bar" class="progress-fill" style="width:0%;"></div></div>
                </div>

                <div style="display:flex;justify-content:flex-end;gap:8px;">
                  <button id="vid-cancel-btn" class="btn" style="display:none;">Cancel</button>
                  <button id="vid-download-shortcut" class="btn" style="${localVideoModels.some((m) => m.id === VidState.modelId) ? "display:none;" : ""}">${UI.iconSvg("download", 14)} Inspect & Download Model</button>
                  <button id="vid-generate-btn" class="btn btn-primary" ${localVideoModels.some((m) => m.id === VidState.modelId) ? "" : "disabled"}>${UI.iconSvg("video", 14)} Generate Video</button>
                </div>
              </div>

              <div class="studio-preview-box">
                ${
                  VidState.latestOutput
                    ? `<video src="${UI.escapeHtml(VidState.latestOutput.media_url)}" controls loop autoplay muted></video>
                       <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                         <span class="muted-hint">${VidState.latestOutput.width}x${VidState.latestOutput.height} | ${VidState.latestOutput.num_frames} frames @ ${VidState.latestOutput.fps} fps | ${UI.escapeHtml(VidState.latestOutput.offload_mode || "")}</span>
                         <button id="vid-save-btn" class="btn btn-sm">${UI.iconSvg("download", 13)} Save Video</button>
                       </div>`
                    : `<div class="muted-hint">Generated video preview will appear here</div>`
                }
              </div>

              <div>
                <div class="apps-section-label">Investigated Video Models (6 GB VRAM / 24 GB RAM Compatibility)</div>
                <div style="display:flex;flex-direction:column;gap:8px;">
                  ${recModels
                    .map(
                      (r) => `
                    <div class="card" style="padding:10px 12px;display:flex;justify-content:space-between;align-items:center;gap:10px;">
                      <div>
                        <div style="font-weight:600;font-size:13px;">${UI.escapeHtml(r.name)} <span class="mono muted-hint">(${UI.escapeHtml(r.repo_id)})</span></div>
                        <div class="muted-hint">Pipeline: ${UI.escapeHtml(r.pipeline_class)} | ${UI.escapeHtml(r.notes)}</div>
                      </div>
                      <button class="btn btn-sm" data-select-rec="${UI.escapeHtml(r.repo_id)}">Select</button>
                    </div>`
                    )
                    .join("")}
                </div>
              </div>

              <div>
                <div class="apps-section-label">Video Generation History</div>
                <div class="history-thumbs">
                  ${
                    (histRes.history || []).length
                      ? (histRes.history || [])
                          .slice(0, 8)
                          .map(
                            (h) => `
                          <div class="history-thumb-card" data-vid-hist="${UI.escapeHtml(h.path)}" data-media-url="${UI.escapeHtml(h.media_url)}">
                            <video src="${UI.escapeHtml(h.media_url)}" muted></video>
                            <div class="history-thumb-meta">${UI.escapeHtml(h.prompt)}</div>
                          </div>`
                          )
                          .join("")
                      : `<div class="muted-hint">No generated videos yet.</div>`
                  }
                </div>
              </div>
            </div>

            <div class="card" style="display:flex;flex-direction:column;gap:12px;">
              <div style="font-weight:600;font-size:13.5px;">Video Parameters</div>
              <div class="param-grid">
                <div>
                  <label class="field-label">Resolution</label>
                  <select id="vid-res" class="select">
                    <option value="480x272" ${cfg.resolution === "480x272" ? "selected" : ""}>480 x 272 (6GB Safe)</option>
                    <option value="512x320">512 x 320</option>
                    <option value="640x368">640 x 368</option>
                    <option value="832x480">832 x 480 (High VRAM)</option>
                  </select>
                </div>
                <div id="vid-fps-wrap">
                  <label class="field-label">FPS</label>
                  <input id="vid-fps" type="number" class="input" min="4" max="60" value="${cfg.fps ?? 16}" />
                </div>
                <div>
                  <label class="field-label">Duration (sec)</label>
                  <input id="vid-duration" type="number" class="input" min="0.5" max="10" step="0.5" value="${cfg.duration_sec ?? 1.5}" />
                </div>
                <div>
                  <label class="field-label">Frame Count</label>
                  <input id="vid-frames" type="number" class="input" min="5" max="161" value="${cfg.num_frames ?? 25}" />
                </div>
                <div>
                  <label class="field-label">Inference Steps</label>
                  <input id="vid-steps" type="number" class="input" min="1" max="80" value="${cfg.steps ?? 15}" />
                </div>
                <div>
                  <label class="field-label">Seed (-1 random)</label>
                  <input id="vid-seed" type="number" class="input" value="${cfg.seed ?? -1}" />
                </div>
              </div>
              <div>
                <label class="field-label">Precision</label>
                <select id="vid-precision" class="select">
                  <option value="fp16" ${cfg.precision === "fp16" ? "selected" : ""}>FP16</option>
                  <option value="bf16" ${cfg.precision === "bf16" ? "selected" : ""}>BF16</option>
                  <option value="fp32" ${cfg.precision === "fp32" ? "selected" : ""}>FP32</option>
                </select>
              </div>
              <div>
                <label class="field-label">CPU Offloading</label>
                <select id="vid-offload" class="select">
                  <option value="sequential" ${cfg.cpu_offload === "sequential" ? "selected" : ""}>Sequential CPU Offload (6GB VRAM Safe)</option>
                  <option value="model" ${cfg.cpu_offload === "model" ? "selected" : ""}>Model CPU Offload</option>
                  <option value="none" ${cfg.cpu_offload === "none" ? "selected" : ""}>None (Full GPU)</option>
                </select>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:13px;">VAE Tiling & Slicing</span>
                <label class="switch"><input id="vid-vae-tiling" type="checkbox" ${cfg.vae_tiling !== false ? "checked" : ""} /><span class="switch-slider"></span></label>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    bindEvents();
    await refreshVideoCapabilities();
    canvas.dataset.tabReady = "video";
  }

  async function refreshVideoCapabilities() {
    const banner = document.getElementById("vid-cap-banner");
    if (!banner || !VidState.modelId) return;
    const res = await API.call("get_video_capabilities", VidState.modelId);
    if (!res.ok) return;
    const caps = res.capabilities;
    VidState.capabilities = caps;
    const hw = caps.hardware || {};
    const refs = caps.references || {};
    const params = caps.supported_parameters || {};

    const modes = caps.supported_modes || ["text-to-video"];
    document.querySelectorAll("[data-vid-mode]").forEach((btn) => {
      const m = btn.getAttribute("data-vid-mode");
      const supported = modes.includes(m) || (m === "image-to-video" && refs.image_reference) || (m === "video-to-video" && refs.video_reference);
      btn.disabled = !supported;
    });
    if (!modes.includes(VidState.mode) && VidState.mode !== "image-to-video" && VidState.mode !== "video-to-video") {
      VidState.mode = modes[0] || "text-to-video";
    }

    document.getElementById("vid-ref-image-panel").style.display =
      refs.image_reference && VidState.mode === "image-to-video" ? "flex" : "none";
    document.getElementById("vid-ref-video-panel").style.display =
      refs.video_reference && VidState.mode === "video-to-video" ? "flex" : "none";
    document.getElementById("vid-fps-wrap").style.display = params.frame_rate === false ? "none" : "block";

    const alertCls = hw.compatibility_tier === "high_risk" ? "danger" : hw.compatibility_tier === "gpu_native" ? "" : "warning";
    banner.className = `alert ${alertCls}`;
    banner.innerHTML = `${UI.iconSvg("cpu", 15)}<span>Pipeline: <code>${UI.escapeHtml(caps.pipeline_class)}</code> | ${UI.escapeHtml(hw.note || "")} (Estimated VRAM: ~${hw.estimated_vram_gb || "?"} GB)</span>`;
  }

  function bindEvents() {
    document.querySelectorAll("[data-vid-mode]").forEach((btn) => {
      btn.onclick = () => {
        VidState.mode = btn.getAttribute("data-vid-mode");
        document.querySelectorAll("[data-vid-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        refreshVideoCapabilities();
      };
    });

    document.getElementById("vid-model-select").onchange = (e) => {
      VidState.modelId = e.target.value;
      render();
    };

    document.querySelectorAll("[data-select-rec]").forEach((btn) => {
      btn.onclick = () => {
        VidState.modelId = btn.getAttribute("data-select-rec");
        render();
      };
    });

    document.getElementById("vid-hub-btn").onclick = () =>
      ModelHub.openHubModal("text-to-video", (newId) => {
        VidState.modelId = newId;
        render();
      });

    const dlBtn = document.getElementById("vid-download-shortcut");
    if (dlBtn) {
      dlBtn.onclick = () =>
        ModelHub.openHubModal("text-to-video", (newId) => {
          VidState.modelId = newId;
          render();
        });
    }

    const fpsEl = document.getElementById("vid-fps");
    const durEl = document.getElementById("vid-duration");
    const frmEl = document.getElementById("vid-frames");
    const syncFrames = () => {
      frmEl.value = Math.max(5, Math.round(Number(fpsEl.value || 16) * Number(durEl.value || 1.5)) + 1);
    };
    fpsEl.onchange = syncFrames;
    durEl.onchange = syncFrames;

    document.getElementById("vid-enh-toggle").onchange = (e) => {
      VidState.useEnhancement = e.target.checked;
    };
    document.getElementById("vid-enh-model").onchange = (e) => {
      VidState.enhancerModel = e.target.value;
    };
    document.getElementById("vid-enhance-btn").onclick = async () => {
      const promptEl = document.getElementById("vid-prompt-input");
      const raw = promptEl.value.trim();
      if (!raw || !VidState.enhancerModel) return UI.showToast("Enter prompt and select Ollama LLM", true);
      VidState.originalPrompt = raw;
      const res = await API.call("enhance_prompt", raw, VidState.enhancerModel, "video", []);
      if (res.ok) {
        VidState.enhancedPrompt = res.enhanced_prompt;
        promptEl.value = res.enhanced_prompt;
      } else {
        UI.showToast(res.error, true);
      }
    };
    document.getElementById("vid-restore-btn").onclick = () => {
      if (VidState.originalPrompt) document.getElementById("vid-prompt-input").value = VidState.originalPrompt;
    };
    document.getElementById("vid-copy-btn").onclick = () => UI.copyText(document.getElementById("vid-prompt-input").value);

    document.getElementById("vid-ref-img-btn").onclick = async () => {
      const r = await API.call("browse_file", "image");
      if (r.ok) {
        VidState.refImagePath = r.path;
        document.getElementById("vid-ref-img-name").textContent = r.name;
        document.getElementById("vid-ref-img-clear").style.display = "inline-flex";
      }
    };
    document.getElementById("vid-ref-img-clear").onclick = () => {
      VidState.refImagePath = "";
      document.getElementById("vid-ref-img-name").textContent = "No reference image selected";
      document.getElementById("vid-ref-img-clear").style.display = "none";
    };

    document.getElementById("vid-ref-vid-btn").onclick = async () => {
      const r = await API.call("browse_file", "video");
      if (r.ok) {
        VidState.refVideoPath = r.path;
        document.getElementById("vid-ref-vid-name").textContent = r.name;
        document.getElementById("vid-ref-vid-clear").style.display = "inline-flex";
      }
    };
    document.getElementById("vid-ref-vid-clear").onclick = () => {
      VidState.refVideoPath = "";
      document.getElementById("vid-ref-vid-name").textContent = "No reference video selected";
      document.getElementById("vid-ref-vid-clear").style.display = "none";
    };

    const saveBtn = document.getElementById("vid-save-btn");
    if (saveBtn && VidState.latestOutput) {
      saveBtn.onclick = () => API.call("save_output_copy", VidState.latestOutput.path, "video");
    }

    document.getElementById("vid-generate-btn").onclick = async () => {
      const prompt = document.getElementById("vid-prompt-input").value.trim();
      if (!prompt) return UI.showToast("Prompt cannot be empty", true);
      const genBtn = document.getElementById("vid-generate-btn");
      const cancelBtn = document.getElementById("vid-cancel-btn");
      const progWrap = document.getElementById("vid-progress-wrap");
      const progMsg = document.getElementById("vid-progress-msg");
      const progBar = document.getElementById("vid-progress-bar");

      genBtn.disabled = true;
      cancelBtn.style.display = "inline-flex";
      progWrap.style.display = "flex";
      progMsg.textContent = "Loading video model...";
      progBar.style.width = "5%";

      const start = await API.call("generate_video", {
        prompt,
        model_id: VidState.modelId,
        mode: VidState.mode,
        negative_prompt: document.getElementById("vid-neg-input").value,
        resolution: document.getElementById("vid-res").value,
        fps: Number(document.getElementById("vid-fps").value),
        duration_sec: Number(document.getElementById("vid-duration").value),
        num_frames: Number(document.getElementById("vid-frames").value),
        steps: Number(document.getElementById("vid-steps").value),
        seed: Number(document.getElementById("vid-seed").value),
        precision: document.getElementById("vid-precision").value,
        cpu_offload: document.getElementById("vid-offload").value,
        vae_tiling: document.getElementById("vid-vae-tiling").checked,
        reference_image_path: VidState.mode === "image-to-video" ? VidState.refImagePath : "",
        reference_video_path: VidState.mode === "video-to-video" ? VidState.refVideoPath : "",
      });
      if (!start.ok) {
        genBtn.disabled = false;
        cancelBtn.style.display = "none";
        progWrap.style.display = "none";
        return UI.showToast(start.error, true);
      }

      cancelBtn.onclick = () => API.call("cancel_job", start.job_id);
      const job = await API.pollJob(start.job_id, (j) => {
        progMsg.textContent = j.message || j.status;
        progBar.style.width = `${j.progress || 10}%`;
      });
      genBtn.disabled = false;
      cancelBtn.style.display = "none";
      if (job.status === "completed" && job.result?.output) {
        VidState.latestOutput = job.result.output;
        UI.showToast("Video generated successfully");
        Nav.refreshOverview();
        render();
      } else {
        progWrap.style.display = "none";
        UI.showToast(job.error || "Video generation stopped", true);
      }
    };

    document.querySelectorAll("[data-vid-hist]").forEach((card) => {
      card.onclick = () => {
        VidState.latestOutput = {
          path: card.getAttribute("data-vid-hist"),
          media_url: card.getAttribute("data-media-url"),
          width: "",
          height: "",
          fps: "",
          num_frames: "",
          offload_mode: "",
        };
        render();
      };
    });
  }

  window.VideoStudioView = { render, prefill };
})();
