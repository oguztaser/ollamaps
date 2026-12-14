(() => {
  const ImgState = {
    mode: "text-to-image",
    modelId: "stabilityai/sdxl-turbo",
    capabilities: null,
    originalPrompt: "",
    enhancedPrompt: "",
    useEnhancement: true,
    enhancerModel: "",
    refImagePath: "",
    refImageDataUrl: "",
    activeJobId: null,
    latestOutput: null,
  };

  async function renderInto(containerEl) {
    const [modelsRes, histRes, settingsRes] = await Promise.all([
      API.call("list_models", "all", ""),
      API.call("get_image_history"),
      API.call("get_settings"),
    ]);
    if (!document.body.contains(containerEl) || AppState.activeTab !== "chat" || AppState.chatSubView !== "image") {
      return;
    }

    const allModels = modelsRes.models || [];
    const imageModels = allModels.filter((m) => m.category === "image");
    const ollamaModels = allModels.filter((m) => (m.category === "ollama" || m.category === "hf_gguf") && m.status === "useful");
    const cfg = settingsRes.settings?.image || {};

    if (!ImgState.modelId) {
      ImgState.modelId = cfg.default_model || imageModels[0]?.id || "stabilityai/sdxl-turbo";
    }
    if (!ImgState.enhancerModel && ollamaModels.length) {
      ImgState.enhancerModel = ollamaModels[0].id;
    }

    const modelOptions = [...new Set([ImgState.modelId, ...imageModels.map((m) => m.id), "stabilityai/sdxl-turbo"])]
      .filter(Boolean)
      .map((id) => `<option value="${UI.escapeHtml(id)}" ${id === ImgState.modelId ? "selected" : ""}>${UI.escapeHtml(id)}</option>`)
      .join("");

    const enhancerOptions = ollamaModels.length
      ? ollamaModels
          .map((m) => `<option value="${UI.escapeHtml(m.id)}" ${m.id === ImgState.enhancerModel ? "selected" : ""}>${UI.escapeHtml(m.id)}</option>`)
          .join("")
      : `<option value="">No active Ollama LLM</option>`;

    containerEl.innerHTML = `
      <div class="page-body">
        <div class="centered-col wide">
          <div class="studio-grid">
            <div style="display:flex;flex-direction:column;gap:14px;">
              <div class="card" style="display:flex;flex-direction:column;gap:12px;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
                  <div class="segmented" id="img-mode-seg">
                    <button class="segmented-btn ${ImgState.mode === "text-to-image" ? "active" : ""}" data-img-mode="text-to-image">Text-to-Image</button>
                    <button class="segmented-btn ${ImgState.mode === "image-to-image" ? "active" : ""}" data-img-mode="image-to-image">Image-to-Image</button>
                  </div>
                  <div style="display:flex;gap:6px;align-items:center;">
                    <select id="img-model-select" class="select" style="width:240px;">${modelOptions}</select>
                    <button id="img-hub-btn" class="btn btn-sm">${UI.iconSvg("search", 13)} HF Hub</button>
                  </div>
                </div>

                <div id="img-cap-bar" class="muted-hint">Inspecting model capabilities...</div>

                <div>
                  <label class="field-label">Prompt</label>
                  <textarea id="img-prompt-input" class="textarea" placeholder="Describe the image you want to create...">${UI.escapeHtml(ImgState.enhancedPrompt || ImgState.originalPrompt)}</textarea>
                </div>

                <div class="card" style="background:var(--bg-sidebar);padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <div style="display:flex;align-items:center;gap:8px;">
                      ${UI.iconSvg("sparkles", 14)}
                      <span style="font-size:12.5px;font-weight:600;">LLM Prompt Enhancement</span>
                      <label class="switch">
                        <input id="img-enh-toggle" type="checkbox" ${ImgState.useEnhancement ? "checked" : ""} />
                        <span class="switch-slider"></span>
                      </label>
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                      <select id="img-enh-model" class="select" style="width:170px;height:30px;padding:0 8px;font-size:12px;">${enhancerOptions}</select>
                      <button id="img-enhance-btn" class="btn btn-sm">${UI.iconSvg("sparkles", 12)} Enhance</button>
                      <button id="img-restore-btn" class="btn btn-sm" title="Restore original prompt">${UI.iconSvg("rotate-ccw", 12)} Original</button>
                      <button id="img-copy-prompt-btn" class="btn btn-sm">${UI.iconSvg("copy", 12)} Copy</button>
                    </div>
                  </div>
                  <div id="img-orig-preview" class="muted-hint" style="${ImgState.originalPrompt && ImgState.enhancedPrompt ? "" : "display:none;"}">
                    Original: ${UI.escapeHtml(ImgState.originalPrompt)}
                  </div>
                </div>

                <div id="img-neg-wrap">
                  <label class="field-label">Negative Prompt</label>
                  <input id="img-neg-input" class="input" placeholder="Optional elements to avoid..." />
                </div>

                <div id="img-ref-panel" style="display:none;flex-direction:column;gap:8px;">
                  <label class="field-label">Reference Image (Image-to-Image / Conditioning)</label>
                  <div class="path-row">
                    <button id="img-ref-browse" class="btn btn-sm">${UI.iconSvg("image", 13)} Choose Image</button>
                    <button id="img-ref-clear" class="btn btn-sm" ${ImgState.refImagePath ? "" : "style='display:none;'"}>Clear</button>
                    <span id="img-ref-name" class="muted-hint">${UI.escapeHtml(ImgState.refImagePath || "No reference image selected")}</span>
                  </div>
                  <div id="img-strength-wrap" style="max-width:260px;">
                    <label class="field-label">Denoising Strength: <span id="img-strength-val">0.75</span></label>
                    <input id="img-strength" type="range" min="0.1" max="1.0" step="0.05" value="0.75" style="width:100%;" />
                  </div>
                </div>

                <div id="img-progress-wrap" style="display:none;flex-direction:column;gap:6px;">
                  <div id="img-progress-msg" class="muted-hint">Preparing pipeline...</div>
                  <div class="progress-track"><div id="img-progress-bar" class="progress-fill" style="width:0%;"></div></div>
                </div>

                <div style="display:flex;justify-content:flex-end;gap:8px;">
                  <button id="img-cancel-btn" class="btn" style="display:none;">Cancel</button>
                  <button id="img-generate-btn" class="btn btn-primary">${UI.iconSvg("sparkles", 14)} Generate Image</button>
                </div>
              </div>

              <div class="studio-preview-box" id="img-preview-box">
                ${
                  ImgState.latestOutput
                    ? `<img src="${UI.escapeHtml(ImgState.latestOutput.media_url)}" alt="Generated image" />
                       <div style="display:flex;gap:8px;align-items:center;">
                         <span class="muted-hint">${ImgState.latestOutput.width}x${ImgState.latestOutput.height} | ${ImgState.latestOutput.steps} steps | Seed ${ImgState.latestOutput.seed} | ${UI.escapeHtml(ImgState.latestOutput.offload_mode || "")}</span>
                         <button id="img-save-btn" class="btn btn-sm">${UI.iconSvg("download", 13)} Save Image</button>
                       </div>`
                    : `<div class="muted-hint">Generated image preview will appear here</div>`
                }
              </div>

              <div>
                <div class="apps-section-label">Generation History</div>
                <div id="img-history-grid" class="history-thumbs">
                  ${renderHistoryCards(histRes.history || [])}
                </div>
              </div>
            </div>

            <div class="card" style="display:flex;flex-direction:column;gap:12px;">
              <div style="font-weight:600;font-size:13.5px;">Image Parameters</div>
              <div class="param-grid">
                <div>
                  <label class="field-label">Aspect Ratio</label>
                  <select id="img-aspect" class="select">
                    <option value="1:1" ${cfg.aspect_ratio === "1:1" ? "selected" : ""}>1:1</option>
                    <option value="4:3" ${cfg.aspect_ratio === "4:3" ? "selected" : ""}>4:3</option>
                    <option value="3:4" ${cfg.aspect_ratio === "3:4" ? "selected" : ""}>3:4</option>
                    <option value="16:9" ${cfg.aspect_ratio === "16:9" ? "selected" : ""}>16:9</option>
                    <option value="9:16" ${cfg.aspect_ratio === "9:16" ? "selected" : ""}>9:16</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Resolution</label>
                  <select id="img-res" class="select">
                    <option value="512x512" selected>512 x 512</option>
                    <option value="640x480">640 x 480</option>
                    <option value="768x432">768 x 432</option>
                    <option value="768x768">768 x 768</option>
                    <option value="1024x1024">1024 x 1024</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Steps</label>
                  <input id="img-steps" type="number" class="input" min="1" max="150" value="${cfg.steps ?? 4}" />
                </div>
                <div>
                  <label class="field-label">Guidance Scale</label>
                  <input id="img-guidance" type="number" class="input" min="0" max="30" step="0.5" value="${cfg.guidance_scale ?? 0.0}" />
                </div>
                <div>
                  <label class="field-label">Seed (-1 random)</label>
                  <input id="img-seed" type="number" class="input" value="${cfg.seed ?? -1}" />
                </div>
                <div>
                  <label class="field-label">Images</label>
                  <input id="img-count" type="number" class="input" min="1" max="4" value="${cfg.num_images ?? 1}" />
                </div>
              </div>

              <div>
                <label class="field-label">Precision</label>
                <select id="img-precision" class="select">
                  <option value="fp16" ${cfg.precision === "fp16" ? "selected" : ""}>FP16 (Recommended)</option>
                  <option value="bf16" ${cfg.precision === "bf16" ? "selected" : ""}>BF16</option>
                  <option value="fp32" ${cfg.precision === "fp32" ? "selected" : ""}>FP32</option>
                </select>
              </div>
              <div>
                <label class="field-label">CPU Offloading</label>
                <select id="img-offload" class="select">
                  <option value="model" ${cfg.cpu_offload === "model" ? "selected" : ""}>Model CPU Offload</option>
                  <option value="sequential" ${cfg.cpu_offload === "sequential" ? "selected" : ""}>Sequential CPU Offload (Low VRAM)</option>
                  <option value="none" ${cfg.cpu_offload === "none" ? "selected" : ""}>None (Keep on GPU)</option>
                </select>
              </div>
              <div>
                <label class="field-label">GPU Memory Budget (GB): <span id="img-budget-val">${cfg.gpu_memory_budget_gb ?? 4.5}</span></label>
                <input id="img-budget" type="range" min="1.5" max="6.0" step="0.5" value="${cfg.gpu_memory_budget_gb ?? 4.5}" style="width:100%;" />
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:13px;">VAE Tiling</span>
                <label class="switch"><input id="img-vae-tiling" type="checkbox" ${cfg.vae_tiling !== false ? "checked" : ""} /><span class="switch-slider"></span></label>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:13px;">Attention Slicing</span>
                <label class="switch"><input id="img-attn-slicing" type="checkbox" ${cfg.attention_slicing !== false ? "checked" : ""} /><span class="switch-slider"></span></label>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    bindEvents(containerEl);
    await refreshCapabilities();
  }

  function renderHistoryCards(items) {
    if (!items.length) return `<div class="muted-hint">No generated images yet.</div>`;
    return items
      .slice(0, 12)
      .map(
        (it) => `
        <div class="history-thumb-card" data-img-item="${UI.escapeHtml(it.path)}" data-media-url="${UI.escapeHtml(it.media_url)}">
          <img src="${UI.escapeHtml(it.media_url)}" alt="${UI.escapeHtml(it.filename)}" />
          <div class="history-thumb-meta" title="${UI.escapeHtml(it.prompt)}">${UI.escapeHtml(it.prompt)}</div>
        </div>`
      )
      .join("");
  }

  async function refreshCapabilities() {
    const capBar = document.getElementById("img-cap-bar");
    const refPanel = document.getElementById("img-ref-panel");
    const i2iBtn = document.querySelector('[data-img-mode="image-to-image"]');
    const negWrap = document.getElementById("img-neg-wrap");
    if (!capBar) return;

    const res = await API.call("get_image_capabilities", ImgState.modelId);
    if (!res.ok) {
      capBar.textContent = "Could not inspect model capabilities.";
      return;
    }
    const caps = res.capabilities;
    ImgState.capabilities = caps;
    const refs = caps.references || {};
    const params = caps.supported_parameters || {};

    capBar.innerHTML = `Pipeline: <code>${UI.escapeHtml(caps.pipeline_class)}</code> | Modes: ${UI.escapeHtml((caps.supported_modes || []).join(", "))} | Est. Peak VRAM: ~${caps.hardware?.estimated_vram_gb || "?"} GB`;

    const canRef = Boolean(refs.image_reference);
    if (i2iBtn) i2iBtn.disabled = !canRef;
    if (!canRef && ImgState.mode === "image-to-image") ImgState.mode = "text-to-image";
    refPanel.style.display = canRef && ImgState.mode === "image-to-image" ? "flex" : "none";
    if (negWrap) negWrap.style.display = params.negative_prompt === false ? "none" : "block";
  }

  function bindEvents(containerEl) {
    document.querySelectorAll("[data-img-mode]").forEach((btn) => {
      btn.onclick = () => {
        ImgState.mode = btn.getAttribute("data-img-mode");
        document.querySelectorAll("[data-img-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        const refPanel = document.getElementById("img-ref-panel");
        if (refPanel) refPanel.style.display = ImgState.mode === "image-to-image" ? "flex" : "none";
      };
    });

    document.getElementById("img-model-select").onchange = async (e) => {
      ImgState.modelId = e.target.value;
      await refreshCapabilities();
    };

    document.getElementById("img-hub-btn").onclick = () =>
      ModelHub.openHubModal("text-to-image", (newId) => {
        ImgState.modelId = newId;
        renderInto(containerEl);
      });

    document.getElementById("img-aspect").onchange = (e) => {
      const map = { "1:1": "512x512", "4:3": "640x480", "3:4": "480x640", "16:9": "768x432", "9:16": "432x768" };
      const resEl = document.getElementById("img-res");
      const target = map[e.target.value];
      if (target && [...resEl.options].some((o) => o.value === target)) resEl.value = target;
    };

    document.getElementById("img-strength").oninput = (e) => {
      document.getElementById("img-strength-val").textContent = e.target.value;
    };
    document.getElementById("img-budget").oninput = (e) => {
      document.getElementById("img-budget-val").textContent = e.target.value;
    };

    document.getElementById("img-enh-toggle").onchange = (e) => {
      ImgState.useEnhancement = e.target.checked;
    };
    document.getElementById("img-enh-model").onchange = (e) => {
      ImgState.enhancerModel = e.target.value;
    };

    document.getElementById("img-enhance-btn").onclick = async () => {
      const promptEl = document.getElementById("img-prompt-input");
      const raw = promptEl.value.trim();
      if (!raw) return UI.showToast("Enter a prompt first", true);
      if (!ImgState.enhancerModel) return UI.showToast("No active Ollama LLM available", true);
      ImgState.originalPrompt = raw;
      const btn = document.getElementById("img-enhance-btn");
      btn.disabled = true;
      const res = await API.call("enhance_prompt", raw, ImgState.enhancerModel, "image", []);
      btn.disabled = false;
      if (res.ok) {
        ImgState.enhancedPrompt = res.enhanced_prompt;
        promptEl.value = res.enhanced_prompt;
        const origEl = document.getElementById("img-orig-preview");
        origEl.style.display = "block";
        origEl.textContent = `Original: ${ImgState.originalPrompt}`;
      } else {
        UI.showToast(res.error || "Enhancement failed", true);
      }
    };

    document.getElementById("img-restore-btn").onclick = () => {
      if (ImgState.originalPrompt) {
        document.getElementById("img-prompt-input").value = ImgState.originalPrompt;
      }
    };
    document.getElementById("img-copy-prompt-btn").onclick = () => {
      UI.copyText(document.getElementById("img-prompt-input").value);
    };

    document.getElementById("img-ref-browse").onclick = async () => {
      const res = await API.call("browse_file", "image");
      if (res.ok) {
        ImgState.refImagePath = res.path;
        document.getElementById("img-ref-name").textContent = res.name;
        document.getElementById("img-ref-clear").style.display = "inline-flex";
      }
    };
    document.getElementById("img-ref-clear").onclick = () => {
      ImgState.refImagePath = "";
      document.getElementById("img-ref-name").textContent = "No reference image selected";
      document.getElementById("img-ref-clear").style.display = "none";
    };

    const saveBtn = document.getElementById("img-save-btn");
    if (saveBtn && ImgState.latestOutput) {
      saveBtn.onclick = async () => {
        const r = await API.call("save_output_copy", ImgState.latestOutput.path, "image");
        if (r.ok) UI.showToast(`Saved to ${r.path}`);
        else if (!r.cancelled) UI.showToast(r.error, true);
      };
    }

    document.getElementById("img-generate-btn").onclick = async () => {
      const promptEl = document.getElementById("img-prompt-input");
      let prompt = promptEl.value.trim();
      if (!prompt) return UI.showToast("Prompt cannot be empty", true);

      const genBtn = document.getElementById("img-generate-btn");
      const cancelBtn = document.getElementById("img-cancel-btn");
      const progWrap = document.getElementById("img-progress-wrap");
      const progMsg = document.getElementById("img-progress-msg");
      const progBar = document.getElementById("img-progress-bar");

      genBtn.disabled = true;
      cancelBtn.style.display = "inline-flex";
      progWrap.style.display = "flex";
      progMsg.textContent = "Starting generation...";
      progBar.style.width = "5%";

      if (ImgState.useEnhancement && ImgState.enhancerModel && !ImgState.enhancedPrompt) {
        ImgState.originalPrompt = prompt;
        progMsg.textContent = `Enhancing prompt with ${ImgState.enhancerModel}...`;
        const enh = await API.call("enhance_prompt", prompt, ImgState.enhancerModel, "image", []);
        if (enh.ok) {
          prompt = enh.enhanced_prompt;
          ImgState.enhancedPrompt = prompt;
          promptEl.value = prompt;
        }
      }

      const start = await API.call("generate_image", {
        prompt,
        model_id: ImgState.modelId,
        mode: ImgState.mode,
        negative_prompt: document.getElementById("img-neg-input").value,
        resolution: document.getElementById("img-res").value,
        aspect_ratio: document.getElementById("img-aspect").value,
        steps: Number(document.getElementById("img-steps").value),
        guidance_scale: Number(document.getElementById("img-guidance").value),
        seed: Number(document.getElementById("img-seed").value),
        num_images: Number(document.getElementById("img-count").value),
        precision: document.getElementById("img-precision").value,
        cpu_offload: document.getElementById("img-offload").value,
        vae_tiling: document.getElementById("img-vae-tiling").checked,
        attention_slicing: document.getElementById("img-attn-slicing").checked,
        gpu_memory_budget_gb: Number(document.getElementById("img-budget").value),
        reference_image_path: ImgState.mode === "image-to-image" ? ImgState.refImagePath : "",
        strength: Number(document.getElementById("img-strength").value),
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
      if (job.status === "completed" && job.result?.outputs?.length) {
        ImgState.latestOutput = job.result.outputs[0];
        UI.showToast("Image generated successfully");
        Nav.refreshOverview();
        renderInto(containerEl);
      } else {
        progWrap.style.display = "none";
        UI.showToast(job.error || "Generation stopped", true);
      }
    };

    document.querySelectorAll("[data-img-item]").forEach((card) => {
      card.onclick = () => {
        const path = card.getAttribute("data-img-item");
        const mediaUrl = card.getAttribute("data-media-url");
        ImgState.latestOutput = { path, media_url: mediaUrl, width: "", height: "", steps: "", seed: "", offload_mode: "" };
        renderInto(containerEl);
      };
    });
  }

  window.ImageStudioView = { renderInto, state: ImgState };
})();
