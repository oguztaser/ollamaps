(() => {
  const M3DState = {
    mode: "text-to-3d", // text-to-3d | image-to-3d | reference-to-3d
    modelId: "",
    imageModelId: "Comfy-Org/Flux-2-Klein-4B",
    originalPrompt: "",
    enhancedPrompt: "",
    useEnhancement: true,
    enhancerModel: "",
    refImagePath: "",
    refImageDataUrl: "",
    refImages: [], // [{ name, path, data_url }]
    refText: "",
    intermediateImage: null,
    latestOutput: null,
    capabilities: null,
    activeJobId: null,
  };

  function prefill(promptText, originalText, modelId) {
    M3DState.enhancedPrompt = promptText || "";
    M3DState.originalPrompt = originalText || promptText || "";
    if (modelId) M3DState.modelId = modelId;
  }

  async function render() {
    const canvas = document.getElementById("main-canvas");
    canvas.dataset.tabReady = "";
    canvas.innerHTML = `
      <header class="page-header bordered"><h1 class="page-title">3D Model Studio</h1></header>
      <div class="page-body"><div class="centered-col wide"><div class="muted-hint">Loading 3D Model Studio...</div></div></div>
    `;

    const [modelsRes, recRes, histRes, sysRes] = await Promise.all([
      API.call("list_models", "all", ""),
      API.call("get_3d_recommended_models"),
      API.call("get_3d_history"),
      API.call("get_system_overview", false),
    ]);
    if (AppState.activeTab !== "3d") return;

    const allModels = modelsRes.models || [];
    const local3dModels = allModels.filter((m) => m.category === "3d");
    const localImageModels = allModels.filter((m) => m.category === "image");
    const ollamaModels = allModels.filter((m) => (m.category === "ollama" || m.category === "hf_gguf") && m.status === "useful");
    const rec3dModels = recRes.models || [];
    const recImageModels = recRes.image_models || [];
    const cfg = sysRes.settings?.model3d || {};

    const candidate3dIds = [
      ...new Set([
        ...local3dModels.map((m) => m.id),
        ...rec3dModels.map((m) => m.repo_id),
      ]),
    ];

    const candidateImageIds = [
      ...new Set([
        "Comfy-Org/Flux-2-Klein-4B",
        ...recImageModels.map((m) => m.repo_id),
        ...localImageModels.map((m) => m.id),
      ]),
    ];

    if (!M3DState.modelId) {
      M3DState.modelId = local3dModels[0]?.id || cfg.default_model || candidate3dIds[0] || "stabilityai/TripoSR";
    }
    if (!M3DState.imageModelId) {
      M3DState.imageModelId = cfg.default_image_model || "Comfy-Org/Flux-2-Klein-4B";
    }
    if (!M3DState.enhancerModel && ollamaModels.length) {
      M3DState.enhancerModel = ollamaModels[0].id;
    }

    const model3dOptions = candidate3dIds
      .map((id) => {
        const downloaded = local3dModels.some((m) => m.id === id);
        return `<option value="${UI.escapeHtml(id)}" ${id === M3DState.modelId ? "selected" : ""}>${UI.escapeHtml(id)}${downloaded ? " (Local)" : " (Not downloaded)"}</option>`;
      })
      .join("");

    const imageModelOptions = candidateImageIds
      .map((id) => {
        const downloaded = localImageModels.some((m) => m.id === id);
        return `<option value="${UI.escapeHtml(id)}" ${id === M3DState.imageModelId ? "selected" : ""}>${UI.escapeHtml(id)}${downloaded ? " (Local)" : " (Not downloaded)"}</option>`;
      })
      .join("");

    const enhancerOptions = ollamaModels.length
      ? ollamaModels
          .map((m) => `<option value="${UI.escapeHtml(m.id)}" ${m.id === M3DState.enhancerModel ? "selected" : ""}>${UI.escapeHtml(m.id)}</option>`)
          .join("")
      : `<option value="">No active Ollama LLM</option>`;

    const is3dLocal = local3dModels.some((m) => m.id === M3DState.modelId);
    const isImgLocal = localImageModels.some((m) => m.id === M3DState.imageModelId);

    const localBadge = is3dLocal
      ? `<span class="badge success">3D Model Local</span>`
      : `<span class="badge warning">3D Model Not Downloaded</span>`;

    canvas.innerHTML = `
      <header class="page-header bordered">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <h1 class="page-title">3D Model Studio</h1>
          ${localBadge}
        </div>
        <button id="m3d-hub-btn" class="btn btn-sm">${UI.iconSvg("search", 13)} Browse HF 3D Models</button>
      </header>
      <div class="page-body">
        <div class="centered-col wide">
          <div class="studio-grid">
            <div style="display:flex;flex-direction:column;gap:14px;">
              <div class="card" style="display:flex;flex-direction:column;gap:12px;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
                  <div class="segmented" id="m3d-mode-seg">
                    <button class="segmented-btn ${M3DState.mode === "text-to-3d" ? "active" : ""}" data-m3d-mode="text-to-3d">Text-to-3D</button>
                    <button class="segmented-btn ${M3DState.mode === "image-to-3d" ? "active" : ""}" data-m3d-mode="image-to-3d">Image-to-3D</button>
                    <button class="segmented-btn ${M3DState.mode === "reference-to-3d" ? "active" : ""}" data-m3d-mode="reference-to-3d">Reference-to-3D</button>
                  </div>
                  <select id="m3d-model-select" class="select" style="width:270px;">${model3dOptions}</select>
                </div>

                <div id="m3d-cap-banner" class="alert">
                  ${UI.iconSvg("cpu", 15)}
                  <span>Inspecting 3D pipeline compatibility and VRAM/RAM requirements...</span>
                </div>

                <!-- Visual Image Model Selector (Required for Text-to-3D) -->
                <div id="m3d-img-model-card" class="card" style="background:var(--bg-sidebar);padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <div style="display:flex;align-items:center;gap:8px;">
                      ${UI.iconSvg("image", 14)}
                      <span style="font-size:12.5px;font-weight:600;">Visual Image Model (Text-to-3D Stage 1)</span>
                      <span class="badge ${isImgLocal ? "success" : "warning"}" id="m3d-img-local-badge">${isImgLocal ? "Local" : "Not Downloaded"}</span>
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                      <select id="m3d-img-model-select" class="select" style="width:240px;height:30px;padding:0 8px;font-size:12px;">${imageModelOptions}</select>
                      <button id="m3d-img-inspect-btn" class="btn btn-sm" title="Inspect & Download Image Model">${UI.iconSvg("download", 12)} Hub</button>
                    </div>
                  </div>
                  <div class="muted-hint" style="font-size:11.5px;">
                    Text-to-3D generates a clean reference view first using the selected visual model (recommended: <span class="mono">Comfy-Org/Flux-2-Klein-4B</span>), then reconstructs the 3D mesh.
                  </div>
                </div>

                <!-- Prompt Section -->
                <div id="m3d-prompt-wrap">
                  <label class="field-label" id="m3d-prompt-label">3D Object Prompt</label>
                  <textarea id="m3d-prompt-input" class="textarea" placeholder="Describe the 3D object, silhouette, materials, and details...">${UI.escapeHtml(M3DState.enhancedPrompt || M3DState.originalPrompt)}</textarea>
                </div>

                <div id="m3d-enh-card" class="card" style="background:var(--bg-sidebar);padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <div style="display:flex;align-items:center;gap:8px;">
                      ${UI.iconSvg("sparkles", 14)}
                      <span style="font-size:12.5px;font-weight:600;">LLM Prompt Enhancement</span>
                      <label class="switch">
                        <input id="m3d-enh-toggle" type="checkbox" ${M3DState.useEnhancement ? "checked" : ""} />
                        <span class="switch-slider"></span>
                      </label>
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                      <select id="m3d-enh-model" class="select" style="width:165px;height:30px;padding:0 8px;font-size:12px;">${enhancerOptions}</select>
                      <button id="m3d-enhance-btn" class="btn btn-sm">${UI.iconSvg("sparkles", 12)} Enhance</button>
                      <button id="m3d-restore-btn" class="btn btn-sm">${UI.iconSvg("rotate-ccw", 12)} Original</button>
                      <button id="m3d-copy-btn" class="btn btn-sm">${UI.iconSvg("copy", 12)} Copy</button>
                    </div>
                  </div>
                </div>

                <div id="m3d-neg-wrap">
                  <label class="field-label">Negative Prompt</label>
                  <input id="m3d-neg-input" class="input" placeholder="Optional elements to avoid (e.g. cluttered background, blurry, cropped)..." />
                </div>

                <!-- Image-to-3D Panel -->
                <div id="m3d-i23d-panel" style="display:none;flex-direction:column;gap:8px;">
                  <label class="field-label">Input Image (Image-to-3D)</label>
                  <div class="path-row">
                    <button id="m3d-i23d-browse" class="btn btn-sm">${UI.iconSvg("image", 13)} Choose Image</button>
                    <input id="m3d-i23d-file-input" type="file" accept="image/*" style="display:none;" />
                    <button id="m3d-i23d-clear" class="btn btn-sm" ${M3DState.refImagePath || M3DState.refImageDataUrl ? "" : "style='display:none;'"}>Clear</button>
                    <span id="m3d-i23d-name" class="muted-hint">${UI.escapeHtml(M3DState.refImagePath || (M3DState.refImageDataUrl ? "Uploaded image ready" : "No image selected"))}</span>
                  </div>
                  ${
                    M3DState.refImageDataUrl
                      ? `<img src="${M3DState.refImageDataUrl}" alt="Input preview" style="max-height:140px;max-width:220px;border-radius:8px;border:1px solid var(--border-subtle);object-fit:contain;" />`
                      : ""
                  }
                </div>

                <!-- Reference-to-3D Panel -->
                <div id="m3d-r23d-panel" style="display:none;flex-direction:column;gap:10px;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                    <label class="field-label" style="margin:0;">Multi-View / Style Reference Images (Reference-to-3D)</label>
                    <div style="display:flex;gap:6px;">
                      <button id="m3d-r23d-add-btn" class="btn btn-sm">${UI.iconSvg("plus", 12)} Add Reference Image</button>
                      <input id="m3d-r23d-file-input" type="file" accept="image/*" multiple style="display:none;" />
                      <button id="m3d-r23d-clear-btn" class="btn btn-sm" ${M3DState.refImages.length ? "" : "style='display:none;'"}>Clear All</button>
                    </div>
                  </div>
                  <div id="m3d-r23d-thumbs" style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${renderRefThumbs()}
                  </div>
                  <div>
                    <label class="field-label">Reference Style / Structural Notes (Optional)</label>
                    <input id="m3d-r23d-text" class="input" value="${UI.escapeHtml(M3DState.refText)}" placeholder="e.g. matte ceramic texture, symmetric front-back proportions..." />
                  </div>
                  <div style="max-width:260px;">
                    <label class="field-label">Reference Conditioning Strength: <span id="m3d-r23d-strength-val">0.75</span></label>
                    <input id="m3d-r23d-strength" type="range" min="0.1" max="1.0" step="0.05" value="0.75" style="width:100%;" />
                  </div>
                </div>

                <div id="m3d-progress-wrap" style="display:none;flex-direction:column;gap:6px;">
                  <div id="m3d-progress-msg" class="muted-hint">Preparing 3D pipeline...</div>
                  <div class="progress-track"><div id="m3d-progress-bar" class="progress-fill" style="width:0%;"></div></div>
                </div>

                <div style="display:flex;justify-content:flex-end;gap:8px;flex-wrap:wrap;">
                  <button id="m3d-cancel-btn" class="btn" style="display:none;">Cancel</button>
                  <button id="m3d-download-shortcut" class="btn" style="${is3dLocal ? "display:none;" : ""}">${UI.iconSvg("download", 14)} Inspect & Download 3D Model</button>
                  <button id="m3d-generate-btn" class="btn btn-primary" ${is3dLocal ? "" : "disabled"}>${UI.iconSvg("box", 14)} Generate 3D Model</button>
                </div>
              </div>

              <!-- Preview Area -->
              <div class="studio-preview-box" id="m3d-preview-box" style="flex-direction:column;gap:12px;">
                ${renderPreviewContent()}
              </div>

              <!-- Recommended 3D & Image Models -->
              <div>
                <div class="apps-section-label">Recommended 3D & Visual Conditioning Models</div>
                <div style="display:flex;flex-direction:column;gap:8px;">
                  ${recImageModels
                    .slice(0, 1)
                    .map(
                      (r) => `
                    <div class="card" style="padding:10px 12px;display:flex;justify-content:space-between;align-items:center;gap:10px;border-color:var(--accent-soft, var(--border-subtle));">
                      <div>
                        <div style="font-weight:600;font-size:13px;">${UI.escapeHtml(r.name)} <span class="mono muted-hint">(${UI.escapeHtml(r.repo_id)})</span> <span class="badge success">Recommended Visual Model</span></div>
                        <div class="muted-hint">${UI.escapeHtml(r.notes)}</div>
                      </div>
                      <button class="btn btn-sm" data-select-img-rec="${UI.escapeHtml(r.repo_id)}">Use Visual Model</button>
                    </div>`
                    )
                    .join("")}
                  ${rec3dModels
                    .map(
                      (r) => `
                    <div class="card" style="padding:10px 12px;display:flex;justify-content:space-between;align-items:center;gap:10px;">
                      <div>
                        <div style="font-weight:600;font-size:13px;">${UI.escapeHtml(r.name)} <span class="mono muted-hint">(${UI.escapeHtml(r.repo_id)})</span></div>
                        <div class="muted-hint">Pipeline: ${UI.escapeHtml(r.pipeline_class)} | ${UI.escapeHtml(r.notes)}</div>
                      </div>
                      <button class="btn btn-sm" data-select-3d-rec="${UI.escapeHtml(r.repo_id)}">Select</button>
                    </div>`
                    )
                    .join("")}
                </div>
              </div>

              <!-- History -->
              <div>
                <div class="apps-section-label">3D Generation History</div>
                <div class="history-thumbs" id="m3d-history-grid">
                  ${renderHistoryCards(histRes.history || [])}
                </div>
              </div>
            </div>

            <!-- Right Parameters Sidebar -->
            <div class="card" style="display:flex;flex-direction:column;gap:12px;">
              <div style="font-weight:600;font-size:13.5px;">3D Parameters</div>
              <div class="param-grid">
                <div>
                  <label class="field-label">Output Format</label>
                  <select id="m3d-format" class="select">
                    <option value="glb" ${cfg.output_format === "glb" ? "selected" : ""}>GLB (glTF Binary)</option>
                    <option value="obj" ${cfg.output_format === "obj" ? "selected" : ""}>OBJ (Wavefront)</option>
                    <option value="ply" ${cfg.output_format === "ply" ? "selected" : ""}>PLY (Polygon)</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Mesh Resolution</label>
                  <select id="m3d-mc-res" class="select">
                    <option value="128" ${Number(cfg.mc_resolution) === 128 ? "selected" : ""}>128 (Fast / Low VRAM)</option>
                    <option value="256" ${Number(cfg.mc_resolution || 256) === 256 ? "selected" : ""}>256 (Balanced)</option>
                    <option value="384" ${Number(cfg.mc_resolution) === 384 ? "selected" : ""}>384 (High Detail)</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Stage 1 Image Size</label>
                  <select id="m3d-img-res" class="select">
                    <option value="512x512" ${cfg.resolution === "512x512" ? "selected" : ""}>512 x 512</option>
                    <option value="768x768" ${cfg.resolution === "768x768" ? "selected" : ""}>768 x 768</option>
                    <option value="1024x1024" ${cfg.resolution === "1024x1024" ? "selected" : ""}>1024 x 1024</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Inference Steps</label>
                  <input id="m3d-steps" type="number" class="input" min="1" max="150" value="${cfg.steps ?? 30}" />
                </div>
                <div>
                  <label class="field-label">Guidance Scale</label>
                  <input id="m3d-guidance" type="number" class="input" min="0" max="30" step="0.5" value="${cfg.guidance_scale ?? 7.5}" />
                </div>
                <div>
                  <label class="field-label">Seed (-1 random)</label>
                  <input id="m3d-seed" type="number" class="input" value="${cfg.seed ?? -1}" />
                </div>
              </div>

              <div>
                <label class="field-label">Precision</label>
                <select id="m3d-precision" class="select">
                  <option value="fp16" ${cfg.precision === "fp16" ? "selected" : ""}>FP16 (Recommended)</option>
                  <option value="bf16" ${cfg.precision === "bf16" ? "selected" : ""}>BF16</option>
                  <option value="fp32" ${cfg.precision === "fp32" ? "selected" : ""}>FP32</option>
                </select>
              </div>
              <div>
                <label class="field-label">CPU Offloading</label>
                <select id="m3d-offload" class="select">
                  <option value="sequential" ${cfg.cpu_offload === "sequential" ? "selected" : ""}>Sequential CPU Offload (6GB Safe)</option>
                  <option value="model" ${cfg.cpu_offload === "model" ? "selected" : ""}>Model CPU Offload</option>
                  <option value="none" ${cfg.cpu_offload === "none" ? "selected" : ""}>None (Keep on GPU)</option>
                </select>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:13px;">Auto Remove Background</span>
                <label class="switch">
                  <input id="m3d-rmbg" type="checkbox" ${cfg.remove_background !== false ? "checked" : ""} />
                  <span class="switch-slider"></span>
                </label>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    bindEvents(local3dModels, localImageModels);
    syncModeUI();
    await refreshCapabilities();
    initMeshViewerIfNeeded();
    canvas.dataset.tabReady = "true";
  }

  function renderRefThumbs() {
    if (!M3DState.refImages.length) {
      return `<div class="muted-hint">No reference images added yet. Add 1-6 angle or style references.</div>`;
    }
    return M3DState.refImages
      .map(
        (item, idx) => `
        <div style="position:relative;width:76px;height:76px;border-radius:8px;overflow:hidden;border:1px solid var(--border-subtle);background:var(--bg-sidebar);display:flex;align-items:center;justify-content:center;">
          ${
            item.data_url
              ? `<img src="${item.data_url}" alt="${UI.escapeHtml(item.name)}" style="width:100%;height:100%;object-fit:cover;" />`
              : `<span class="muted-hint" style="font-size:10px;padding:4px;text-align:center;">${UI.escapeHtml(item.name || "Ref")}</span>`
          }
          <button class="icon-btn" data-r23d-remove="${idx}" title="Remove" style="position:absolute;top:2px;right:2px;width:18px;height:18px;background:rgba(0,0,0,0.65);color:#fff;border-radius:50%;">${UI.iconSvg("x", 10)}</button>
        </div>`
      )
      .join("");
  }

  function renderPreviewContent() {
    const parts = [];
    if (M3DState.intermediateImage && M3DState.intermediateImage.media_url) {
      parts.push(`
        <div style="display:flex;align-items:center;gap:10px;width:100%;padding:8px 10px;background:var(--bg-sidebar);border-radius:8px;border:1px solid var(--border-subtle);">
          <img src="${UI.escapeHtml(M3DState.intermediateImage.media_url)}" alt="Intermediate view" style="width:56px;height:56px;object-fit:cover;border-radius:6px;" />
          <div style="font-size:12px;">
            <div style="font-weight:600;">Stage 1 Reference View</div>
            <div class="muted-hint">Generated with ${UI.escapeHtml(M3DState.intermediateImage.model || M3DState.imageModelId)}</div>
          </div>
        </div>
      `);
    }

    if (M3DState.latestOutput) {
      const out = M3DState.latestOutput;
      const fmt = String(out.format || "glb").toUpperCase();
      parts.push(`
        <div style="width:100%;display:flex;flex-direction:column;gap:8px;align-items:center;">
          <canvas id="m3d-viewer-canvas" width="520" height="280" style="width:100%;max-width:520px;height:280px;border-radius:10px;background:#111318;border:1px solid var(--border-subtle);cursor:grab;"></canvas>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;justify-content:space-between;width:100%;">
            <span class="muted-hint">
              <strong>${UI.escapeHtml(fmt)}</strong> | ${UI.escapeHtml(out.filename || "")} | ${out.elapsed_sec || 0}s | ${UI.escapeHtml(out.offload_mode || "")}
            </span>
            <button id="m3d-save-btn" class="btn btn-sm">${UI.iconSvg("download", 13)} Save 3D Model</button>
          </div>
        </div>
      `);
    } else if (!parts.length) {
      parts.push(`<div class="muted-hint">Generated 3D model preview will appear here</div>`);
    }
    return parts.join("");
  }

  function renderHistoryCards(items) {
    if (!items.length) return `<div class="muted-hint">No generated 3D models yet.</div>`;
    return items
      .slice(0, 8)
      .map(
        (h) => `
        <div class="history-thumb-card" data-m3d-hist="${UI.escapeHtml(h.path)}" data-media-url="${UI.escapeHtml(h.media_url || "")}" data-format="${UI.escapeHtml(h.format || "glb")}" data-filename="${UI.escapeHtml(h.filename || "")}">
          ${
            h.intermediate_image_url
              ? `<img src="${UI.escapeHtml(h.intermediate_image_url)}" alt="${UI.escapeHtml(h.filename)}" />`
              : `<div style="height:96px;display:flex;align-items:center;justify-content:center;background:var(--bg-sidebar);color:var(--text-muted);">${UI.iconSvg("box", 28)}</div>`
          }
          <div class="history-thumb-meta" title="${UI.escapeHtml(h.prompt)}">${UI.escapeHtml(h.prompt)} (${UI.escapeHtml((h.format || "glb").toUpperCase())})</div>
        </div>`
      )
      .join("");
  }

  async function initMeshViewerIfNeeded() {
    const cv = document.getElementById("m3d-viewer-canvas");
    if (!cv || !M3DState.latestOutput || !M3DState.latestOutput.media_url) return;

    const ctx = cv.getContext("2d");
    const url = M3DState.latestOutput.media_url;
    const fmt = String(M3DState.latestOutput.format || "").toLowerCase();

    let vertices = [];
    let edges = [];

    try {
      if (fmt === "obj") {
        const text = await (await fetch(url)).text();
        const lines = text.split("\n");
        for (const l of lines) {
          const t = l.trim();
          if (t.startsWith("v ")) {
            const p = t.split(/\s+/);
            if (p.length >= 4) vertices.push([parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
          } else if (t.startsWith("f ")) {
            const p = t.split(/\s+/).slice(1).map((x) => parseInt(x.split("/")[0], 10) - 1);
            for (let i = 0; i < p.length; i++) {
              edges.push([p[i], p[(i + 1) % p.length]]);
            }
          }
        }
      } else if (fmt === "ply") {
        const text = await (await fetch(url)).text();
        if (text.includes("format ascii")) {
          const lines = text.split("\n");
          let vCount = 0;
          let inBody = false;
          let readV = 0;
          for (const l of lines) {
            const t = l.trim();
            if (!inBody) {
              if (t.startsWith("element vertex")) vCount = parseInt(t.split(/\s+/)[2], 10) || 0;
              if (t === "end_header") inBody = true;
            } else if (readV < vCount && t) {
              const p = t.split(/\s+/);
              if (p.length >= 3) vertices.push([parseFloat(p[0]), parseFloat(p[1]), parseFloat(p[2])]);
              readV++;
            }
          }
        }
      }
    } catch (_) {
      // Fallback to placeholder wireframe cube/octahedron when binary GLB/PLY
    }

    if (!vertices.length) {
      // Clean geometric 3D emblem fallback for binary GLB/PLY preview
      vertices = [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
      ];
      edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
      ];
    }

    // Normalize vertices to unit sphere
    let cx = 0, cy = 0, cz = 0;
    for (const v of vertices) { cx += v[0]; cy += v[1]; cz += v[2]; }
    cx /= vertices.length; cy /= vertices.length; cz /= vertices.length;
    let maxR = 0.001;
    for (const v of vertices) {
      v[0] -= cx; v[1] -= cy; v[2] -= cz;
      maxR = Math.max(maxR, Math.hypot(v[0], v[1], v[2]));
    }
    for (const v of vertices) { v[0] /= maxR; v[1] /= maxR; v[2] /= maxR; }

    let rotY = 0.5;
    let rotX = 0.3;
    let zoom = 1.0;
    let dragging = false;
    let lastX = 0, lastY = 0;

    function draw() {
      const w = cv.width;
      const h = cv.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#111318";
      ctx.fillRect(0, 0, w, h);

      const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
      const scale = Math.min(w, h) * 0.34 * zoom;

      const proj = vertices.map(([vx, vy, vz]) => {
        const x1 = vx * cosY - vz * sinY;
        const z1 = vx * sinY + vz * cosY;
        const y2 = vy * cosX - z1 * sinX;
        const z2 = vy * sinX + z1 * cosX;
        const persp = 2.6 / (2.6 - z2);
        return [w / 2 + x1 * scale * persp, h / 2 - y2 * scale * persp];
      });

      if (edges.length) {
        ctx.strokeStyle = "#60a5fa";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        const step = Math.max(1, Math.floor(edges.length / 4000));
        for (let i = 0; i < edges.length; i += step) {
          const [a, b] = edges[i];
          if (proj[a] && proj[b]) {
            ctx.moveTo(proj[a][0], proj[a][1]);
            ctx.lineTo(proj[b][0], proj[b][1]);
          }
        }
        ctx.stroke();
      } else {
        ctx.fillStyle = "#93c5fd";
        const step = Math.max(1, Math.floor(proj.length / 5000));
        for (let i = 0; i < proj.length; i += step) {
          ctx.fillRect(proj[i][0], proj[i][1], 1.8, 1.8);
        }
      }

      ctx.fillStyle = "rgba(255,255,255,0.55)";
      ctx.font = "11px sans-serif";
      ctx.fillText("Drag to orbit · Scroll to zoom", 12, h - 12);
    }

    cv.onmousedown = (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; cv.style.cursor = "grabbing"; };
    window.addEventListener("mouseup", () => { dragging = false; cv.style.cursor = "grab"; });
    cv.onmousemove = (e) => {
      if (!dragging) return;
      rotY += (e.clientX - lastX) * 0.01;
      rotX += (e.clientY - lastY) * 0.01;
      lastX = e.clientX; lastY = e.clientY;
      draw();
    };
    cv.onwheel = (e) => {
      e.preventDefault();
      zoom = Math.max(0.4, Math.min(2.5, zoom - e.deltaY * 0.001));
      draw();
    };
    draw();
  }

  function syncModeUI() {
    const imgModelCard = document.getElementById("m3d-img-model-card");
    const promptWrap = document.getElementById("m3d-prompt-wrap");
    const promptLabel = document.getElementById("m3d-prompt-label");
    const enhCard = document.getElementById("m3d-enh-card");
    const negWrap = document.getElementById("m3d-neg-wrap");
    const i23dPanel = document.getElementById("m3d-i23d-panel");
    const r23dPanel = document.getElementById("m3d-r23d-panel");

    if (M3DState.mode === "text-to-3d") {
      if (imgModelCard) imgModelCard.style.display = "flex";
      if (promptWrap) promptWrap.style.display = "block";
      if (promptLabel) promptLabel.textContent = "3D Object Prompt";
      if (enhCard) enhCard.style.display = "flex";
      if (negWrap) negWrap.style.display = "block";
      if (i23dPanel) i23dPanel.style.display = "none";
      if (r23dPanel) r23dPanel.style.display = "none";
    } else if (M3DState.mode === "image-to-3d") {
      if (imgModelCard) imgModelCard.style.display = "none";
      if (promptWrap) promptWrap.style.display = "block";
      if (promptLabel) promptLabel.textContent = "Optional Guiding Prompt";
      if (enhCard) enhCard.style.display = "none";
      if (negWrap) negWrap.style.display = "none";
      if (i23dPanel) i23dPanel.style.display = "flex";
      if (r23dPanel) r23dPanel.style.display = "none";
    } else {
      // reference-to-3d
      if (imgModelCard) imgModelCard.style.display = "flex";
      if (promptWrap) promptWrap.style.display = "block";
      if (promptLabel) promptLabel.textContent = "Reference Prompt (Optional)";
      if (enhCard) enhCard.style.display = "flex";
      if (negWrap) negWrap.style.display = "none";
      if (i23dPanel) i23dPanel.style.display = "none";
      if (r23dPanel) r23dPanel.style.display = "flex";
    }
  }

  async function refreshCapabilities() {
    const banner = document.getElementById("m3d-cap-banner");
    if (!banner || !M3DState.modelId) return;
    const res = await API.call("get_3d_capabilities", M3DState.modelId);
    if (!res.ok) {
      banner.className = "alert warning";
      banner.querySelector("span").textContent = "Could not inspect 3D pipeline capabilities.";
      return;
    }
    const caps = res.capabilities;
    M3DState.capabilities = caps;
    const hw = caps.hardware || {};
    banner.className = `alert ${hw.compatibility_tier === "high_risk" ? "danger" : hw.compatibility_tier === "gpu_native" ? "success" : "warning"}`;
    banner.querySelector("span").textContent = `${caps.pipeline_class || "3D"} | ${hw.note || "Hardware check ready."}`;
  }

  function bindEvents(local3dModels, localImageModels) {
    document.querySelectorAll("[data-m3d-mode]").forEach((btn) => {
      btn.onclick = () => {
        M3DState.mode = btn.getAttribute("data-m3d-mode");
        document.querySelectorAll("[data-m3d-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        syncModeUI();
      };
    });

    const m3dSelect = document.getElementById("m3d-model-select");
    m3dSelect.onchange = async () => {
      M3DState.modelId = m3dSelect.value;
      const isLocal = local3dModels.some((m) => m.id === M3DState.modelId);
      document.getElementById("m3d-generate-btn").disabled = !isLocal;
      document.getElementById("m3d-download-shortcut").style.display = isLocal ? "none" : "";
      await refreshCapabilities();
    };

    const imgSelect = document.getElementById("m3d-img-model-select");
    imgSelect.onchange = () => {
      M3DState.imageModelId = imgSelect.value;
      const isLocal = localImageModels.some((m) => m.id === M3DState.imageModelId);
      const badge = document.getElementById("m3d-img-local-badge");
      if (badge) {
        badge.className = `badge ${isLocal ? "success" : "warning"}`;
        badge.textContent = isLocal ? "Local" : "Not Downloaded";
      }
    };

    document.getElementById("m3d-hub-btn").onclick = () => {
      ModelHub.openHubModal("image-to-3d", () => render());
    };
    document.getElementById("m3d-img-inspect-btn").onclick = () => {
      ModelHub.openHubModal("text-to-image", () => render());
      setTimeout(() => {
        const inp = document.getElementById("hf-direct-repo");
        if (inp) inp.value = M3DState.imageModelId;
      }, 150);
    };
    document.getElementById("m3d-download-shortcut").onclick = () => {
      ModelHub.openHubModal("image-to-3d", () => render());
      setTimeout(() => {
        const inp = document.getElementById("hf-direct-repo");
        if (inp) inp.value = M3DState.modelId;
      }, 150);
    };

    // Prompt Enhancement
    document.getElementById("m3d-enh-toggle").onchange = (e) => {
      M3DState.useEnhancement = e.target.checked;
    };
    document.getElementById("m3d-enh-model").onchange = (e) => {
      M3DState.enhancerModel = e.target.value;
    };
    document.getElementById("m3d-enhance-btn").onclick = async () => {
      const inp = document.getElementById("m3d-prompt-input");
      const raw = inp.value.trim();
      if (!raw) return UI.showToast("Enter a prompt first.", true);
      M3DState.originalPrompt = raw;
      const res = await API.call("enhance_prompt", raw, M3DState.enhancerModel, "3d", []);
      if (res.ok && res.enhanced_prompt) {
        M3DState.enhancedPrompt = res.enhanced_prompt;
        inp.value = res.enhanced_prompt;
        UI.showToast("3D prompt enhanced.");
      } else {
        UI.showToast(res.error || "Prompt enhancement failed.", true);
      }
    };
    document.getElementById("m3d-restore-btn").onclick = () => {
      if (M3DState.originalPrompt) {
        document.getElementById("m3d-prompt-input").value = M3DState.originalPrompt;
      }
    };
    document.getElementById("m3d-copy-btn").onclick = () => {
      UI.copyText(document.getElementById("m3d-prompt-input").value);
    };

    // Image-to-3D file selection
    document.getElementById("m3d-i23d-browse").onclick = async () => {
      const res = await API.call("browse_file", "image");
      if (res && res.ok && res.path) {
        M3DState.refImagePath = res.path;
        M3DState.refImageDataUrl = "";
        document.getElementById("m3d-i23d-name").textContent = res.name || res.path;
        document.getElementById("m3d-i23d-clear").style.display = "";
      } else {
        document.getElementById("m3d-i23d-file-input").click();
      }
    };
    document.getElementById("m3d-i23d-file-input").onchange = (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        M3DState.refImageDataUrl = String(reader.result || "");
        M3DState.refImagePath = "";
        document.getElementById("m3d-i23d-name").textContent = file.name;
        document.getElementById("m3d-i23d-clear").style.display = "";
      };
      reader.readAsDataURL(file);
    };
    document.getElementById("m3d-i23d-clear").onclick = () => {
      M3DState.refImagePath = "";
      M3DState.refImageDataUrl = "";
      document.getElementById("m3d-i23d-name").textContent = "No image selected";
      document.getElementById("m3d-i23d-clear").style.display = "none";
    };

    // Reference-to-3D multi-image selection
    const updateRefThumbsUI = () => {
      const box = document.getElementById("m3d-r23d-thumbs");
      const clr = document.getElementById("m3d-r23d-clear-btn");
      if (box) box.innerHTML = renderRefThumbs();
      if (clr) clr.style.display = M3DState.refImages.length ? "" : "none";
      box?.querySelectorAll("[data-r23d-remove]").forEach((btn) => {
        btn.onclick = () => {
          const idx = Number(btn.getAttribute("data-r23d-remove"));
          M3DState.refImages.splice(idx, 1);
          updateRefThumbsUI();
        };
      });
    };

    document.getElementById("m3d-r23d-add-btn").onclick = async () => {
      const res = await API.call("browse_file", "image");
      if (res && res.ok && res.path) {
        M3DState.refImages.push({ name: res.name || res.path, path: res.path, data_url: "" });
        updateRefThumbsUI();
      } else {
        document.getElementById("m3d-r23d-file-input").click();
      }
    };
    document.getElementById("m3d-r23d-file-input").onchange = (e) => {
      const files = Array.from(e.target.files || []);
      files.slice(0, 6 - M3DState.refImages.length).forEach((file) => {
        const reader = new FileReader();
        reader.onload = () => {
          M3DState.refImages.push({ name: file.name, path: "", data_url: String(reader.result || "") });
          updateRefThumbsUI();
        };
        reader.readAsDataURL(file);
      });
    };
    document.getElementById("m3d-r23d-clear-btn").onclick = () => {
      M3DState.refImages = [];
      updateRefThumbsUI();
    };
    document.getElementById("m3d-r23d-strength").oninput = (e) => {
      document.getElementById("m3d-r23d-strength-val").textContent = e.target.value;
    };

    // Recommended selectors
    document.querySelectorAll("[data-select-3d-rec]").forEach((btn) => {
      btn.onclick = async () => {
        const repo = btn.getAttribute("data-select-3d-rec");
        M3DState.modelId = repo;
        m3dSelect.value = repo;
        m3dSelect.dispatchEvent(new Event("change"));
      };
    });
    document.querySelectorAll("[data-select-img-rec]").forEach((btn) => {
      btn.onclick = () => {
        const repo = btn.getAttribute("data-select-img-rec");
        M3DState.imageModelId = repo;
        imgSelect.value = repo;
        imgSelect.dispatchEvent(new Event("change"));
        UI.showToast(`Selected visual model: ${repo}`);
      };
    });

    // Save button
    const saveBtn = document.getElementById("m3d-save-btn");
    if (saveBtn) {
      saveBtn.onclick = async () => {
        if (!M3DState.latestOutput?.path) return;
        const r = await API.call("save_output_copy", M3DState.latestOutput.path, "model3d");
        if (r.ok) UI.showToast(`Saved to ${r.path}`);
        else if (!r.cancelled) UI.showToast(r.error || "Save failed", true);
      };
    }

    // History clicks
    document.querySelectorAll("[data-m3d-hist]").forEach((card) => {
      card.onclick = () => {
        M3DState.latestOutput = {
          path: card.getAttribute("data-m3d-hist"),
          media_url: card.getAttribute("data-media-url"),
          format: card.getAttribute("data-format"),
          filename: card.getAttribute("data-filename"),
        };
        document.getElementById("m3d-preview-box").innerHTML = renderPreviewContent();
        initMeshViewerIfNeeded();
      };
    });

    // Generate 3D Model
    document.getElementById("m3d-generate-btn").onclick = async () => {
      const prompt = document.getElementById("m3d-prompt-input").value.trim();
      const refText = (document.getElementById("m3d-r23d-text")?.value || "").trim();
      M3DState.refText = refText;

      if (M3DState.mode === "text-to-3d" && !prompt) {
        return UI.showToast("Please enter a prompt for Text-to-3D.", true);
      }
      if (M3DState.mode === "image-to-3d" && !M3DState.refImagePath && !M3DState.refImageDataUrl) {
        return UI.showToast("Please choose an input image for Image-to-3D.", true);
      }
      if (M3DState.mode === "reference-to-3d" && !M3DState.refImages.length && !prompt && !refText) {
        return UI.showToast("Add at least one reference image or text description.", true);
      }

      const progWrap = document.getElementById("m3d-progress-wrap");
      const progMsg = document.getElementById("m3d-progress-msg");
      const progBar = document.getElementById("m3d-progress-bar");
      const cancelBtn = document.getElementById("m3d-cancel-btn");
      const genBtn = document.getElementById("m3d-generate-btn");

      progWrap.style.display = "flex";
      progBar.style.width = "5%";
      progMsg.textContent = "Starting 3D generation job...";
      cancelBtn.style.display = "";
      genBtn.disabled = true;

      const params = {
        mode: M3DState.mode,
        prompt,
        model_id: M3DState.modelId,
        image_model_id: M3DState.imageModelId,
        negative_prompt: document.getElementById("m3d-neg-input").value.trim(),
        output_format: document.getElementById("m3d-format").value,
        mc_resolution: Number(document.getElementById("m3d-mc-res").value),
        resolution: document.getElementById("m3d-img-res").value,
        steps: Number(document.getElementById("m3d-steps").value),
        guidance_scale: Number(document.getElementById("m3d-guidance").value),
        seed: Number(document.getElementById("m3d-seed").value),
        precision: document.getElementById("m3d-precision").value,
        cpu_offload: document.getElementById("m3d-offload").value,
        remove_background: document.getElementById("m3d-rmbg").checked,
        reference_image_path: M3DState.refImagePath || null,
        reference_image_data_url: M3DState.refImageDataUrl || null,
        reference_images: M3DState.refImages,
        reference_text: refText,
        reference_strength: Number(document.getElementById("m3d-r23d-strength").value || 0.75),
      };

      const startRes = await API.call("generate_3d_model", params);
      if (!startRes.ok) {
        progWrap.style.display = "none";
        cancelBtn.style.display = "none";
        genBtn.disabled = false;
        return UI.showToast(startRes.error || "Failed to start 3D generation.", true);
      }

      M3DState.activeJobId = startRes.job_id;
      cancelBtn.onclick = () => API.call("cancel_job", startRes.job_id);

      const job = await API.pollJob(startRes.job_id, (j) => {
        progBar.style.width = `${j.progress || 0}%`;
        progMsg.textContent = j.message || "Working...";
        if (j.intermediate_image) {
          M3DState.intermediateImage = j.intermediate_image;
          document.getElementById("m3d-preview-box").innerHTML = renderPreviewContent();
        }
      });

      cancelBtn.style.display = "none";
      genBtn.disabled = false;
      M3DState.activeJobId = null;

      if (job.status === "completed" && job.result?.ok) {
        M3DState.latestOutput = job.result.output;
        if (job.result.intermediate_image) {
          M3DState.intermediateImage = job.result.intermediate_image;
        }
        progBar.style.width = "100%";
        progMsg.textContent = "3D model ready!";
        UI.showToast("3D model generated successfully!");
        render();
      } else {
        progWrap.style.display = "none";
        UI.showToast(job.error || job.result?.error || "3D generation failed.", true);
      }
    };
  }

  window.Model3DStudioView = { render, prefill };
})();
