(() => {
  let modelFilterCategory = "all";
  let modelSearchQuery = "";

  const CTX_STOPS = [4096, 8192, 16384, 32768, 65536, 131072, 262144];
  const CTX_LABELS = ["4k", "8k", "16k", "32k", "64k", "128k", "256k"];

  function ctxToStopIndex(val) {
    let bestIdx = 2;
    let bestDiff = Infinity;
    CTX_STOPS.forEach((s, idx) => {
      const d = Math.abs(s - Number(val || 16384));
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }

  async function render() {
    const canvas = document.getElementById("main-canvas");
    canvas.dataset.tabReady = "";
    canvas.innerHTML = `
      <header class="page-header"><h1 class="page-title">Settings</h1></header>
      <div class="page-body"><div class="centered-col"><div class="muted-hint">Loading settings & hardware monitor...</div></div></div>
    `;
    const [setRes, hwRes, modelsRes, agentRes] = await Promise.all([
      API.call("get_settings"),
      API.call("get_hardware_snapshot", false),
      API.call("list_models", modelFilterCategory, modelSearchQuery),
      API.call("get_agent_status"),
    ]);
    if (AppState.activeTab !== "settings") return;

    const s = setRes.settings || {};
    const hw = hwRes.hardware || {};
    const gpu = hw.gpu || {};
    const ram = hw.ram || {};
    const disk = hw.disk || {};
    const stor = hw.storage || {};
    const models = modelsRes.models || [];
    const ctxIdx = ctxToStopIndex(s.chat?.context_length);
    const uiLang = s.ui?.language || "tr";
    const adkInstalled = Boolean(agentRes?.google_adk_installed && agentRes?.litellm_installed);

    canvas.innerHTML = `
      <header class="page-header">
        <h1 class="page-title">Settings</h1>
        <button id="settings-reset-btn" class="btn btn-sm">Reset to defaults</button>
      </header>
      <div class="page-body">
        <div class="centered-col">
          <div class="settings-list">

            <div class="settings-section-title">Language & Agent Mode</div>

            <div class="card" style="display:flex;flex-direction:column;gap:10px;">
              <div class="param-grid">
                <div>
                  <label class="field-label">Interface & Mode Labels Language</label>
                  <select id="set-ui-lang" class="select">
                    <option value="tr" ${uiLang === "tr" ? "selected" : ""}>Türkçe (Sohbet / Görev / Otomatik)</option>
                    <option value="en-US" ${uiLang === "en-US" ? "selected" : ""}>English (US) (Chat / Agent / Auto)</option>
                    <option value="en-GB" ${uiLang === "en-GB" ? "selected" : ""}>English (UK) (Chat / Tasks / Auto)</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Google ADK (Open-Source Agent)</label>
                  <div style="display:flex;align-items:center;gap:8px;margin-top:4px;">
                    <span class="badge ${adkInstalled ? "success" : ""}">${adkInstalled ? "google-adk active" : "Built-in Ollama fallback"}</span>
                    <button id="set-install-adk-btn" class="btn btn-sm">${adkInstalled ? "Update Google ADK" : "Install Google ADK"}</button>
                  </div>
                </div>
              </div>
              <div id="set-adk-log" class="muted-hint" style="display:none;"></div>
            </div>

            <div class="settings-section-title">Cloud & Network</div>

            <div class="setting-row">
              <div class="setting-row-left">
                <span class="setting-icon">${UI.iconSvg("cloud", 18)}</span>
                <div>
                  <div class="setting-title">Cloud</div>
                  <p class="setting-desc">Enable web search in Chat using live search results.</p>
                </div>
              </div>
              <label class="switch">
                <input id="set-web-search" type="checkbox" ${s.cloud?.web_search_enabled ? "checked" : ""} />
                <span class="switch-slider"></span>
              </label>
            </div>

            <div>
              <div class="setting-row">
                <div class="setting-row-left">
                  <span class="setting-icon">${UI.iconSvg("wifi", 18)}</span>
                  <div>
                    <div class="setting-title">Expose Ollama/Ollamaps to the Network</div>
                    <p class="setting-desc">Allow other devices or services to access Ollama/Ollamaps.</p>
                  </div>
                </div>
                <label class="switch">
                  <input id="set-net-expose" type="checkbox" ${s.network?.expose_to_network ? "checked" : ""} />
                  <span class="switch-slider"></span>
                </label>
              </div>
              <div id="set-net-details" class="setting-control-block" style="padding-left:30px;">
                <div class="param-grid">
                  <div>
                    <label class="field-label">Bind Host</label>
                    <input id="set-net-host" class="input mono" value="${UI.escapeHtml(s.network?.expose_to_network ? (s.network?.host || "0.0.0.0") : "127.0.0.1")}" ${s.network?.expose_to_network ? "" : "disabled"} />
                  </div>
                  <div>
                    <label class="field-label">Port</label>
                    <input id="set-net-port" type="number" class="input mono" value="${s.network?.port || 11434}" />
                  </div>
                </div>
                <div>
                  <label class="field-label">Allowed Origins (OLLAMA_ORIGINS)</label>
                  <div class="path-row">
                    <input id="set-net-origins" class="input mono" placeholder="e.g. http://192.168.1.* or *" value="${UI.escapeHtml(s.network?.allowed_origins || "")}" />
                    <button id="set-net-apply" class="btn btn-sm">Apply</button>
                  </div>
                </div>
                ${
                  s.network?.expose_to_network
                    ? `<div class="alert warning">${UI.iconSvg("alert-triangle", 15)}<span>Security Warning: Exposing Ollama to LAN allows any device on your network to query local models without authentication.</span></div>`
                    : ""
                }
              </div>
            </div>

            <div class="settings-section-title">Storage & Context</div>

            <div>
              <div class="setting-row">
                <div class="setting-row-left">
                  <span class="setting-icon">${UI.iconSvg("folder", 18)}</span>
                  <div>
                    <div class="setting-title">Model location</div>
                    <p class="setting-desc">Location where Ollama models are stored (respects OLLAMA_MODELS; never moves files silently).</p>
                  </div>
                </div>
              </div>
              <div class="setting-control-block" style="padding-left:30px;">
                <div class="path-row">
                  <input id="set-model-loc" class="input mono" value="${UI.escapeHtml(s.storage?.ollama_models_dir || "")}" />
                  <button id="set-model-browse" class="btn">${UI.iconSvg("folder", 14)} Browse</button>
                </div>
                <div class="muted-hint">
                  HF Models: <span class="mono">${UI.escapeHtml(s.storage?.hf_models_dir || "")}</span> |
                  HF Cache: <span class="mono">${UI.escapeHtml(s.storage?.hf_cache_dir || "")}</span>
                </div>
              </div>
            </div>

            <div>
              <div class="setting-row">
                <div class="setting-row-left">
                  <span class="setting-icon">${UI.iconSvg("sliders", 18)}</span>
                  <div>
                    <div class="setting-title">Context length (<span id="set-ctx-readout">${CTX_LABELS[ctxIdx]}</span>)</div>
                    <p class="setting-desc">Context length determines how much of your conversation local LLMs can remember and use to generate responses.</p>
                  </div>
                </div>
              </div>
              <div class="setting-control-block" style="padding-left:30px;">
                <input id="set-ctx-slider" type="range" min="0" max="6" step="1" value="${ctxIdx}" style="width:100%;" />
                <div class="slider-ticks">
                  ${CTX_LABELS.map((l) => `<span>${l}</span>`).join("")}
                </div>
                <div id="set-ctx-warn" class="alert warning" style="${CTX_STOPS[ctxIdx] >= 32768 ? "" : "display:none;"}">
                  ${UI.iconSvg("alert-triangle", 15)}
                  <span>Contexts >= 32k significantly increase KV-cache VRAM/RAM usage on 6 GB VRAM / 24 GB RAM systems. Each model's native context limit is still respected.</span>
                </div>
              </div>
            </div>

            <div class="settings-section-title">Default Image & Video Settings</div>

            <div class="card" style="display:flex;flex-direction:column;gap:10px;">
              <div style="display:flex;align-items:center;gap:8px;font-weight:600;">${UI.iconSvg("image", 16)} Image Generation Defaults</div>
              <div class="param-grid">
                <div>
                  <label class="field-label">Default Image Model</label>
                  <input id="set-img-model" class="input mono" value="${UI.escapeHtml(s.image?.default_model || "")}" />
                </div>
                <div>
                  <label class="field-label">Default CPU Offload</label>
                  <select id="set-img-offload" class="select">
                    <option value="model" ${s.image?.cpu_offload === "model" ? "selected" : ""}>Model CPU Offload</option>
                    <option value="sequential" ${s.image?.cpu_offload === "sequential" ? "selected" : ""}>Sequential CPU Offload</option>
                    <option value="none" ${s.image?.cpu_offload === "none" ? "selected" : ""}>Full GPU</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Precision</label>
                  <select id="set-img-prec" class="select">
                    <option value="fp16" ${s.image?.precision === "fp16" ? "selected" : ""}>FP16</option>
                    <option value="bf16" ${s.image?.precision === "bf16" ? "selected" : ""}>BF16</option>
                    <option value="fp32" ${s.image?.precision === "fp32" ? "selected" : ""}>FP32</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">GPU Memory Budget (GB)</label>
                  <input id="set-img-budget" type="number" step="0.5" min="1" max="24" class="input" value="${s.image?.gpu_memory_budget_gb ?? 4.5}" />
                </div>
              </div>
            </div>

            <div class="card" style="display:flex;flex-direction:column;gap:10px;">
              <div style="display:flex;align-items:center;gap:8px;font-weight:600;">${UI.iconSvg("video", 16)} Video Studio Defaults</div>
              <div class="param-grid">
                <div>
                  <label class="field-label">Default Video Model</label>
                  <input id="set-vid-model" class="input mono" value="${UI.escapeHtml(s.video?.default_model || "")}" />
                </div>
                <div>
                  <label class="field-label">Default CPU Offload</label>
                  <select id="set-vid-offload" class="select">
                    <option value="sequential" ${s.video?.cpu_offload === "sequential" ? "selected" : ""}>Sequential CPU Offload</option>
                    <option value="model" ${s.video?.cpu_offload === "model" ? "selected" : ""}>Model CPU Offload</option>
                    <option value="none" ${s.video?.cpu_offload === "none" ? "selected" : ""}>Full GPU</option>
                  </select>
                </div>
                <div>
                  <label class="field-label">Default FPS</label>
                  <input id="set-vid-fps" type="number" min="4" max="60" class="input" value="${s.video?.fps ?? 16}" />
                </div>
                <div>
                  <label class="field-label">Default Steps</label>
                  <input id="set-vid-steps" type="number" min="1" max="80" class="input" value="${s.video?.steps ?? 15}" />
                </div>
              </div>
            </div>

            <div class="settings-section-title">Unified Model Manager</div>

            <div class="card" style="display:flex;flex-direction:column;gap:12px;">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <div class="segmented">
                  <button class="segmented-btn ${modelFilterCategory === "all" ? "active" : ""}" data-mcat="all">All</button>
                  <button class="segmented-btn ${modelFilterCategory === "ollama" ? "active" : ""}" data-mcat="ollama">Ollama LLMs</button>
                  <button class="segmented-btn ${modelFilterCategory === "hf_gguf" ? "active" : ""}" data-mcat="hf_gguf">HF GGUF</button>
                  <button class="segmented-btn ${modelFilterCategory === "image" ? "active" : ""}" data-mcat="image">Image</button>
                  <button class="segmented-btn ${modelFilterCategory === "video" ? "active" : ""}" data-mcat="video">Video</button>
                </div>
                <div style="display:flex;gap:6px;flex-wrap:wrap;">
                  <button id="set-import-hf-dir" class="btn btn-sm">${UI.iconSvg("folder", 13)} Klasör Seç (Yerel HF)</button>
                  <button id="set-open-hub" class="btn btn-sm btn-primary">${UI.iconSvg("search", 13)} HF Model Hub</button>
                </div>
              </div>
              <div class="path-row">
                <input id="set-model-search" class="input" placeholder="Filter models..." value="${UI.escapeHtml(modelSearchQuery)}" />
              </div>
              <div id="set-models-list" style="display:flex;flex-direction:column;gap:8px;">
                ${renderModelsList(models)}
              </div>
            </div>

            <div class="settings-section-title">Hardware Monitor</div>

            <div class="hw-grid">
              <div class="card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong>GPU</strong>
                  <span class="badge">${UI.escapeHtml(gpu.measurement_source || "measured")}</span>
                </div>
                <div style="margin-top:6px;font-size:13px;">${UI.escapeHtml(gpu.name || "Unknown")}</div>
                <div class="muted-hint" style="margin-top:4px;">
                  VRAM: ${gpu.used_vram_mb || 0} MB used / ${gpu.free_vram_mb || 0} MB free / ${gpu.total_vram_mb || 0} MB total
                </div>
              </div>
              <div class="card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong>System RAM</strong>
                  <span class="badge">measured (${ram.measurement_source || "psutil"})</span>
                </div>
                <div style="margin-top:6px;font-size:13px;">${ram.used_gb || 0} GB used (${ram.percent || 0}%)</div>
                <div class="muted-hint" style="margin-top:4px;">Available: ${ram.available_gb || 0} GB / Total: ${ram.total_gb || 0} GB</div>
              </div>
              <div class="card">
                <strong>Disk Space (${UI.escapeHtml(disk.path || "C:\\")})</strong>
                <div style="margin-top:6px;font-size:13px;">Free: ${disk.free_gb || 0} GB / ${disk.total_gb || 0} GB</div>
                <div class="muted-hint" style="margin-top:4px;">Used: ${disk.used_gb || 0} GB</div>
              </div>
              <div class="card">
                <strong>AI Model Storage (Measured)</strong>
                <div class="muted-hint" style="margin-top:6px;">
                  Ollama: ${stor.ollama_models?.gb ?? 0} GB | HF Cache: ${stor.hf_cache?.gb ?? 0} GB | HF Models: ${stor.hf_models?.gb ?? 0} GB
                </div>
                <div class="muted-hint" style="margin-top:2px;">
                  Images: ${stor.generated_images?.gb ?? 0} GB | Videos: ${stor.generated_videos?.gb ?? 0} GB
                </div>
              </div>
            </div>

          </div>
        </div>
      </div>
    `;

    bindEvents();
    canvas.dataset.tabReady = "settings";
  }

  function renderModelsList(models) {
    if (!models.length) return `<div class="muted-hint">No models match this filter.</div>`;
    return models
      .map((m) => {
        const isOllama = m.backend === "ollama";
        const statusBadge =
          m.status === "useful"
            ? `<span class="badge success">Useful</span>`
            : m.status === "useless"
            ? `<span class="badge danger">Useless</span>`
            : `<span class="badge success">Downloaded</span>`;
        const sizeStr = m.size_bytes ? UI.formatBytes(m.size_bytes) : "—";
        return `
          <div style="border:1px solid var(--border-subtle);border-radius:10px;padding:10px 12px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
            <div style="min-width:0;flex:1;">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <span class="mono" style="font-weight:600;font-size:12.5px;">${UI.escapeHtml(m.name)}</span>
                <span class="badge">${UI.escapeHtml(m.category)}</span>
                ${statusBadge}
                <span class="muted-hint">${sizeStr}</span>
              </div>
              <div class="muted-hint" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${UI.escapeHtml(m.location || "")}</div>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              ${
                isOllama && m.status === "useful"
                  ? `<button class="btn btn-sm" data-m-useless="${UI.escapeHtml(m.id)}">Make Useless</button>
                     <button class="btn btn-sm" data-m-inst="${UI.escapeHtml(m.id)}">${UI.iconSvg("edit-3", 12)} Instructions</button>`
                  : isOllama && m.status === "useless"
                  ? `<button class="btn btn-sm" data-m-useful="${UI.escapeHtml(m.id)}">Make Useful</button>`
                  : ""
              }
              ${
                m.location && m.location !== "ollama-api"
                  ? `<button class="btn btn-sm" data-m-open="${UI.escapeHtml(m.location)}">${UI.iconSvg("folder", 12)} Folder</button>`
                  : ""
              }
              <button class="btn btn-sm btn-danger" data-m-del="${UI.escapeHtml(m.id)}" data-m-backend="${UI.escapeHtml(m.backend)}" data-m-path="${UI.escapeHtml(m.location || "")}">${UI.iconSvg("trash-2", 12)}</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function bindEvents() {
    document.getElementById("settings-reset-btn").onclick = async () => {
      const ok = await UI.confirmDialog({
        title: "Reset Settings",
        message: "Reset all Ollamaps V3 settings to their defaults? Existing models and files will not be deleted.",
        confirmLabel: "Reset",
      });
      if (!ok) return;
      await API.call("reset_settings");
      UI.showToast("Settings reset to defaults");
      render();
    };

    document.getElementById("set-web-search").onchange = async (e) => {
      await API.call("update_settings", { cloud: { web_search_enabled: e.target.checked } });
      UI.showToast(e.target.checked ? "Web search enabled" : "Web search disabled");
    };

    document.getElementById("set-net-expose").onchange = async (e) => {
      const expose = e.target.checked;
      await API.call("update_settings", {
        network: { expose_to_network: expose, host: expose ? "0.0.0.0" : "127.0.0.1" },
      });
      render();
    };

    document.getElementById("set-net-apply").onclick = async () => {
      await API.call("update_settings", {
        network: {
          expose_to_network: document.getElementById("set-net-expose").checked,
          host: document.getElementById("set-net-host").value.trim() || "127.0.0.1",
          port: Number(document.getElementById("set-net-port").value || 11434),
          allowed_origins: document.getElementById("set-net-origins").value.trim(),
        },
      });
      const r = await API.call("apply_network_config");
      UI.showToast(r.message || "Applied network configuration");
    };

    document.getElementById("set-model-browse").onclick = async () => {
      const current = document.getElementById("set-model-loc").value;
      const picked = await API.call("browse_directory", current);
      if (picked.ok) {
        const val = await API.call("validate_model_location", picked.path);
        if (!val.valid) return UI.showToast(val.error, true);
        await API.call("update_settings", { storage: { ollama_models_dir: picked.path } });
        UI.showToast("Updated model directory path");
        render();
      }
    };

    const ctxSlider = document.getElementById("set-ctx-slider");
    ctxSlider.oninput = (e) => {
      const idx = Number(e.target.value);
      document.getElementById("set-ctx-readout").textContent = CTX_LABELS[idx];
      document.getElementById("set-ctx-warn").style.display = CTX_STOPS[idx] >= 32768 ? "flex" : "none";
    };
    ctxSlider.onchange = async (e) => {
      const idx = Number(e.target.value);
      await API.call("update_settings", { chat: { context_length: CTX_STOPS[idx] } });
      UI.showToast(`Context length set to ${CTX_LABELS[idx]}`);
    };

    const saveDefaults = async () => {
      await API.call("update_settings", {
        image: {
          default_model: document.getElementById("set-img-model").value.trim(),
          cpu_offload: document.getElementById("set-img-offload").value,
          precision: document.getElementById("set-img-prec").value,
          gpu_memory_budget_gb: Number(document.getElementById("set-img-budget").value),
        },
        video: {
          default_model: document.getElementById("set-vid-model").value.trim(),
          cpu_offload: document.getElementById("set-vid-offload").value,
          fps: Number(document.getElementById("set-vid-fps").value),
          steps: Number(document.getElementById("set-vid-steps").value),
        },
      });
      UI.showToast("Saved default generation settings");
    };
    ["set-img-model", "set-img-offload", "set-img-prec", "set-img-budget", "set-vid-model", "set-vid-offload", "set-vid-fps", "set-vid-steps"].forEach((id) => {
      document.getElementById(id).onchange = saveDefaults;
    });

    document.querySelectorAll("[data-mcat]").forEach((btn) => {
      btn.onclick = () => {
        modelFilterCategory = btn.getAttribute("data-mcat");
        render();
      };
    });
    document.getElementById("set-model-search").oninput = async (e) => {
      modelSearchQuery = e.target.value;
      const res = await API.call("list_models", modelFilterCategory, modelSearchQuery);
      document.getElementById("set-models-list").innerHTML = renderModelsList(res.models || []);
      bindModelRowButtons();
    };
    document.getElementById("set-ui-lang").onchange = async (e) => {
      const lang = e.target.value;
      await API.call("update_settings", { ui: { language: lang } });
      await Nav.refreshOverview();
      UI.showToast("Language updated");
    };
    document.getElementById("set-install-adk-btn").onclick = async () => {
      const logEl = document.getElementById("set-adk-log");
      logEl.style.display = "block";
      logEl.textContent = "Installing google-adk & litellm...";
      const r = await API.call("install_google_adk");
      if (!r.ok) return UI.showToast(r.error || "Failed to start install", true);
      const job = await API.pollJob(r.job_id, (j) => {
        logEl.textContent = j.message || "Installing...";
      });
      if (job.status === "completed") {
        UI.showToast("Google ADK installed!");
        render();
      } else {
        UI.showToast(job.error || "ADK installation failed", true);
      }
    };
    document.getElementById("set-import-hf-dir").onclick = () => ModelHub.importLocalFolder(() => render());
    document.getElementById("set-open-hub").onclick = () => ModelHub.openHubModal("all", () => render());
    bindModelRowButtons();
  }

  function bindModelRowButtons() {
    document.querySelectorAll("[data-m-useless]").forEach((b) => {
      b.onclick = async () => {
        const r = await API.call("make_model_useless", b.getAttribute("data-m-useless"));
        UI.showToast(r.message, !r.ok);
        render();
      };
    });
    document.querySelectorAll("[data-m-useful]").forEach((b) => {
      b.onclick = async () => {
        const r = await API.call("make_model_useful", b.getAttribute("data-m-useful"));
        UI.showToast(r.message, !r.ok);
        render();
      };
    });
    document.querySelectorAll("[data-m-open]").forEach((b) => {
      b.onclick = async () => {
        const r = await API.call("open_model_directory", b.getAttribute("data-m-open"));
        if (!r.ok) UI.showToast(r.error, true);
      };
    });
    document.querySelectorAll("[data-m-inst]").forEach((b) => {
      b.onclick = async () => {
        const name = b.getAttribute("data-m-inst");
        const det = await API.call("get_ollama_model_details", name);
        const curSys = det.details?.system_prompt || "";
        UI.openModal({
          title: `Edit Instructions: ${name}`,
          bodyHtml: `
            <div>
              <label class="field-label">System Prompt (Instructions)</label>
              <textarea id="inst-text" class="textarea" rows="6">${UI.escapeHtml(curSys)}</textarea>
            </div>
            <div>
              <label class="field-label">Target Model Name (leave unchanged to overwrite)</label>
              <input id="inst-target" class="input mono" value="${UI.escapeHtml(name)}" />
            </div>
          `,
          footerButtons: [
            { label: "Cancel", className: "btn", onClick: () => UI.closeModal() },
            {
              label: "Save Instructions",
              className: "btn btn-primary",
              onClick: async () => {
                const txt = document.getElementById("inst-text").value;
                const tgt = document.getElementById("inst-target").value.trim();
                const r = await API.call("update_model_instructions", name, txt, tgt);
                UI.closeModal();
                UI.showToast(r.message, !r.ok);
                render();
              },
            },
          ],
        });
      };
    });
    document.querySelectorAll("[data-m-del]").forEach((b) => {
      b.onclick = async () => {
        const name = b.getAttribute("data-m-del");
        const backend = b.getAttribute("data-m-backend");
        const path = b.getAttribute("data-m-path");
        const ok = await UI.confirmDialog({
          title: "Delete Model",
          message: `Permanently delete '${name}' from disk? This cannot be undone.`,
          confirmLabel: "Delete",
          danger: true,
        });
        if (!ok) return;
        const r = await API.call("delete_model", backend, name, path);
        UI.showToast(r.message || r.error, !r.ok);
        render();
      };
    });
  }

  window.SettingsView = { render };
})();
