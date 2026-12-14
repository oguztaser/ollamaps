(() => {
  function formatSpeed(bps) {
    const val = Number(bps || 0);
    if (!val || val <= 0) return { net: "—", dl: "—" };
    const mbps = ((val * 8) / 1000000).toFixed(1);
    const mbs = val >= 1024 * 1024
      ? `${(val / (1024 * 1024)).toFixed(1)} MB/s`
      : `${(val / 1024).toFixed(0)} KB/s`;
    return { net: `${mbps} Mbps`, dl: mbs };
  }

  function showFloatingProgress(repoId) {
    const card = document.getElementById("hf-floating-progress");
    if (!card) return;
    card.style.display = "flex";
    document.getElementById("fdl-pct").textContent = "0%";
    document.getElementById("fdl-bar").style.width = "0%";
    document.getElementById("fdl-model").textContent = repoId;
    document.getElementById("fdl-model").title = repoId;
    document.getElementById("fdl-net-speed").textContent = "İnternet hızı: —";
    document.getElementById("fdl-dl-speed").textContent = "Yüklenme hızı: —";
    const cancelBtn = document.getElementById("fdl-cancel-btn");
    if (cancelBtn) {
      cancelBtn.onclick = () => API.call("hf_cancel_download", repoId);
    }
  }

  function updateFloatingProgress(job, repoId) {
    const card = document.getElementById("hf-floating-progress");
    if (!card) return;
    const pct = Number(job.progress || 0);
    document.getElementById("fdl-pct").textContent = `${pct.toFixed(1)}%`;
    document.getElementById("fdl-bar").style.width = `${Math.min(100, pct)}%`;
    document.getElementById("fdl-model").textContent = job.repo_id || repoId;
    const sp = formatSpeed(job.speed_bps);
    document.getElementById("fdl-net-speed").textContent = `İnternet hızı: ${sp.net}`;
    document.getElementById("fdl-dl-speed").textContent = `Yüklenme hızı: ${sp.dl}`;
  }

  function hideFloatingProgress() {
    const card = document.getElementById("hf-floating-progress");
    if (card) card.style.display = "none";
  }

  function openAuthPrompt(repoId, authUrl, errorMsg, onModelAdded) {
    const targetUrl = authUrl || `https://huggingface.co/${repoId}`;
    UI.openModal({
      title: "Hugging Face İzin / Doğrulama Gerekli",
      bodyHtml: `
        <div class="alert warning" style="margin-bottom:12px;">
          ${UI.iconSvg("alert-triangle", 16)}
          <span>${UI.escapeHtml(errorMsg || `'${repoId}' modeli için Hugging Face erişim izni gerekiyor.`)}</span>
        </div>
        <p style="font-size:13px;color:var(--text-secondary);margin-bottom:12px;">
          1. <strong>Siteye Git</strong> tuşuna basıp Hugging Face sayfasında model koşullarını onaylayın (gerekirse Access Token oluşturun).<br/>
          2. İsteğe bağlı olarak token'ı aşağıya yapıştırın.<br/>
          3. <strong>Bağlandım</strong> tuşuna basın — indirme otomatik olarak yeniden başlayacaktır.
        </p>
        <div style="margin-bottom:8px;">
          <label class="field-label">Hugging Face Token (opsiyonel — CLI girişiniz yoksa)</label>
          <input id="hf-auth-token-input" type="password" class="input mono" placeholder="hf_..." />
        </div>
      `,
      footerButtons: [
        { label: "İptal", className: "btn", onClick: () => UI.closeModal() },
        {
          label: "Siteye Git",
          className: "btn",
          onClick: () => API.call("open_external_url", targetUrl),
        },
        {
          label: "Bağlandım",
          className: "btn btn-primary",
          onClick: async () => {
            const tokEl = document.getElementById("hf-auth-token-input");
            const tok = tokEl ? tokEl.value.trim() : "";
            if (tok) {
              await API.call("hf_set_token", tok);
            }
            UI.closeModal();
            await startHfDownload(repoId, onModelAdded, true);
          },
        },
      ],
    });
  }

  async function importLocalFolder(onModelAdded = null) {
    const dirRes = await API.call("browse_directory", "");
    if (!dirRes || !dirRes.ok) {
      if (dirRes && !dirRes.cancelled && dirRes.error) {
        UI.showToast(dirRes.error, true);
      }
      return null;
    }
    const imp = await API.call("hf_import_local_model", dirRes.path, "");
    if (!imp.ok) {
      UI.showToast(imp.error || "Yerel HF modeli yüklenemedi", true);
      return null;
    }
    UI.showToast(`Yerel model eklendi: ${imp.repo_id}`);
    if (onModelAdded) onModelAdded(imp.repo_id);
    return imp;
  }

  async function startHfDownload(repoId, onModelAdded = null, skipConfirm = false, inlineUi = null) {
    const res = await API.call("hf_download_model", repoId, Boolean(skipConfirm));
    if (!res.ok) {
      if (res.needs_auth) {
        openAuthPrompt(res.repo_id || repoId, res.auth_url, res.error, onModelAdded);
        return;
      }
      if (res.needs_confirmation && res.storage_check) {
        const sp = res.storage_check;
        const msg =
          `Hugging Face İndirme Onayı:\n\n` +
          `Depo: ${repoId}\n` +
          `İndirme boyutu: ${sp.download_gb} GB\n` +
          `Gerekli alan: ${sp.total_required_gb} GB\n` +
          `Boş alan (${sp.drive_root}): ${sp.free_gb} GB`;
        const ok = await UI.confirmDialog({
          title: "Büyük Model İndirme Onayı",
          message: msg,
          confirmLabel: "İndir",
        });
        if (!ok) return;
        return startHfDownload(repoId, onModelAdded, true, inlineUi);
      }
      if (inlineUi?.msgEl) inlineUi.msgEl.textContent = res.error || "İndirme başlatılamadı.";
      UI.showToast(res.error || "İndirme başlatılamadı", true);
      return;
    }

    showFloatingProgress(repoId);
    if (inlineUi?.progWrap) inlineUi.progWrap.style.display = "flex";
    if (inlineUi?.cancelBtn) {
      inlineUi.cancelBtn.style.display = "inline-flex";
      inlineUi.cancelBtn.onclick = () => API.call("hf_cancel_download", repoId);
    }
    if (inlineUi?.startBtn) inlineUi.startBtn.disabled = true;

    const finalJob = await API.pollJob(res.job_id, (j) => {
      updateFloatingProgress(j, repoId);
      if (inlineUi?.msgEl) inlineUi.msgEl.textContent = j.message || j.status;
      if (inlineUi?.barEl) inlineUi.barEl.style.width = `${j.progress || 0}%`;
    }, 450);

    hideFloatingProgress();
    if (inlineUi?.cancelBtn) inlineUi.cancelBtn.style.display = "none";
    if (inlineUi?.startBtn) inlineUi.startBtn.disabled = false;

    if (finalJob.status === "completed") {
      UI.showToast(`Model indirildi ve kaydedildi: ${repoId}`);
      if (onModelAdded) onModelAdded(repoId);
    } else if (finalJob.result && finalJob.result.needs_auth) {
      openAuthPrompt(
        finalJob.result.repo_id || repoId,
        finalJob.result.auth_url,
        finalJob.result.error,
        onModelAdded
      );
    } else {
      UI.showToast(finalJob.error || "İndirme durduruldu", true);
    }
  }

  function openHubModal(defaultTask = "all", onModelAdded = null) {
    UI.openModal({
      title: "Hugging Face Model Hub",
      wide: true,
      bodyHtml: `
        <div class="path-row">
          <input id="hf-search-q" class="input" placeholder="Search Hugging Face (e.g. sdxl-turbo, Wan2.1, LTX-Video, GGUF)..." />
          <select id="hf-search-task" class="select" style="width: 175px;">
            <option value="all" ${defaultTask === "all" ? "selected" : ""}>All Tasks</option>
            <option value="text-to-image" ${defaultTask === "text-to-image" ? "selected" : ""}>Text-to-Image</option>
            <option value="image-to-image" ${defaultTask === "image-to-image" ? "selected" : ""}>Image-to-Image</option>
            <option value="text-to-video" ${defaultTask === "text-to-video" ? "selected" : ""}>Text-to-Video</option>
            <option value="image-to-video" ${defaultTask === "image-to-video" ? "selected" : ""}>Image-to-Video</option>
            <option value="video-to-video" ${defaultTask === "video-to-video" ? "selected" : ""}>Video-to-Video</option>
            <option value="image-to-3d" ${defaultTask === "image-to-3d" ? "selected" : ""}>Image-to-3D</option>
            <option value="text-to-3d" ${defaultTask === "text-to-3d" ? "selected" : ""}>Text-to-3D</option>
            <option value="gguf" ${defaultTask === "gguf" ? "selected" : ""}>GGUF (Ollama)</option>
          </select>
          <button id="hf-search-btn" class="btn btn-primary">${UI.iconSvg("search", 14)} Search</button>
        </div>

        <div class="path-row">
          <input id="hf-direct-repo" class="input" placeholder="Or inspect exact repo ID (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers)" />
          <button id="hf-inspect-btn" class="btn">Inspect Repo</button>
          <button id="hf-import-folder-btn" class="btn">${UI.iconSvg("folder", 14)} Klasör Seç</button>
        </div>

        <div id="hf-hub-results" style="display:flex;flex-direction:column;gap:8px;max-height:360px;overflow-y:auto;">
          <div class="muted-hint">Search Hugging Face, inspect a repo ID, or import an external local HF model folder.</div>
        </div>
        <div id="hf-hub-detail"></div>
      `,
      footerButtons: [{ label: "Close", className: "btn", onClick: () => UI.closeModal() }],
    });

    const runSearch = async () => {
      const q = document.getElementById("hf-search-q").value.trim();
      const task = document.getElementById("hf-search-task").value;
      const box = document.getElementById("hf-hub-results");
      box.innerHTML = `<div class="muted-hint">Searching Hugging Face Hub...</div>`;
      const res = await API.call("hf_search", q, task, 12);
      if (!res.ok) {
        box.innerHTML = `<div class="alert danger">${UI.escapeHtml(res.error)}</div>`;
        return;
      }
      const models = res.models || [];
      if (!models.length) {
        box.innerHTML = `<div class="muted-hint">No matching models found.</div>`;
        return;
      }
      box.innerHTML = models
        .map(
          (m) => `
          <div class="card" style="padding:10px 12px;display:flex;align-items:center;justify-content:space-between;gap:10px;">
            <div style="min-width:0;">
              <div style="font-weight:600;font-size:13px;" class="mono">${UI.escapeHtml(m.repo_id)}</div>
              <div class="muted-hint">
                Task: ${UI.escapeHtml(m.pipeline_tag)} | License: ${UI.escapeHtml(m.license)} | Downloads: ${Number(m.downloads || 0).toLocaleString()}
              </div>
            </div>
            <div style="display:flex;gap:6px;flex-shrink:0;">
              <button class="btn btn-sm" data-hf-inspect="${UI.escapeHtml(m.repo_id)}">Inspect</button>
              ${
                m.is_gguf
                  ? `<button class="btn btn-sm btn-primary" data-hf-pull-gguf="${UI.escapeHtml(m.repo_id)}">Pull to Ollama</button>`
                  : ""
              }
            </div>
          </div>`
        )
        .join("");

      box.querySelectorAll("[data-hf-inspect]").forEach((btn) => {
        btn.onclick = () => inspectRepo(btn.getAttribute("data-hf-inspect"), onModelAdded);
      });
      box.querySelectorAll("[data-hf-pull-gguf]").forEach((btn) => {
        btn.onclick = () => pullGgufToOllama(btn.getAttribute("data-hf-pull-gguf"), onModelAdded);
      });
    };

    document.getElementById("hf-search-btn").onclick = runSearch;
    document.getElementById("hf-search-q").onkeydown = (e) => {
      if (e.key === "Enter") runSearch();
    };
    document.getElementById("hf-inspect-btn").onclick = () => {
      const repo = document.getElementById("hf-direct-repo").value.trim();
      if (repo) inspectRepo(repo, onModelAdded);
    };
    document.getElementById("hf-import-folder-btn").onclick = () => importLocalFolder(onModelAdded);
    runSearch();
  }

  async function inspectRepo(repoId, onModelAdded) {
    const detailEl = document.getElementById("hf-hub-detail");
    if (!detailEl) return;
    detailEl.innerHTML = `<div class="muted-hint">Inspecting repository metadata, file sizes, and pipeline capabilities...</div>`;
    const meta = await API.call("hf_inspect_model", repoId);
    if (!meta.ok) {
      if (meta.needs_auth) {
        openAuthPrompt(meta.repo_id || repoId, meta.auth_url, meta.error, onModelAdded);
      }
      detailEl.innerHTML = `<div class="alert danger">${UI.escapeHtml(meta.error)}</div>`;
      return;
    }
    const caps = meta.capabilities || {};
    const hw = caps.hardware || {};
    const refs = caps.references || {};
    const sp = meta.storage_check || {};
    const tierClass = hw.compatibility_tier === "gpu_native" ? "success" : hw.compatibility_tier === "high_risk" ? "danger" : "warning";

    detailEl.innerHTML = `
      <div class="card" style="background:var(--bg-sidebar);display:flex;flex-direction:column;gap:10px;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;">
          <div>
            <div class="mono" style="font-weight:600;">${UI.escapeHtml(meta.repo_id)}</div>
            <div class="muted-hint">Architecture: ${UI.escapeHtml(meta.architecture)} | Task: ${UI.escapeHtml(meta.pipeline_tag)} | License: ${UI.escapeHtml(meta.license)}</div>
          </div>
          <span class="badge ${tierClass}">${UI.escapeHtml(hw.compatibility_tier || "unknown")}</span>
        </div>
        ${meta.description ? `<div class="muted-hint">${UI.escapeHtml(meta.description.slice(0, 220))}</div>` : ""}
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;font-size:12px;">
          <div><strong>Download Size:</strong> ${meta.total_gb} GB (${meta.file_count} files)</div>
          <div><strong>Required (+10% temp):</strong> ${sp.total_required_gb} GB</div>
          <div><strong>Disk Free (${UI.escapeHtml(sp.drive_root)}):</strong> ${sp.free_gb} GB</div>
          <div><strong>Est. Peak VRAM:</strong> ~${hw.estimated_vram_gb || "?"} GB (est.)</div>
          <div><strong>Est. RAM Needed:</strong> ~${hw.estimated_ram_gb || "?"} GB (est.)</div>
          <div><strong>References:</strong> Text${refs.image_reference ? ", Image" : ""}${refs.video_reference ? ", Video" : ""}</div>
        </div>
        <div class="alert ${sp.sufficient ? (sp.requires_confirmation ? "warning" : "") : "danger"}">
          ${UI.iconSvg("alert-triangle", 15)}
          <span>${UI.escapeHtml(hw.note || "")} ${UI.escapeHtml(sp.warning || "")}</span>
        </div>
        <div id="hf-dl-progress-wrap" style="display:none;flex-direction:column;gap:6px;">
          <div id="hf-dl-msg" class="muted-hint">Preparing download...</div>
          <div class="progress-track"><div id="hf-dl-bar" class="progress-fill" style="width:0%;"></div></div>
        </div>
        <div style="display:flex;gap:8px;justify-content:flex-end;">
          <button id="hf-cancel-dl-btn" class="btn btn-sm" style="display:none;">Cancel Download</button>
          <button id="hf-start-dl-btn" class="btn btn-primary btn-sm" ${!sp.sufficient ? "disabled" : ""}>${UI.iconSvg("download", 13)} Download Model (hf)</button>
        </div>
      </div>
    `;

    document.getElementById("hf-start-dl-btn").onclick = () => {
      startHfDownload(meta.repo_id, onModelAdded, false, {
        progWrap: document.getElementById("hf-dl-progress-wrap"),
        msgEl: document.getElementById("hf-dl-msg"),
        barEl: document.getElementById("hf-dl-bar"),
        cancelBtn: document.getElementById("hf-cancel-dl-btn"),
        startBtn: document.getElementById("hf-start-dl-btn"),
      });
    };
  }

  async function pullGgufToOllama(repoId, onModelAdded) {
    const ok = await UI.confirmDialog({
      title: "Pull HF GGUF into Ollama",
      message: `Pull '${repoId}' into Ollama via 'ollama pull hf.co/${repoId}'?`,
      confirmLabel: "Pull Model",
    });
    if (!ok) return;
    const res = await API.call("pull_hf_gguf", repoId, "");
    if (!res.ok) {
      UI.showToast(res.error, true);
      return;
    }
    UI.showToast(`Pulling ${repoId} into Ollama...`);
    const job = await API.pollJob(res.job_id, (j) => {
      const detailEl = document.getElementById("hf-hub-detail");
      if (detailEl) {
        detailEl.innerHTML = `<div class="card"><div class="muted-hint">${UI.escapeHtml(j.message || "Pulling...")}</div><div class="progress-track" style="margin-top:6px;"><div class="progress-fill" style="width:${j.progress || 0}%;"></div></div></div>`;
      }
    });
    if (job.status === "completed") {
      UI.showToast(`Added hf.co/${repoId} to Ollama`);
      if (onModelAdded) onModelAdded(`hf.co/${repoId}`);
    } else {
      UI.showToast(job.error || "Pull failed", true);
    }
  }

  window.ModelHub = { openHubModal, importLocalFolder, startHfDownload };
})();
