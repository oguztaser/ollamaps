(() => {
  async function render() {
    const canvas = document.getElementById("main-canvas");
    canvas.innerHTML = `
      <header class="page-header">
        <h1 class="page-title">Apps</h1>
        <button id="apps-refresh-btn" class="btn btn-sm">${UI.iconSvg("refresh-cw", 13)} Refresh</button>
      </header>
      <div class="page-body">
        <div class="centered-col wide">
          <div class="apps-section-label">Apps</div>
          <div id="apps-grid" class="apps-grid">
            <div class="muted-hint">Detecting installed applications...</div>
          </div>

          <div class="card" style="margin-top: 20px;">
            <div class="field-label">Install Custom NPM AI CLI Package</div>
            <div class="path-row">
              <input id="custom-npm-input" class="input" placeholder="e.g. openclaude or @scope/package" />
              <button id="custom-npm-btn" class="btn btn-primary">${UI.iconSvg("download", 14)} Install</button>
            </div>
            <div class="muted-hint" style="margin-top:6px;">Uses global <code>npm install -g</code> after confirmation.</div>
          </div>
        </div>
      </div>
    `;

    document.getElementById("apps-refresh-btn").onclick = loadApps;
    document.getElementById("custom-npm-btn").onclick = async () => {
      const pkg = document.getElementById("custom-npm-input").value.trim();
      if (!pkg) return;
      const ok = await UI.confirmDialog({
        title: "Install NPM Package",
        message: `Run global install:\nnpm install -g ${pkg}`,
        confirmLabel: "Install",
      });
      if (!ok) return;
      const res = await API.call("install_custom_npm", pkg);
      UI.showToast(res.ok ? res.message : res.error, !res.ok);
      loadApps();
    };

    await loadApps();
    canvas.dataset.tabReady = "apps";
  }

  async function loadApps() {
    const grid = document.getElementById("apps-grid");
    const res = await API.call("list_apps");
    if (!res || !res.ok) {
      grid.innerHTML = `<div class="alert danger">${UI.escapeHtml(res?.error || "Failed to load apps.")}</div>`;
      return;
    }
    const apps = res.apps || [];
    grid.innerHTML = apps
      .map((app) => {
        const badge = app.installed
          ? `<span class="badge success">Installed</span>`
          : `<span class="badge">Not installed</span>`;
        const pathLine = app.installed
          ? `<div class="app-path" title="${UI.escapeHtml(app.executable_path)}">${UI.escapeHtml(app.executable_path)}</div>`
          : `<div class="app-path">${UI.escapeHtml(app.install_command || "Built-in")}</div>`;

        return `
          <div class="app-card" data-app-id="${UI.escapeHtml(app.id)}">
            <div class="app-card-top">
              <div class="app-identity">
                <div class="app-icon-box">${UI.iconSvg(app.icon, 16)}</div>
                <div>
                  <div class="app-name">${UI.escapeHtml(app.name)}</div>
                  <div class="muted-hint">${UI.escapeHtml(app.category)}</div>
                </div>
              </div>
              ${badge}
            </div>
            <p class="app-desc">${UI.escapeHtml(app.description)}</p>
            ${pathLine}
            <div class="app-actions">
              ${
                app.installed
                  ? `<button class="btn btn-sm btn-primary" data-launch="${UI.escapeHtml(app.id)}">${UI.iconSvg("play", 12)} Launch</button>`
                  : app.can_install
                  ? `<button class="btn btn-sm" data-install="${UI.escapeHtml(app.id)}">${UI.iconSvg("download", 12)} Install</button>`
                  : ""
              }
              <button class="btn btn-sm" data-copy-cmd="${UI.escapeHtml(app.launch_command)}">${UI.iconSvg("copy", 12)} Copy Command</button>
            </div>
          </div>
        `;
      })
      .join("");

    grid.querySelectorAll("[data-launch]").forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.getAttribute("data-launch");
        const r = await API.call("launch_app", id);
        UI.showToast(r.ok ? r.message : r.error, !r.ok);
      };
    });

    grid.querySelectorAll("[data-copy-cmd]").forEach((btn) => {
      btn.onclick = () => UI.copyText(btn.getAttribute("data-copy-cmd"));
    });

    grid.querySelectorAll("[data-install]").forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.getAttribute("data-install");
        const app = apps.find((a) => a.id === id);
        if (!app) return;
        const confirmed = await UI.confirmDialog({
          title: `Install ${app.name}`,
          message: `Install ${app.name} using official command?\n\n${app.install_command}`,
          confirmLabel: "Install Now",
        });
        if (!confirmed) return;

        UI.openModal({
          title: `Installing ${app.name}...`,
          bodyHtml: `
            <div id="app-install-status" class="muted-hint">Starting installation...</div>
            <pre id="app-install-log" style="background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:8px;padding:10px;max-height:260px;overflow:auto;font-size:12px;margin:0;"></pre>
          `,
          footerButtons: [{ label: "Close", className: "btn", onClick: () => UI.closeModal() }],
        });

        const startRes = await API.call("install_app", id);
        if (!startRes.ok) {
          document.getElementById("app-install-status").textContent = startRes.error;
          return;
        }
        const job = await API.pollJob(startRes.job_id, (j) => {
          const logEl = document.getElementById("app-install-log");
          const stEl = document.getElementById("app-install-status");
          if (stEl) stEl.textContent = j.message || j.status;
          if (logEl && Array.isArray(j.logs)) {
            logEl.textContent = j.logs.join("\n");
            logEl.scrollTop = logEl.scrollHeight;
          }
        });
        const stEl = document.getElementById("app-install-status");
        if (stEl) {
          stEl.textContent = job.status === "completed" ? `Installed ${app.name} successfully.` : `Failed: ${job.error}`;
        }
        await loadApps();
      };
    });
  }

  window.AppsView = { render };
})();
