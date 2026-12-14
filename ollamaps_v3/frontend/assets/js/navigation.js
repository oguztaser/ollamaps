(() => {
  const State = {
    activeTab: "chat",
    chatSubView: "conversation", // conversation | image
    conversations: [],
    activeConversationId: null,
    models: [],
    settings: null,
    hardware: null,
    ollamaOnline: false,
  };

  function initStaticIcons() {
    const bi = document.getElementById("brand-icon");
    if (bi) bi.innerHTML = UI.iconSvg("sparkles", 16);
    const fdlCancel = document.getElementById("fdl-cancel-btn");
    if (fdlCancel) fdlCancel.innerHTML = UI.iconSvg("x", 14);
    document.getElementById("sidebar-toggle").innerHTML = UI.iconSvg("panel-left", 16);
    document.getElementById("new-chat-btn").innerHTML = UI.iconSvg("plus", 15);
    document.getElementById("modal-close").innerHTML = UI.iconSvg("x", 16);
    document.querySelectorAll(".nav-icon[data-icon]").forEach((el) => {
      el.innerHTML = UI.iconSvg(el.getAttribute("data-icon"), 16);
    });
  }

  function renderSidebarConversations() {
    const listEl = document.getElementById("conversation-list");
    if (!listEl) return;
    if (!State.conversations.length) {
      listEl.innerHTML = `<div class="muted-hint" style="padding:8px 6px;">No conversations yet</div>`;
      return;
    }
    listEl.innerHTML = State.conversations
      .map(
        (c) => `
      <div class="history-item ${c.id === State.activeConversationId ? "active" : ""}" data-conv-id="${UI.escapeHtml(c.id)}">
        <span class="history-title" title="${UI.escapeHtml(c.title)}">${UI.escapeHtml(c.title || "New Chat")}</span>
        <button class="history-del" data-del-conv="${UI.escapeHtml(c.id)}" title="Delete conversation">${UI.iconSvg("trash-2", 13)}</button>
      </div>`
      )
      .join("");

    listEl.querySelectorAll("[data-conv-id]").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest("[data-del-conv]")) return;
        State.activeConversationId = row.getAttribute("data-conv-id");
        State.chatSubView = "conversation";
        switchTab("chat");
      });
    });

    listEl.querySelectorAll("[data-del-conv]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const cid = btn.getAttribute("data-del-conv");
        const ok = await UI.confirmDialog({
          title: "Delete Conversation",
          message: "Permanently delete this conversation from your local history?",
          confirmLabel: "Delete",
          danger: true,
        });
        if (!ok) return;
        await API.call("delete_conversation", cid);
        await refreshConversations();
        if (State.activeConversationId === cid) {
          State.activeConversationId = State.conversations[0]?.id || null;
        }
        if (State.activeTab === "chat") window.ChatView.render();
      });
    });
  }

  async function refreshConversations() {
    const res = await API.call("list_conversations");
    if (res && res.ok) {
      State.conversations = res.conversations || [];
      if (!State.activeConversationId && State.conversations.length > 0) {
        State.activeConversationId = State.conversations[0].id;
      }
      renderSidebarConversations();
    }
  }

  async function refreshOverview() {
    const res = await API.call("get_system_overview", false);
    if (res && res.ok) {
      State.ollamaOnline = Boolean(res.ollama_online);
      State.settings = res.settings;
      State.hardware = res.hardware;
      const dot = document.getElementById("ollama-status-dot");
      const txt = document.getElementById("ollama-status-text");
      const hw = document.getElementById("sidebar-hw-text");
      dot.className = `status-dot ${State.ollamaOnline ? "online" : "offline"}`;
      txt.textContent = State.ollamaOnline ? "Ollama Online" : "Ollama Offline";
      const gpu = res.hardware?.gpu || {};
      const ram = res.hardware?.ram || {};
      if (gpu.measured) {
        hw.textContent = `VRAM ${gpu.used_vram_mb}/${gpu.total_vram_mb} MB | RAM ${ram.used_gb}/${ram.total_gb} GB`;
      } else {
        hw.textContent = `RAM ${ram.used_gb || 0}/${ram.total_gb || 0} GB`;
      }
    }
  }

  function switchTab(tab) {
    State.activeTab = tab;
    document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tab);
    });
    const histEl = document.getElementById("sidebar-history");
    if (histEl) histEl.style.display = tab === "chat" ? "flex" : "none";

    if (tab === "apps") window.AppsView.render();
    else if (tab === "chat") window.ChatView.render();
    else if (tab === "video") window.VideoStudioView.render();
    else if (tab === "3d") window.Model3DStudioView.render();
    else if (tab === "settings") window.SettingsView.render();
  }

  window.AppState = State;
  function getModeLabels() {
    const lang = State.settings?.ui?.language || "tr";
    if (lang === "en-US") return { chat: "Chat", agent: "Agent", auto: "Auto" };
    if (lang === "en-GB") return { chat: "Chat", agent: "Tasks", auto: "Auto" };
    return { chat: "Sohbet", agent: "Görev", auto: "Otomatik" };
  }

  window.Nav = {
    initStaticIcons,
    switchTab,
    refreshOverview,
    refreshConversations,
    renderSidebarConversations,
    getModeLabels,
  };
})();
