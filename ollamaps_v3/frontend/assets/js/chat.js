(() => {
  const ChatState = {
    selectedModel: "",
    chatMode: "chat",
    streamingJobId: null,
    streamingText: "",
    webSearchToggle: false,
    attachedFiles: [],   // { name, content }
    attachedImages: [],  // { name, data_url }
    intentDraft: null,   // { intent, originalPrompt, enhancedPrompt, enhancerModel, enhancementEnabled, targetModel, loading, generatedOutput }
  };

  let _renderSeq = 0;

  async function render() {
    const mySeq = ++_renderSeq;
    const canvas = document.getElementById("main-canvas");
    canvas.dataset.tabReady = "";
    canvas.innerHTML = `
      <header class="page-header bordered">
        <div style="display:flex;align-items:center;gap:14px;">
          <h1 class="page-title">Chat</h1>
          <div class="segmented">
            <button class="segmented-btn ${AppState.chatSubView === "conversation" ? "active" : ""}" data-chat-sub="conversation">Conversation</button>
            <button class="segmented-btn ${AppState.chatSubView === "image" ? "active" : ""}" data-chat-sub="image">Image Studio</button>
          </div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button id="chat-open-hub-btn" class="btn btn-sm">${UI.iconSvg("search", 13)} HF Model Hub</button>
        </div>
      </header>
      <div id="chat-sub-container" class="chat-layout"><div class="page-body"><div class="muted-hint">Loading...</div></div></div>
    `;

    document.querySelectorAll("[data-chat-sub]").forEach((btn) => {
      btn.onclick = () => {
        AppState.chatSubView = btn.getAttribute("data-chat-sub");
        render();
      };
    });
    document.getElementById("chat-open-hub-btn").onclick = () => ModelHub.openHubModal("all", (newId) => { if (newId && (newId.startsWith("hf.co/") || !newId.includes("/"))) ChatState.selectedModel = newId; render(); });

    const subEl = document.getElementById("chat-sub-container");
    if (AppState.chatSubView === "image") {
      await window.ImageStudioView.renderInto(subEl);
      if (mySeq !== _renderSeq || AppState.activeTab !== "chat") return;
      canvas.dataset.tabReady = "image";
      return;
    }

    const [ollamaRes, convsRes, sysRes] = await Promise.all([
      API.call("list_models", "ollama", ""),
      API.call("list_conversations"),
      API.call("get_system_overview", false),
    ]);
    if (mySeq !== _renderSeq || AppState.activeTab !== "chat" || AppState.chatSubView !== "conversation") return;

    AppState.conversations = convsRes.conversations || [];
    Nav.renderSidebarConversations();

    const ollamaModels = (ollamaRes.models || []).filter((m) => m.status === "useful");
    const imageModels = [];
    const videoModels = [];
    const cloudEnabled = Boolean(sysRes.settings?.cloud?.web_search_enabled);

    if (!ChatState.selectedModel && ollamaModels.length) {
      ChatState.selectedModel = sysRes.settings?.chat?.default_model || ollamaModels[0].id;
    }

    renderConversationView(subEl, ollamaModels, imageModels, videoModels, cloudEnabled);
    canvas.dataset.tabReady = "chat";
  }

  function renderConversationView(container, ollamaModels, imageModels, videoModels, cloudEnabled) {
    const activeConv = AppState.conversations.find((c) => c.id === AppState.activeConversationId) || null;
    const messages = activeConv?.messages || [];
    const isEmpty = messages.length === 0 && !ChatState.streamingJobId && !ChatState.intentDraft;

    const modelOptionsHtml = ollamaModels.length
      ? ollamaModels
          .map(
            (m) =>
              `<option value="${UI.escapeHtml(m.id)}" ${m.id === ChatState.selectedModel ? "selected" : ""}>${UI.escapeHtml(m.id)}</option>`
          )
          .join("")
      : `<option value="">No active Ollama models</option>`;

    const composerHtml = `
      <div class="composer-wrap">
        <div id="chat-attach-chips" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          ${ChatState.attachedFiles
            .map(
              (f, idx) =>
                `<span class="badge">${UI.iconSvg("file-text", 12)} ${UI.escapeHtml(f.name)} <button data-rm-file="${idx}" style="border:none;background:none;padding:0;display:inline-flex;">${UI.iconSvg("x", 11)}</button></span>`
            )
            .join("")}
          ${ChatState.attachedImages
            .map(
              (im, idx) =>
                `<span class="badge">${UI.iconSvg("image", 12)} ${UI.escapeHtml(im.name)} <button data-rm-img="${idx}" style="border:none;background:none;padding:0;display:inline-flex;">${UI.iconSvg("x", 11)}</button></span>`
            )
            .join("")}
        </div>
        <div class="composer-box">
          <textarea id="chat-input" class="composer-input" rows="1" placeholder="Send a message (or describe an image/video to generate)..."></textarea>
          <div class="composer-toolbar">
            <div class="composer-left" style="gap:6px;flex-wrap:wrap;">
              <button id="chat-attach-btn" class="composer-circle-btn" title="Attach file or image">${UI.iconSvg("plus", 15)}</button>
              <input id="chat-hidden-file" type="file" multiple accept=".txt,.md,.json,.py,.csv,.log,.png,.jpg,.jpeg,.webp" style="display:none;" />
              <button id="chat-web-btn" class="composer-circle-btn ${ChatState.webSearchToggle && cloudEnabled ? "active" : ""}" title="${cloudEnabled ? "Toggle web search for this prompt" : "Enable Web Search in Settings -> Cloud first"}" ${!cloudEnabled ? "disabled" : ""}>
                ${UI.iconSvg("globe", 15)}
              </button>
              <div class="mode-segmented" role="group" aria-label="Chat mode">
                <button type="button" class="mode-seg-btn ${ChatState.chatMode === "chat" ? "active" : ""}" data-chat-mode="chat">${UI.escapeHtml(Nav.getModeLabels().chat)}</button>
                <button type="button" class="mode-seg-btn ${ChatState.chatMode === "agent" ? "active" : ""}" data-chat-mode="agent">${UI.escapeHtml(Nav.getModeLabels().agent)}</button>
                <button type="button" class="mode-seg-btn ${ChatState.chatMode === "auto" ? "active" : ""}" data-chat-mode="auto">${UI.escapeHtml(Nav.getModeLabels().auto)}</button>
              </div>
            </div>
            <div class="composer-right">
              <select id="chat-model-select" class="model-pill-select">${modelOptionsHtml}</select>
              ${
                ChatState.streamingJobId
                  ? `<button id="chat-stop-btn" class="composer-send-btn" title="Stop streaming">${UI.iconSvg("square", 13)}</button>`
                  : `<button id="chat-send-btn" class="composer-send-btn" title="Send message" ${!ollamaModels.length ? "disabled" : ""}>${UI.iconSvg("arrow-up", 15)}</button>`
              }
            </div>
          </div>
        </div>
      </div>
    `;

    if (isEmpty) {
      container.innerHTML = `
        <div class="chat-empty-state">
          <div class="chat-empty-emblem" style="padding:0;overflow:hidden;"><img src="assets/img/logo.jpg" alt="Ollamaps" style="width:44px;height:44px;border-radius:12px;object-fit:cover;" /></div>
          <div style="width:100%;max-width:680px;padding:0 24px;">
            ${composerHtml}
          </div>
        </div>
      `;
    } else {
      const msgsHtml = messages
        .map((m) => {
          const isUser = m.role === "user";
          const atts = (m.attachments || [])
            .map((a) => `<span class="badge" style="margin-right:4px;">${UI.escapeHtml(a.name)}</span>`)
            .join("");
          return `
            <div class="msg-row ${isUser ? "user" : "assistant"}">
              ${atts ? `<div>${atts}</div>` : ""}
              <div class="msg-bubble">${isUser ? UI.escapeHtml(m.content).replace(/\n/g, "<br/>") : UI.renderMarkdown(m.content)}</div>
            </div>
          `;
        })
        .join("");

      const streamingHtml = ChatState.streamingJobId
        ? `<div class="msg-row assistant"><div id="chat-stream-bubble" class="msg-bubble">${
            ChatState.streamingText ? UI.renderMarkdown(ChatState.streamingText) : `<span class="muted-hint">Thinking...</span>`
          }</div></div>`
        : "";

      const intentCardHtml = renderIntentCard(ollamaModels, imageModels, videoModels);

      container.innerHTML = `
        <div id="chat-messages-scroll" class="chat-messages">
          <div class="chat-thread">
            ${msgsHtml}
            ${streamingHtml}
            ${intentCardHtml}
          </div>
        </div>
        ${composerHtml}
      `;
    }

    bindChatEvents(container, ollamaModels, imageModels, videoModels, cloudEnabled);
    const scrollEl = document.getElementById("chat-messages-scroll");
    if (scrollEl) scrollEl.scrollTop = scrollEl.scrollHeight;
  }

  function renderIntentCard(ollamaModels, imageModels, videoModels) {
    const d = ChatState.intentDraft;
    if (!d) return "";
    const isVideo = d.intent === "video";
    const targetList = isVideo
      ? [...new Set([d.targetModel, ...videoModels.map((m) => m.id), "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"])].filter(Boolean)
      : [...new Set([d.targetModel, ...imageModels.map((m) => m.id), "stabilityai/sdxl-turbo"])].filter(Boolean);

    return `
      <div class="card" style="background:var(--bg-sidebar);display:flex;flex-direction:column;gap:10px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;">
            ${UI.iconSvg(isVideo ? "video" : "image", 15)}
            <strong>${isVideo ? "Video" : "Image"} Generation Intent Detected</strong>
          </div>
          <button id="intent-chat-anyway" class="btn btn-sm">Send as Normal Chat Instead</button>
        </div>

        <div class="muted-hint">Original prompt: "${UI.escapeHtml(d.originalPrompt)}"</div>

        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;">
            <span style="font-size:12.5px;font-weight:500;">LLM Prompt Enhancement</span>
            <label class="switch">
              <input id="intent-enh-toggle" type="checkbox" ${d.enhancementEnabled ? "checked" : ""} />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            <select id="intent-enh-model" class="select" style="width:165px;height:28px;font-size:12px;">
              ${ollamaModels.map((m) => `<option value="${UI.escapeHtml(m.id)}" ${m.id === d.enhancerModel ? "selected" : ""}>${UI.escapeHtml(m.id)}</option>`).join("")}
            </select>
            <button id="intent-re-enhance" class="btn btn-sm" ${d.loading ? "disabled" : ""}>${UI.iconSvg("sparkles", 12)} Enhance</button>
            <button id="intent-restore" class="btn btn-sm">Original</button>
            <button id="intent-copy" class="btn btn-sm">Copy</button>
          </div>
        </div>

        <div>
          <label class="field-label">${d.enhancementEnabled ? "Enhanced Prompt (Editable)" : "Prompt"}</label>
          <textarea id="intent-prompt-box" class="textarea" rows="3">${UI.escapeHtml(
            d.loading ? "Enhancing prompt with local Ollama LLM..." : d.enhancementEnabled ? d.enhancedPrompt : d.originalPrompt
          )}</textarea>
        </div>

        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <select id="intent-target-model" class="select" style="width:240px;">
            ${targetList.map((id) => `<option value="${UI.escapeHtml(id)}" ${id === d.targetModel ? "selected" : ""}>${UI.escapeHtml(id)}</option>`).join("")}
          </select>
          <div style="display:flex;gap:8px;">
            <button id="intent-dismiss" class="btn btn-sm">Cancel</button>
            <button id="intent-run-btn" class="btn btn-primary btn-sm" ${d.loading || d.generating ? "disabled" : ""}>
              ${UI.iconSvg("sparkles", 13)} ${d.generating ? "Generating..." : isVideo ? "Open & Generate in Video Studio" : "Generate Image"}
            </button>
          </div>
        </div>

        ${d.progressText ? `<div class="muted-hint">${UI.escapeHtml(d.progressText)}</div>` : ""}
        ${
          d.generatedOutput
            ? `<div style="display:flex;flex-direction:column;gap:8px;">
                 <img src="${UI.escapeHtml(d.generatedOutput.media_url)}" style="max-width:380px;border-radius:10px;border:1px solid var(--border-subtle);" />
                 <div style="display:flex;gap:8px;">
                   <button id="intent-save-img" class="btn btn-sm">${UI.iconSvg("download", 12)} Save Image</button>
                   <button id="intent-open-studio" class="btn btn-sm">Open in Image Studio</button>
                 </div>
               </div>`
            : ""
        }
      </div>
    `;
  }

  function bindChatEvents(container, ollamaModels, imageModels, videoModels, cloudEnabled) {
    container.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.onclick = () => {
        const el = document.getElementById(btn.getAttribute("data-copy-target"));
        if (el) UI.copyText(el.textContent);
      };
    });

    container.querySelectorAll("[data-chat-mode]").forEach((btn) => {
      btn.onclick = () => {
        ChatState.chatMode = btn.getAttribute("data-chat-mode") || "chat";
        container.querySelectorAll("[data-chat-mode]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
      };
    });

    const modelSelect = document.getElementById("chat-model-select");
    if (modelSelect) {
      modelSelect.onchange = (e) => {
        ChatState.selectedModel = e.target.value;
      };
    }

    const webBtn = document.getElementById("chat-web-btn");
    if (webBtn && cloudEnabled) {
      webBtn.onclick = () => {
        ChatState.webSearchToggle = !ChatState.webSearchToggle;
        webBtn.classList.toggle("active", ChatState.webSearchToggle);
      };
    }

    const attachBtn = document.getElementById("chat-attach-btn");
    const fileInput = document.getElementById("chat-hidden-file");
    if (attachBtn && fileInput) {
      attachBtn.onclick = () => fileInput.click();
      fileInput.onchange = (e) => {
        const files = Array.from(e.target.files || []);
        files.forEach((f) => {
          const reader = new FileReader();
          if (f.type.startsWith("image/")) {
            reader.onload = () => {
              ChatState.attachedImages.push({ name: f.name, data_url: reader.result });
              render();
            };
            reader.readAsDataURL(f);
          } else {
            reader.onload = () => {
              ChatState.attachedFiles.push({ name: f.name, content: String(reader.result || "") });
              render();
            };
            reader.readAsText(f);
          }
        });
      };
    }

    container.querySelectorAll("[data-rm-file]").forEach((b) => {
      b.onclick = () => {
        ChatState.attachedFiles.splice(Number(b.getAttribute("data-rm-file")), 1);
        render();
      };
    });
    container.querySelectorAll("[data-rm-img]").forEach((b) => {
      b.onclick = () => {
        ChatState.attachedImages.splice(Number(b.getAttribute("data-rm-img")), 1);
        render();
      };
    });

    const inputEl = document.getElementById("chat-input");
    const sendBtn = document.getElementById("chat-send-btn");
    const stopBtn = document.getElementById("chat-stop-btn");

    const submitMessage = async (forceChat = false) => {
      const text = (forceChat ? ChatState.intentDraft?.originalPrompt : inputEl?.value || "").trim();
      if (!text) return;
      if (!ChatState.selectedModel) return UI.showToast("Select or install an Ollama model first", true);

      if (!forceChat && !ChatState.attachedImages.length) {
        const intentRes = await API.call("detect_intent", text);
        if (intentRes.ok && (intentRes.intent === "image" || intentRes.intent === "video")) {
          const isVideo = intentRes.intent === "video";
          const catRes = await API.call("list_models", isVideo ? "video" : "image", "");
          const catModels = catRes.models || [];
          if (isVideo) videoModels.splice(0, videoModels.length, ...catModels);
          else imageModels.splice(0, imageModels.length, ...catModels);
          const defaultTarget = isVideo
            ? catModels[0]?.id || "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
            : catModels[0]?.id || "stabilityai/sdxl-turbo";
          ChatState.intentDraft = {
            intent: intentRes.intent,
            originalPrompt: text,
            enhancedPrompt: text,
            enhancerModel: ChatState.selectedModel,
            enhancementEnabled: true,
            targetModel: defaultTarget,
            loading: true,
            generating: false,
            progressText: "",
            generatedOutput: null,
          };
          if (inputEl) inputEl.value = "";
          render();
          const enh = await API.call("enhance_prompt", text, ChatState.selectedModel, intentRes.intent, []);
          if (ChatState.intentDraft) {
            ChatState.intentDraft.loading = false;
            if (enh.ok) ChatState.intentDraft.enhancedPrompt = enh.enhanced_prompt;
            render();
          }
          return;
        }
      }

      if (forceChat) ChatState.intentDraft = null;
      if (inputEl) inputEl.value = "";

      if (!AppState.activeConversationId) {
        const cRes = await API.call("create_conversation", text.slice(0, 40), ChatState.selectedModel);
        if (cRes.ok) {
          AppState.activeConversationId = cRes.conversation.id;
          await Nav.refreshConversations();
        }
      }

      const files = ChatState.attachedFiles.splice(0);
      const imgs = ChatState.attachedImages.splice(0);

      const startRes = await API.call(
        "send_chat_message",
        AppState.activeConversationId,
        ChatState.selectedModel,
        text,
        imgs,
        files,
        ChatState.webSearchToggle,
        ChatState.chatMode
      );
      if (!startRes.ok) return UI.showToast(startRes.error, true);

      await Nav.refreshConversations();
      ChatState.streamingJobId = startRes.job_id;
      ChatState.streamingText = "";
      render();

      const job = await API.pollJob(
        startRes.job_id,
        (j) => {
          ChatState.streamingText = j.tokens || "";
          const bubble = document.getElementById("chat-stream-bubble");
          if (bubble) {
            bubble.innerHTML = ChatState.streamingText
              ? UI.renderMarkdown(ChatState.streamingText)
              : `<span class="muted-hint">Thinking...</span>`;
          }
        },
        120
      );

      ChatState.streamingJobId = null;
      ChatState.streamingText = "";
      if (job.status === "failed") UI.showToast(job.error || "Chat request failed", true);
      await Nav.refreshConversations();
      render();
    };

    if (sendBtn) sendBtn.onclick = () => submitMessage(false);
    if (stopBtn) {
      stopBtn.onclick = () => API.call("cancel_job", ChatState.streamingJobId);
    }
    if (inputEl) {
      inputEl.onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          submitMessage(false);
        }
      };
    }

    // Bind Intent Draft Card Controls
    const d = ChatState.intentDraft;
    if (d) {
      document.getElementById("intent-chat-anyway").onclick = () => submitMessage(true);
      document.getElementById("intent-dismiss").onclick = () => {
        ChatState.intentDraft = null;
        render();
      };
      document.getElementById("intent-enh-toggle").onchange = (e) => {
        d.enhancementEnabled = e.target.checked;
        render();
      };
      document.getElementById("intent-enh-model").onchange = (e) => {
        d.enhancerModel = e.target.value;
      };
      document.getElementById("intent-target-model").onchange = (e) => {
        d.targetModel = e.target.value;
      };
      document.getElementById("intent-restore").onclick = () => {
        document.getElementById("intent-prompt-box").value = d.originalPrompt;
      };
      document.getElementById("intent-copy").onclick = () => {
        UI.copyText(document.getElementById("intent-prompt-box").value);
      };
      document.getElementById("intent-re-enhance").onclick = async () => {
        d.loading = true;
        render();
        const enh = await API.call("enhance_prompt", d.originalPrompt, d.enhancerModel, d.intent, []);
        d.loading = false;
        if (enh.ok) d.enhancedPrompt = enh.enhanced_prompt;
        else UI.showToast(enh.error || "Enhancement failed", true);
        render();
      };
      document.getElementById("intent-run-btn").onclick = async () => {
        const finalPrompt = document.getElementById("intent-prompt-box").value.trim();
        if (!finalPrompt) return;
        if (d.intent === "video") {
          window.VideoStudioView.prefill(finalPrompt, d.originalPrompt, d.targetModel);
          Nav.switchTab("video");
          return;
        }
        d.generating = true;
        d.progressText = "Running Image Engine...";
        render();
        const start = await API.call("generate_image", { prompt: finalPrompt, model_id: d.targetModel });
        if (!start.ok) {
          d.generating = false;
          d.progressText = start.error;
          return render();
        }
        const job = await API.pollJob(start.job_id, (j) => {
          d.progressText = j.message || `${j.progress}%`;
        });
        d.generating = false;
        if (job.status === "completed" && job.result?.outputs?.length) {
          d.generatedOutput = job.result.outputs[0];
          d.progressText = `Generated with ${d.targetModel}`;
          Nav.refreshOverview();
        } else {
          d.progressText = job.error || "Image generation failed";
        }
        render();
      };
      const saveImgBtn = document.getElementById("intent-save-img");
      if (saveImgBtn && d.generatedOutput) {
        saveImgBtn.onclick = () => API.call("save_output_copy", d.generatedOutput.path, "image");
      }
      const openStudioBtn = document.getElementById("intent-open-studio");
      if (openStudioBtn && d.generatedOutput) {
        openStudioBtn.onclick = () => {
          window.ImageStudioView.state.latestOutput = d.generatedOutput;
          AppState.chatSubView = "image";
          render();
        };
      }
    }
  }

  window.ChatView = { render };
})();
