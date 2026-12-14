(() => {
  document.addEventListener("DOMContentLoaded", async () => {
    Nav.initStaticIcons();

    document.getElementById("sidebar-toggle").onclick = () => {
      document.getElementById("sidebar").classList.toggle("collapsed");
    };

    document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
      btn.onclick = () => Nav.switchTab(btn.getAttribute("data-tab"));
    });

    document.getElementById("new-chat-btn").onclick = async () => {
      const res = await API.call("create_conversation", "New Chat", "");
      if (res.ok) {
        AppState.activeConversationId = res.conversation.id;
        AppState.chatSubView = "conversation";
        await Nav.refreshConversations();
        Nav.switchTab("chat");
      }
    };

    document.getElementById("modal-close").onclick = UI.closeModal;
    document.getElementById("modal-backdrop").onclick = (e) => {
      if (e.target.id === "modal-backdrop") UI.closeModal();
    };

    await API.waitForBridge();
    await Promise.all([Nav.refreshOverview(), Nav.refreshConversations()]);
    Nav.switchTab("chat");

    setInterval(() => {
      Nav.refreshOverview();
    }, 8000);
  });
})();
