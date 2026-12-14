(() => {
  let _readyPromise = null;

  function waitForBridge() {
    if (_readyPromise) return _readyPromise;
    _readyPromise = new Promise((resolve) => {
      if (window.pywebview && window.pywebview.api) {
        resolve(window.pywebview.api);
        return;
      }
      window.addEventListener(
        "pywebviewready",
        () => resolve(window.pywebview.api),
        { once: true }
      );
      // Fallback check in case event already fired
      const iv = setInterval(() => {
        if (window.pywebview && window.pywebview.api) {
          clearInterval(iv);
          resolve(window.pywebview.api);
        }
      }, 40);
    });
    return _readyPromise;
  }

  async function callApi(method, ...args) {
    const api = await waitForBridge();
    if (!api || typeof api[method] !== "function") {
      return { ok: false, error: `Backend method '${method}' unavailable.` };
    }
    try {
      return await api[method](...args);
    } catch (err) {
      return { ok: false, error: String(err && err.message ? err.message : err) };
    }
  }

  async function pollJob(jobId, onUpdate, intervalMs = 220) {
    while (true) {
      const res = await callApi("get_job", jobId);
      if (!res || !res.ok || !res.job) {
        return { ok: false, error: (res && res.error) || "Job lost." };
      }
      const job = res.job;
      if (onUpdate) onUpdate(job);
      if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
        return job;
      }
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  }

  window.API = { call: callApi, pollJob, waitForBridge };
})();
