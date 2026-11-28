const POLL_INTERVAL_MS = 750;
const SLOW_START_MS = 15_000;
const FAIL_TIMEOUT_MS = 45_000;

const params = new URLSearchParams(window.location.search);
const rawPort = Number.parseInt(params.get("port") || "7860", 10);
const port = Number.isInteger(rawPort) && rawPort > 0 && rawPort <= 65535 ? rawPort : 7860;
const target = `http://127.0.0.1:${port}/`;

const link = document.getElementById("studio-link");
const statusEl = document.getElementById("status");
const hintEl = document.getElementById("hint");
const progressEl = document.getElementById("progress");
const retryBtn = document.getElementById("retry-btn");

if (link) {
  link.href = target;
  link.textContent = target;
}

let startedAt = Date.now();
let pollTimer = null;

function setUiState(state, statusText, hintText) {
  if (progressEl) {
    progressEl.dataset.state = state === "warn" ? "loading" : state;
  }
  if (statusEl) {
    statusEl.dataset.state = state;
    statusEl.textContent = statusText;
  }
  if (hintEl) {
    if (hintText) {
      hintEl.dataset.state = state;
      hintEl.textContent = hintText;
      hintEl.classList.add("visible");
    } else {
      hintEl.textContent = "";
      hintEl.classList.remove("visible");
    }
  }
  if (retryBtn) {
    retryBtn.classList.toggle("visible", state === "error");
  }
}

async function checkDaemonHealth() {
  const controller = new AbortController();
  const abortTimer = window.setTimeout(() => controller.abort(), 3_000);
  try {
    const res = await fetch(`${target}api/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!res.ok) {
      return false;
    }
    const body = await res.json();
    return Boolean(body && body.ok === true && body.service === "colab-forge");
  } catch {
    return false;
  } finally {
    window.clearTimeout(abortTimer);
  }
}

async function poll() {
  pollTimer = null;
  if (await checkDaemonHealth()) {
    setUiState("ready", "Daemon ready — opening Web Studio…", "");
    window.location.replace(target);
    return;
  }

  const elapsed = Date.now() - startedAt;
  if (elapsed >= FAIL_TIMEOUT_MS) {
    setUiState(
      "error",
      "Could not connect to local daemon",
      "Check the Colab Forge menu bar icon → Open Logs or Restart Daemon.",
    );
    return;
  }

  if (elapsed >= SLOW_START_MS) {
    setUiState(
      "warn",
      "Still starting local daemon…",
      "Taking longer than usual. If this persists, check the Colab Forge menu bar icon → Open Logs or Restart Daemon.",
    );
  }

  pollTimer = window.setTimeout(poll, POLL_INTERVAL_MS);
}

if (retryBtn) {
  retryBtn.addEventListener("click", () => {
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
    startedAt = Date.now();
    setUiState("loading", "Waiting for local daemon…", "");
    void poll();
  });
}

void poll();
