const params = new URLSearchParams(window.location.search);
const rawPort = Number.parseInt(params.get("port") || "7860", 10);
const port = Number.isInteger(rawPort) && rawPort > 0 && rawPort <= 65535 ? rawPort : 7860;
const target = `http://127.0.0.1:${port}/`;
const link = document.getElementById("studio-link");
const status = document.getElementById("status");
if (link) {
  link.href = target;
  link.textContent = `Open ${target}`;
}

async function poll() {
  try {
    const res = await fetch(`${target}api/health`, { cache: "no-store" });
    if (res.ok) {
      if (status) {
        status.textContent = "Daemon ready — opening Web Studio…";
      }
      window.location.replace(target);
      return;
    }
  } catch {
    // Daemon still booting
  }
  window.setTimeout(poll, 750);
}

poll();
