// e2e/start-mock-server.mjs
//
// Isolated mock-mode daemon launcher used by Playwright's webServer config.
// Creates ephemeral state/runs/outputs/HOME directories in OS tmpdir and cleans
// them up on SIGTERM/SIGINT so E2E runs never pollute the repository or user HOME.

import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const port = process.env.COLAB_FORGE_E2E_PORT ?? "4175";

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "colab-forge-pw-server-"));
const stateDir = path.join(tmpRoot, "state");
const runsDir = path.join(tmpRoot, "runs");
const outputsDir = path.join(tmpRoot, "outputs");
mkdirSync(stateDir, { recursive: true });
mkdirSync(runsDir, { recursive: true });
mkdirSync(outputsDir, { recursive: true });

const child = spawn(process.execPath, [path.join(repoRoot, "dist/src/server.js")], {
  cwd: repoRoot,
  env: {
    ...process.env,
    HOME: tmpRoot,
    COLAB_FORGE_HOST: "127.0.0.1",
    COLAB_FORGE_PORT: port,
    COLAB_FORGE_PROVIDER: "mock",
    COLAB_FORGE_STATE_DIR: stateDir,
    COLAB_FORGE_RUNS_DIR: runsDir,
    COLAB_FORGE_OUTPUTS_DIR: outputsDir,
    COLAB_FORGE_AUTH_TOKEN: "",
  },
  stdio: "inherit",
});

let cleanedUp = false;
function cleanup() {
  if (cleanedUp) return;
  cleanedUp = true;
  try {
    rmSync(tmpRoot, { recursive: true, force: true });
  } catch {
    // Best-effort temp cleanup
  }
}

function forwardSignal(signal) {
  if (child.exitCode === null) {
    child.kill(signal);
  }
  const timer = setTimeout(() => {
    if (child.exitCode === null) {
      child.kill("SIGKILL");
    }
    cleanup();
    process.exit(0);
  }, 5000);
  timer.unref();
}

process.on("SIGINT", () => forwardSignal("SIGINT"));
process.on("SIGTERM", () => forwardSignal("SIGTERM"));

child.on("close", (code) => {
  cleanup();
  process.exit(code ?? 0);
});
