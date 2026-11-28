import os from "node:os";
import path from "node:path";
import { defineConfig, devices } from "@playwright/test";

const E2E_PORT = Number.parseInt(process.env.COLAB_FORGE_E2E_PORT ?? "4175", 10);
const BASE_URL = `http://127.0.0.1:${E2E_PORT}`;
const REPORT_DIR =
  process.env.PLAYWRIGHT_REPORT_DIR ?? path.join(os.tmpdir(), "colab-forge-playwright-report");
const OUTPUT_DIR =
  process.env.PLAYWRIGHT_OUTPUT_DIR ?? path.join(os.tmpdir(), "colab-forge-playwright-results");

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  timeout: 60_000,
  expect: {
    timeout: 15_000,
  },
  outputDir: OUTPUT_DIR,
  reporter: process.env.CI
    ? [["list"], ["html", { outputFolder: REPORT_DIR, open: "never" }]]
    : [["list"]],
  use: {
    baseURL: BASE_URL,
    viewport: { width: 1440, height: 900 },
    trace: "on-first-retry",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        viewport: { width: 1440, height: 900 },
      },
    },
  ],
  webServer: {
    command: "node e2e/start-mock-server.mjs",
    url: `${BASE_URL}/api/health`,
    reuseExistingServer: false,
    timeout: 30_000,
    env: {
      COLAB_FORGE_E2E_PORT: String(E2E_PORT),
    },
  },
});
