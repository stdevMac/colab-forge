import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { type Page, expect, test } from "@playwright/test";
import {
  createTinyWavBuffer,
  spawnCompiledMockServer,
  startMockProgrammaticServer,
} from "./server-fixture.js";

interface PageDiagnostics {
  consoleErrors: string[];
  pageErrors: string[];
  failedResponses: Array<{ status: number; method: string; url: string }>;
}

function trackDiagnostics(page: Page): PageDiagnostics {
  const diag: PageDiagnostics = {
    consoleErrors: [],
    pageErrors: [],
    failedResponses: [],
  };

  page.on("console", (msg) => {
    if (msg.type() === "error" || msg.type() === "warning") {
      diag.consoleErrors.push(`[${msg.type()}] ${msg.text()}`);
    }
  });
  page.on("pageerror", (err) => {
    diag.pageErrors.push(err.message);
  });
  page.on("response", (res) => {
    if (res.status() >= 400) {
      diag.failedResponses.push({
        status: res.status(),
        method: res.request().method(),
        url: res.url(),
      });
    }
  });

  return diag;
}

function assertCleanDiagnostics(diag: PageDiagnostics): void {
  expect(diag.pageErrors, "Uncaught page errors").toEqual([]);
  expect(diag.consoleErrors, "Console errors/warnings").toEqual([]);
  expect(diag.failedResponses, "HTTP 4xx/5xx responses").toEqual([]);
}

/**
 * Checks whether an RGB color falls into cliché AI purple/violet/indigo/magenta/neon-cyan ranges.
 */
function isClicheAiRgb(rgbText: string): boolean {
  const match = rgbText.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (!match) return false;
  const r = Number(match[1]) / 255;
  const g = Number(match[2]) / 255;
  const b = Number(match[3]) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  if (d < 0.15) return false; // neutral / grayscale
  const l = (max + min) / 2;
  const s = d / (1 - Math.abs(2 * l - 1));
  if (s < 0.35) return false;

  let h = 0;
  if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
  else if (max === g) h = ((b - r) / d + 2) * 60;
  else h = ((r - g) / d + 4) * 60;

  // Purple / indigo / violet / magenta (230°..325°) or neon cyan (175°..205° with high saturation)
  const isPurpleIndigo = h >= 230 && h <= 325;
  const isNeonCyan = h >= 175 && h <= 205 && s >= 0.65;
  return isPurpleIndigo || isNeonCyan;
}

test.describe("Colab Forge Web Studio — Core E2E Journeys", () => {
  let fixturesDir: string;
  let wavPath: string;
  let datasetPath: string;

  test.beforeAll(async () => {
    fixturesDir = await mkdtemp(path.join(os.tmpdir(), "colab-forge-pw-fixtures-"));
    wavPath = path.join(fixturesDir, "sample.wav");
    datasetPath = path.join(fixturesDir, "train.jsonl");
    await Promise.all([
      writeFile(wavPath, createTinyWavBuffer()),
      writeFile(
        datasetPath,
        '{"text":"Fine-tuning Qwen on Colab Forge"}\n{"text":"Second training example"}\n',
        "utf8",
      ),
    ]);
  });

  test.afterAll(async () => {
    await rm(fixturesDir, { recursive: true, force: true }).catch(() => undefined);
  });

  test("Overview renders cleanly in Dark & Light themes, passes palette guard and :focus-visible check", async ({
    page,
  }) => {
    const diag = trackDiagnostics(page);
    await page.goto("/", { waitUntil: "networkidle" });

    // Balance from default MockComputeProvider (1000.00 CU)
    await expect(page.locator("main")).toContainText("1000.00");
    await expect(page.locator(".onboarding-banner")).toHaveCount(0);
    await expect(page.locator("select")).toHaveCount(0);

    // Verify :focus-visible CSS rules exist in loaded stylesheets
    const hasFocusVisibleRule = await page.evaluate(() => {
      for (const sheet of Array.from(document.styleSheets)) {
        try {
          for (const rule of Array.from(sheet.cssRules)) {
            if (rule instanceof CSSStyleRule && rule.selectorText.includes(":focus-visible")) {
              return true;
            }
          }
        } catch {
          // ignore inaccessible sheets
        }
      }
      return false;
    });
    expect(hasFocusVisibleRule, "Expected :focus-visible rules in stylesheet").toBe(true);

    // Check palette guard in both Dark & Light themes (zero cliché purple/violet/indigo/neon-cyan)
    for (const theme of ["dark", "light"] as const) {
      await page.evaluate((t) => {
        document.documentElement.dataset.theme = t;
        window.localStorage.setItem("colab-forge-theme", t);
      }, theme);
      await page.waitForTimeout(100);

      const sampledColors = await page.evaluate(() => {
        const selectors = [
          ".btn-primary",
          ".nav-item.active",
          ".badge.accent",
          ".card",
          "aside",
          "main",
        ];
        const out: Array<{ sel: string; color: string; bg: string; border: string }> = [];
        for (const sel of selectors) {
          const el = document.querySelector(sel);
          if (!el) continue;
          const cs = getComputedStyle(el);
          out.push({
            sel,
            color: cs.color,
            bg: cs.backgroundColor,
            border: cs.borderColor,
          });
        }
        return out;
      });

      for (const sample of sampledColors) {
        expect(
          isClicheAiRgb(sample.bg),
          `Cliché AI background in ${theme} theme on ${sample.sel}: ${sample.bg}`,
        ).toBe(false);
        expect(
          isClicheAiRgb(sample.color),
          `Cliché AI text color in ${theme} theme on ${sample.sel}: ${sample.color}`,
        ).toBe(false);
      }
    }

    assertCleanDiagnostics(diag);
  });

  test("Command Palette (Ctrl+K) exposes WAI-ARIA combobox/listbox and navigates via keyboard", async ({
    page,
  }) => {
    const diag = trackDiagnostics(page);
    await page.goto("/", { waitUntil: "networkidle" });

    await page.keyboard.press("Control+k");
    const dialog = page.locator(".cmd-dialog");
    await expect(dialog).toBeVisible();

    const combobox = dialog.locator('[role="combobox"]');
    const listbox = dialog.locator('[role="listbox"]');
    const options = dialog.locator('[role="option"]');
    await expect(combobox).toBeVisible();
    await expect(listbox).toBeVisible();
    expect(await options.count()).toBeGreaterThan(5);

    const initialActive = await combobox.getAttribute("aria-activedescendant");
    expect(initialActive).toBeTruthy();

    await page.keyboard.press("ArrowDown");
    const nextActive = await combobox.getAttribute("aria-activedescendant");
    expect(nextActive).toBeTruthy();
    expect(nextActive).not.toBe(initialActive);

    await combobox.fill("GenAI: Image");
    await page.keyboard.press("Enter");
    await expect(dialog).toBeHidden();
    await expect(page.getByRole("button", { name: /^Generate Image$/i })).toBeVisible();

    assertCleanDiagnostics(diag);
  });

  test("GenAI Studio: Image, Whisper STT, Embeddings, Streaming LLM Chat, Multi-GPU TopBar & 768px Tablet", async ({
    page,
    baseURL,
  }) => {
    const diag = trackDiagnostics(page);
    await page.goto("/", { waitUntil: "networkidle" });
    await page.keyboard.press("Control+3");

    // 1. Image Generation (verify zero native <select> elements — bespoke ForgeSelect only)
    await expect(page.locator("select")).toHaveCount(0);
    await page.locator("textarea").first().fill("Minimalist ceramic teapot on slate workbench");
    await page.getByRole("button", { name: /^Generate Image$/i }).click();
    await expect(
      page.locator('img[src*="/outputs/images/"], img[src^="data:image/"]').first(),
    ).toBeVisible();

    // 2. Whisper STT (multipart upload)
    await page.getByRole("tab", { name: /Whisper STT/i }).click();
    await expect(page.locator("select")).toHaveCount(0);
    await page.locator('input[type="file"]').first().setInputFiles(wavPath);
    await page.getByRole("button", { name: /^Transcribe Audio$/i }).click();
    await expect(page.locator("main")).toContainText(/Mock transcription/i);
    await expect(page.locator(".banner.error")).toHaveCount(0);

    // 3. Embeddings (vectors + cosine similarity matrix)
    await page.getByRole("tab", { name: /Embeddings/i }).click();
    await expect(page.locator("select")).toHaveCount(0);
    await page.getByRole("button", { name: /^Generate Embeddings$/i }).click();
    await expect(page.locator("main")).toContainText("Pairwise Cosine Similarity");
    await expect(page.locator("main")).toContainText("8 dims");

    // 4. Streaming LLM Chat (dynamic origin URL + ForgeSelect search/keyboard + live stream)
    await page.getByRole("tab", { name: /LLM Chat/i }).click();
    await expect(page.locator("select")).toHaveCount(0);
    const expectedBase = `${(baseURL ?? "http://127.0.0.1:4175").replace(/\/$/, "")}/v1`;
    await expect(page.locator("main")).toContainText(expectedBase);
    await expect(page.locator("main")).not.toContainText("127.0.0.1:7860/v1");

    // Exercise bespoke <ForgeSelect> combobox: open, filter via search box, commit via Enter
    const modelTrigger = page.locator("main .forge-select-trigger[role='combobox']").first();
    await expect(modelTrigger).toBeVisible();
    const initialModelVal = await modelTrigger.getAttribute("data-value");
    await modelTrigger.click();
    const selectPopover = page.locator(".forge-select-popover");
    await expect(selectPopover).toBeVisible();
    await expect(selectPopover.locator('[role="listbox"]')).toBeVisible();

    const targetOption = await selectPopover.evaluate((pop, currentVal) => {
      const opts = Array.from(pop.querySelectorAll<HTMLElement>('[role="option"]'));
      const candidate = opts.find((el) => {
        const val = el.getAttribute("data-value") ?? "";
        const label = (el.querySelector(".forge-select-option-title")?.textContent ?? "").trim();
        return (
          val.length > 0 &&
          val !== currentVal &&
          !val.startsWith("__") &&
          !/custom/i.test(label) &&
          !el.hasAttribute("disabled")
        );
      });
      if (!candidate) return null;
      return {
        value: candidate.getAttribute("data-value") ?? "",
        label: (candidate.querySelector(".forge-select-option-title")?.textContent ?? "").trim(),
      };
    }, initialModelVal);

    expect(targetOption, "Expected a second selectable model option in ForgeSelect").not.toBeNull();
    const searchInput = selectPopover.locator(".forge-select-search-input");
    await expect(searchInput).toBeVisible();
    await searchInput.fill(targetOption!.value);
    await expect(selectPopover.locator('[role="option"]').first()).toHaveAttribute(
      "data-value",
      targetOption!.value,
    );
    await searchInput.press("Enter");
    await expect(selectPopover).toBeHidden();
    await expect(modelTrigger).toHaveAttribute("data-value", targetOption!.value);

    await page.getByLabel("Chat message").fill("Say hello from the GPU!");
    await page.getByRole("button", { name: /^Send$/i }).click();
    await expect(page.locator("main")).toContainText("Hello from mock GPU!");

    // 5. Multi-GPU TopBar collapse popover & zero subtab clipping
    const summaryPill = page.locator(".gpu-summary-pill");
    await expect(summaryPill).toBeVisible();
    await expect(summaryPill).toContainText(/\d+\s+GPUs/);

    const headerBox = await page.locator("header.workspace-header").boundingBox();
    const subtabsBox = await page.locator('[role="tablist"]').first().boundingBox();
    expect(headerBox).not.toBeNull();
    expect(subtabsBox).not.toBeNull();
    expect(subtabsBox!.y).toBeGreaterThanOrEqual(headerBox!.y + headerBox!.height - 2);

    await summaryPill.click();
    const popover = page.locator(".gpu-popover");
    await expect(popover).toBeVisible();
    await expect(popover).toContainText("Active GPU Sessions");
    await page.keyboard.press("Escape");
    await expect(popover).toBeHidden();

    // 6. Tablet responsive check (768x900)
    await page.setViewportSize({ width: 768, height: 900 });
    await page.waitForTimeout(150);
    const sidebarBox = await page.locator("aside").boundingBox();
    expect(sidebarBox).not.toBeNull();
    expect(sidebarBox!.height).toBeLessThanOrEqual(140);
    await expect(page.getByLabel("Chat message")).toBeVisible();

    // Restore desktop viewport & verify 2-click Stop All GPUs confirmation
    await page.setViewportSize({ width: 1440, height: 900 });
    const stopAllBtn = page.locator("aside").getByRole("button", { name: /Stop All GPUs/i });
    await stopAllBtn.click();
    const confirmBtn = page.locator("aside").getByRole("button", { name: /Confirm Stop All\?/i });
    await expect(confirmBtn).toBeVisible();
    await confirmBtn.click();
    await expect(page.locator(".header-idle-chip")).toBeVisible();

    assertCleanDiagnostics(diag);
  });

  test("Connect & Secrets saves HF_TOKEN with masked preview and zero plaintext leaks", async ({
    page,
  }) => {
    const diag = trackDiagnostics(page);
    const secretVal = "hf_playwright_e2e_secret_98765";

    await page.goto("/", { waitUntil: "networkidle" });
    await page.keyboard.press("Control+5");
    await expect(page.locator("main")).toContainText("Local Secrets Vault");

    const hfInput = page.locator('input[type="password"]').first();
    await hfInput.fill(secretVal);
    await page
      .getByRole("button", { name: /^Save$/i })
      .first()
      .click();

    await expect(page.locator("main")).toContainText("Configured");
    const bodyText = await page.locator("body").innerText();
    expect(bodyText).not.toContain(secretVal);

    const apiResp = await page.request.get("/api/secrets");
    expect(apiResp.status()).toBe(200);
    const apiBody = await apiResp.text();
    expect(apiBody).not.toContain(secretVal);

    // Clean up saved secret
    await page
      .getByRole("button", { name: /^Clear$/i })
      .first()
      .click();
    assertCleanDiagnostics(diag);
  });

  test("Training Studio: preflight, deduplicated SSE logs, LossChart, completed artifacts & mid-run cancel", async ({
    page,
  }) => {
    const slowServer = await startMockProgrammaticServer({
      initialBalanceCu: 482.5,
      simulateTrainingSteps: 6,
      stepDelayMs: 250,
    });

    try {
      const diag = trackDiagnostics(page);
      await page.goto(slowServer.url, { waitUntil: "networkidle" });
      await page.keyboard.press("Control+2");
      await expect(page.locator("select")).toHaveCount(0);

      const dsInput = page.locator("#lora-dataset");
      await dsInput.fill(datasetPath);
      await dsInput.blur();
      await expect(page.locator("main")).toContainText("Valid JSONL · 2 examples");

      await page.locator('button[type="submit"]').first().click();
      await expect(page.locator("main")).toContainText("completed", { timeout: 20_000 });

      // Verify zero duplicate step lines in Live SSE Log Stream
      const logText = await page.locator(".log-console").innerText();
      expect((logText.match(/Step 1\/6/g) ?? []).length).toBe(1);
      expect((logText.match(/Step 6\/6/g) ?? []).length).toBe(1);

      // Verify LossChart rendered SVG geometry
      expect(await page.locator("svg path, svg polyline").count()).toBeGreaterThan(0);

      // Verify completed artifacts section (Wave 2 Artifacts Browser contract)
      const artifactLinks = page.locator('a[href*="/api/jobs/"][href*="/artifacts/"]');
      await expect(artifactLinks.first()).toBeVisible();

      // Launch a second job and cancel mid-run
      await page.locator('button[type="submit"]').first().click();
      const cancelBtn = page.getByRole("button", { name: /Cancel Job|Cancel/i }).first();
      await expect(cancelBtn).toBeVisible();
      await cancelBtn.click();
      await expect(page.locator("main")).toContainText("cancelled", { timeout: 10_000 });

      assertCleanDiagnostics(diag);
    } finally {
      await slowServer.close();
    }
  });
});

test.describe("Colab Forge Web Studio — Onboarding & Auth Gate", () => {
  test("Unauthenticated Overview shows '—' balance and Onboarding modal renders centered", async ({
    page,
  }) => {
    const unauthServer = await startMockProgrammaticServer({ failAuth: true });
    try {
      const diag = trackDiagnostics(page);
      await page.goto(unauthServer.url, { waitUntil: "networkidle" });

      await expect(page.locator(".onboarding-banner")).toBeVisible();
      await expect(page.locator("main")).toContainText("Connect Colab to view balance");
      await expect(page.locator("aside")).toContainText("Connect Colab to view balance");
      expect(/\b0\.00\s*CU\b(?!\/hr)/.test(await page.locator("main").innerText())).toBe(false);

      await page.getByRole("button", { name: /Open Setup Guide/i }).click();
      const modal = page.locator(".modal-dialog");
      await expect(modal).toBeVisible();

      const box = await modal.boundingBox();
      expect(box).not.toBeNull();
      const centerX = box!.x + box!.width / 2;
      expect(Math.abs(centerX - 720)).toBeLessThanOrEqual(40);

      await page.keyboard.press("Escape");
      await expect(modal).toBeHidden();
      assertCleanDiagnostics(diag);
    } finally {
      await unauthServer.close();
    }
  });

  test("Auth Gate blocks unauthenticated /api/status & /outputs/* and unlocks via HttpOnly cookie", async ({
    page,
  }) => {
    const authToken = "cf_e2e_auth_gate_token_777";
    const authServer = await spawnCompiledMockServer({ authToken });

    try {
      // 1. Seed a real archived output using Bearer auth so /outputs/* can be tested
      const genRes = await fetch(`${authServer.url}/v1/images/generations`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${authToken}`,
        },
        body: JSON.stringify({ prompt: "auth gate output", size: "512x512" }),
      });
      expect(genRes.status).toBe(200);
      const genJson = (await genRes.json()) as { data?: Array<{ url?: string }> };
      const outputUrl = genJson.data?.[0]?.url;
      expect(outputUrl).toBeTruthy();

      // 2. Verify unauthenticated requests are blocked with 401
      expect((await fetch(`${authServer.url}/api/status`)).status).toBe(401);
      expect((await fetch(`${authServer.url}${outputUrl}`)).status).toBe(401);

      const authStatusBefore = (await (
        await fetch(`${authServer.url}/api/auth/status`)
      ).json()) as { authRequired: boolean; authenticated: boolean };
      expect(authStatusBefore).toEqual({ authRequired: true, authenticated: false });

      // 3. Open Studio in Chromium -> AuthGate lock screen renders
      await page.goto(authServer.url, { waitUntil: "networkidle" });
      const tokenInput = page.locator('input[type="password"]').first();
      await expect(tokenInput).toBeVisible();

      // Wrong token stays locked
      await tokenInput.fill("definitely-wrong-token");
      await page.locator('button[type="submit"]').first().click();
      await expect(page.locator('[role="alert"], .banner.error').first()).toBeVisible();

      // Valid token unlocks Studio via HttpOnly cookie
      await tokenInput.fill(authToken);
      await page.locator('button[type="submit"]').first().click();

      await expect(page.locator("main")).toContainText("1000.00", { timeout: 15_000 });

      // Verify raw token & session cookie are NOT readable by page JS (HttpOnly!)
      const visibleCookies = await page.evaluate(() => document.cookie);
      expect(visibleCookies).not.toContain(authToken);
      expect(visibleCookies).not.toContain("cf_session");

      // Verify authenticated browser session can load /outputs/* via HttpOnly cookie
      const outputStatus = await page.evaluate(async (u) => {
        const res = await fetch(u);
        return res.status;
      }, outputUrl!);
      expect(outputStatus).toBe(200);

      // Verify Lock Studio logs out and returns to AuthGate
      const lockBtn = page.getByRole("button", { name: /Lock Studio/i });
      await expect(lockBtn).toBeVisible();
      await lockBtn.click();
      await expect(page.locator('input[type="password"]').first()).toBeVisible();
    } finally {
      await authServer.close();
    }
  });
});
