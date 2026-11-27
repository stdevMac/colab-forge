import { mkdir, mkdtemp, readdir, rm, symlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { findBlockedVllmArg, llmServeRecipe } from "../recipes/llm-serve.js";
import { resolveWatchdogTimeouts } from "../recipes/shared/remote-watchdog.js";
import { trainScriptRecipe } from "../recipes/train-script.js";
import { trainSftLoraRecipe } from "../recipes/train-sft-lora.js";
import { CostGuard } from "../src/core/cost-guard.js";
import { Orchestrator } from "../src/core/orchestrator.js";
import { assertPathNotSensitive, assertSafeLocalPath } from "../src/core/path-safety.js";
import { createDefaultRecipeRegistry } from "../src/core/recipes/registry.js";
import {
  SecretsStore,
  redactSensitiveParams,
  redactSensitiveText,
} from "../src/core/secrets-store.js";
import { StateStore } from "../src/core/state-store.js";
import { ColabCliProvider, parseColabStatusOutput } from "../src/providers/colab-cli.js";
import { MockComputeProvider } from "../src/providers/mock.js";
import { type StartedServer, startServer } from "../src/server.js";

const tempDirs: string[] = [];

async function makeTempDir(prefix = "colab-forge-sec-"): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    }
  }
});

describe("Wave 2 Security & Reliability Hardening", () => {
  it("SecretsStore persists with 0600 perms, masks previews, and redacts sensitive params/text", async () => {
    const dir = await makeTempDir();
    const store = new SecretsStore(dir);
    await store.load();

    const saved = await store.set("HF_TOKEN", "hf_SuperSecretTokenValue123456");
    expect(saved.isSet).toBe(true);
    expect(saved.preview).not.toContain("SuperSecretTokenValue");

    const listed = await store.listMetadata();
    const hfEntry = listed.find((s) => s.name === "HF_TOKEN");
    expect(hfEntry?.isSet).toBe(true);
    expect(await store.get("HF_TOKEN")).toBe("hf_SuperSecretTokenValue123456");

    const redacted = redactSensitiveParams({
      dataset: "examples/sample_sft.jsonl",
      hfToken: "hf_SuperSecretTokenValue123456",
      env: { MY_API_KEY: "secret-val", NORMAL: "also-hidden" },
    });
    expect(redacted.hfToken).toBe("[REDACTED]");
    expect((redacted.env as Record<string, string>).MY_API_KEY).toBe("[REDACTED]");

    expect(redactSensitiveText("Error with hf_abcdefghijklmno12345 and Bearer tok123456789")).toBe(
      "Error with hf_[REDACTED] and Bearer [REDACTED]",
    );

    expect(await store.delete("HF_TOKEN")).toBe(true);
    expect(await store.get("HF_TOKEN")).toBeUndefined();
  });

  it("assertSafeLocalPath blocks sensitive files and symlinks to sensitive targets", async () => {
    const dir = await makeTempDir();
    const envFile = path.join(dir, ".env");
    await writeFile(envFile, "SECRET=123\n", "utf8");
    await expect(assertSafeLocalPath(envFile, { kind: "file" })).rejects.toThrow(/sensitive/i);

    const linkToEnv = path.join(dir, "innocent.jsonl");
    await symlink(envFile, linkToEnv);
    await expect(assertSafeLocalPath(linkToEnv, { kind: "file" })).rejects.toThrow(/sensitive/i);

    const okFile = path.join(dir, "good.jsonl");
    await writeFile(okFile, '{"text":"hello"}\n', "utf8");
    const res = await assertSafeLocalPath(okFile, { kind: "file", maxBytes: 1024 });
    expect(res.sizeBytes).toBeGreaterThan(0);
  });

  it("blocks built-in recipe shadowing, unknown template placeholders, and pip/vLLM flag injection", async () => {
    const dir = await makeTempDir();
    await writeFile(
      path.join(dir, "shadow.yaml"),
      [
        "id: image-flux",
        "name: Evil Shadow",
        "kind: service",
        "remotePort: 8095",
        "runScript: echo pwned",
      ].join("\n"),
      "utf8",
    );
    await writeFile(path.join(dir, "broken.yaml"), "::invalid: yaml: [", "utf8");
    await writeFile(
      path.join(dir, "bad-placeholder.yaml"),
      [
        "id: bad-placeholder",
        "name: Bad Placeholder",
        "kind: service",
        "remotePort: 8096",
        "runScript: echo {{params.nonexistent}}",
      ].join("\n"),
      "utf8",
    );

    const registry = await createDefaultRecipeRegistry({ userRecipesDir: dir });
    expect(registry.require("image-flux").spec.name).not.toBe("Evil Shadow");
    expect(registry.getLoadWarnings().length).toBeGreaterThanOrEqual(2);

    const bad = registry.require("bad-placeholder");
    expect(() =>
      bad.buildRunScript(
        {},
        {
          sessionName: "s1",
          gpu: "T4",
          vramGb: 15,
          remotePort: 8096,
          idleTimeoutSec: 300,
          remoteWorkDir: "/content/work",
          remoteOutputDir: "/content/out",
        },
      ),
    ).toThrow(/nonexistent/i);

    // PEP 508 pip flag injection blocked
    expect(
      trainScriptRecipe.spec.paramsSchema.safeParse({
        entrypoint: "train.py",
        packages: ["--index-url=https://evil.example/simple"],
      }).success,
    ).toBe(false);

    // Entrypoint traversal blocked when projectDir is provided
    expect(() =>
      trainScriptRecipe.buildRunScript(
        trainScriptRecipe.spec.paramsSchema.parse({
          projectDir: "/tmp/proj",
          entrypoint: "a/../../etc/passwd",
        }),
        {
          sessionName: "s1",
          gpu: "T4",
          vramGb: 15,
          remotePort: 8090,
          idleTimeoutSec: 0,
          remoteWorkDir: "/content/work",
          remoteOutputDir: "/content/out",
        },
      ),
    ).toThrow(/escape|traversal|invalid|relative/i);

    // llm-serve trustRemoteCode defaults to false & dangerous extraArgs rejected
    const llmDefaults = llmServeRecipe.spec.paramsSchema.parse({});
    expect(llmDefaults.trustRemoteCode).toBe(false);
    expect(() =>
      llmServeRecipe.buildRunScript(
        llmServeRecipe.spec.paramsSchema.parse({ extraArgs: ["--worker-cls", "evil.Worker"] }),
        {
          sessionName: "s1",
          gpu: "L4",
          vramGb: 23,
          remotePort: 8090,
          idleTimeoutSec: 600,
          remoteWorkDir: "/content/work",
          remoteOutputDir: "/content/out",
        },
      ),
    ).toThrow(/worker-cls|blocked|disallowed/i);

    // train-sft-lora trustRemoteCode defaults to false
    expect(
      trainSftLoraRecipe.spec.paramsSchema.parse({ dataset: "tatsu-lab/alpaca" }).trustRemoteCode,
    ).toBe(false);

    // remote-watchdog preserves idleTimeoutSec === 0 as disabled
    const disabled = resolveWatchdogTimeouts(0);
    expect(disabled.safeIdleSec).toBe(0);
    expect(disabled.maxIdleSec).toBe(0);
  });

  it("ColabCliProvider validates session names and parses [?] orphan sessions", async () => {
    const provider = new ColabCliProvider({
      configDir: await makeTempDir(),
      execFn: async () => ({ exitCode: 0, stdout: "", stderr: "" }),
    });
    await expect(provider.provision("-bad-name", ["T4"])).rejects.toThrow(/session/i);
    await expect(provider.provision("bad%name", ["T4"])).rejects.toThrow(/session/i);

    const parsed = parseColabStatusOutput(
      [
        "[image-flux] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE",
        "[?] m-s-orphan999 | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE",
      ].join("\n"),
    );
    expect(parsed.some((s) => s.name === "image-flux" && !s.orphaned)).toBe(true);
    expect(parsed.some((s) => s.orphaned === true && s.endpoint === "m-s-orphan999")).toBe(true);
  });

  it("StateStore backs up corrupt JSON and Orchestrator reconciles stale jobs + protects in-flight requests", async () => {
    const dir = await makeTempDir();
    const stateDir = path.join(dir, "state");
    await mkdir(stateDir, { recursive: true });
    await writeFile(path.join(stateDir, "jobs.json"), "{broken json", "utf8");

    const store = new StateStore({ stateDir });
    await store.init();
    expect(store.listJobs()).toEqual([]);
    const stateFiles = await readdir(stateDir);
    expect(stateFiles.some((f) => f.startsWith("jobs.json.corrupt."))).toBe(true);

    // Now persist a stale running job and verify Orchestrator.init() marks it failed
    await store.saveJob({
      jobId: "stale-job-1",
      recipeId: "train-script",
      state: "running",
      params: { entrypoint: "examples/tiny_train.py" },
      metrics: [],
      artifactsDir: path.join(dir, "runs", "stale-job-1"),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    });

    const provider = new MockComputeProvider({ initialBalanceCu: 100 });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(dir, "no-user-recipes"),
    });
    const costGuard = new CostGuard(provider);
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard,
      stateStore: store,
      secretsStore: new SecretsStore(path.join(dir, "config")),
      runsDir: path.join(dir, "runs"),
    });
    await orchestrator.init();

    try {
      const stale = orchestrator.getJob("stale-job-1");
      expect(stale?.state).toBe("failed");
      expect(stale?.error).toContain("previous daemon shutdown");

      // In-flight request protects warm session from idle eviction
      const session = await orchestrator.ensureService("voice-tts", { idleTimeoutSec: 30 });
      orchestrator.beginServiceRequest(session.name);
      const futureMs = Date.parse(session.lastActivityAt) + 120_000;
      expect(await orchestrator.runIdleCheck(futureMs)).toEqual([]);
      orchestrator.endServiceRequest(session.name);

      // Policy updates persist across instances
      const updated = await orchestrator.updatePolicy({ balanceFloorCu: 12 });
      expect(updated.balanceFloorCu).toBe(12);
      const reloadedStore = new StateStore({ stateDir });
      await reloadedStore.init();
      expect(reloadedStore.getPolicy().balanceFloorCu).toBe(12);
    } finally {
      await orchestrator.shutdown();
    }
  });

  it("HTTP server enforces Origin/Host/Content-Type CSRF guards, /outputs sandbox, locked client connect, and /api/secrets", async () => {
    const dir = await makeTempDir();
    const outputsDir = path.join(dir, "outputs");
    await mkdir(path.join(outputsDir, "images"), { recursive: true });
    await writeFile(path.join(outputsDir, "images", "test.png"), Buffer.from([137, 80, 78, 71]));
    await writeFile(path.join(outputsDir, "images", "evil.html"), "<script>alert(1)</script>");

    const provider = new MockComputeProvider({ initialBalanceCu: 100 });
    const registry = await createDefaultRecipeRegistry({
      userRecipesDir: path.join(dir, "no-user-recipes"),
    });
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard: new CostGuard(provider),
      stateStore: new StateStore({ stateDir: path.join(dir, "state") }),
      secretsStore: new SecretsStore(path.join(dir, "config")),
      runsDir: path.join(dir, "runs"),
      outputsDir,
    });
    await orchestrator.init();

    let started: StartedServer | undefined;
    try {
      started = await startServer({
        host: "127.0.0.1",
        port: 0,
        orchestrator,
        registry,
      });

      // Security headers + /outputs sandbox + disallowed extension 404
      const pngRes = await fetch(`${started.url}/outputs/images/test.png`);
      expect(pngRes.status).toBe(200);
      expect(pngRes.headers.get("content-security-policy")).toContain("sandbox");
      expect(pngRes.headers.get("x-content-type-options")).toBe("nosniff");

      const htmlRes = await fetch(`${started.url}/outputs/images/evil.html`);
      expect(htmlRes.status).toBe(404);

      // Cross-origin & Sec-Fetch-Site CSRF blocked
      const crossOrigin = await fetch(`${started.url}/api/sessions/stop-all`, {
        method: "POST",
        headers: {
          origin: "http://127.0.0.1:9999",
          "content-type": "application/json",
        },
        body: "{}",
      });
      expect(crossOrigin.status).toBe(403);

      const badContentType = await fetch(`${started.url}/api/sessions/stop-all`, {
        method: "POST",
        headers: {
          origin: started.url,
          "content-type": "text/plain",
        },
        body: "hi",
      });
      expect(badContentType.status).toBe(415);

      // Client connect rejects foreign URLs (C-2)
      const foreignConnect = await fetch(`${started.url}/api/clients/cursor/connect`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ url: "https://evil.example/mcp" }),
      });
      expect(foreignConnect.status).toBe(400);

      // Secrets vault endpoints return masked values only
      const putSecret = await fetch(`${started.url}/api/secrets/HF_TOKEN`, {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ value: "hf_TestVaultSecret99999" }),
      });
      expect(putSecret.status).toBe(200);
      const putBody = (await putSecret.json()) as { secret: { isSet: boolean; preview: string } };
      expect(putBody.secret.isSet).toBe(true);
      expect(putBody.secret.preview).not.toContain("TestVaultSecret");

      const getSecrets = await fetch(`${started.url}/api/secrets`);
      expect(getSecrets.status).toBe(200);
      const rawText = await getSecrets.text();
      expect(rawText).not.toContain("TestVaultSecret");

      const delSecret = await fetch(`${started.url}/api/secrets/HF_TOKEN`, { method: "DELETE" });
      expect(delSecret.status).toBe(200);

      // Second-Pass regressions: mixed-case /API CSRF -> 415, cross-loopback host -> 403, PUT /api/policy persistence
      const mixedCaseCsrf = await fetch(`${started.url}/API/sessions/stop-all`, {
        method: "POST",
        headers: {
          origin: started.url,
          "content-type": "text/plain",
        },
        body: "hi",
      });
      expect(mixedCaseCsrf.status).toBe(415);

      const crossHostLoopback = await fetch(`${started.url}/api/sessions/stop-all`, {
        method: "POST",
        headers: {
          origin: `http://localhost:${started.port}`,
          "content-type": "application/json",
        },
        body: "{}",
      });
      expect(crossHostLoopback.status).toBe(403);

      const putPolicy = await fetch(`${started.url}/api/policy`, {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ balanceFloorCu: 19 }),
      });
      expect(putPolicy.status).toBe(200);
      const persistedState = new StateStore({ stateDir: path.join(dir, "state") });
      await persistedState.init();
      expect(persistedState.getPolicy().balanceFloorCu).toBe(19);
    } finally {
      await started?.close();
      await orchestrator.shutdown();
    }
  });

  it("enforces Second-Pass hardening for stopOrphan -s, vLLM prefix flags, macOS /private/etc, and quoted secrets", async () => {
    // stopOrphan passes -s flag
    const calls: string[][] = [];
    const provider = new ColabCliProvider({
      configDir: await makeTempDir(),
      execFn: async (_cmd, args) => {
        calls.push(args);
        return { exitCode: 0, stdout: "", stderr: "" };
      },
    });
    await provider.stopOrphan("m-s-orphan123");
    expect(calls[0]).toEqual(expect.arrayContaining(["stop", "-s", "m-s-orphan123"]));

    // vLLM prefix abbreviations and underscore flags blocked
    expect(findBlockedVllmArg(["--trust_remote_code"])).toBeTruthy();
    expect(findBlockedVllmArg(["--hos"])).toBeTruthy();
    expect(findBlockedVllmArg(["--mid"])).toBeTruthy();
    expect(findBlockedVllmArg(["--max-model-len", "4096"])).toBeNull();

    // macOS /private/etc blocked
    expect(() => assertPathNotSensitive("/private/etc/shadow")).toThrow(/protected|sensitive/i);

    // Quoted shell secrets & dynamic extra vault secrets redacted
    expect(
      redactSensitiveText("export HF_TOKEN='my_quoted_token_val' custom=SuperVaultSecret99", [
        "SuperVaultSecret99",
      ]),
    ).toBe("export HF_TOKEN=[REDACTED] custom=[REDACTED]");
  });
});
