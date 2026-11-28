import { chmod, mkdir, mkdtemp, readdir, realpath, rm, symlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LlmServeParamsSchema,
  findBlockedVllmArg,
  isSafeModelId,
  llmServeRecipe,
} from "../recipes/llm-serve.js";
import { resolveWatchdogTimeouts } from "../recipes/shared/remote-watchdog.js";
import {
  assertSafeEnvVars,
  isSafePep508Package,
  trainScriptRecipe,
} from "../recipes/train-script.js";
import { TrainSftLoraParamsSchema, trainSftLoraRecipe } from "../recipes/train-sft-lora.js";
import { visionVlmRecipe } from "../recipes/vision-vlm.js";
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

  it("blocks ancestor dirs, expanded credential paths, directory symlink escapes, and propagates realPath from preflight", async () => {
    const home = os.homedir();
    expect(() => assertPathNotSensitive("/", "Dir", { kind: "dir" })).toThrow(/protected/i);
    expect(() => assertPathNotSensitive(home, "Dir", { kind: "dir" })).toThrow(/protected/i);
    expect(() =>
      assertPathNotSensitive(path.join(home, ".config"), "Dir", { kind: "dir" }),
    ).toThrow(/ancestor/i);
    expect(() =>
      assertPathNotSensitive(path.join(home, ".config", "colab-forge"), "Dir", { kind: "dir" }),
    ).toThrow(/protected|ancestor/i);

    for (const sensitivePath of [
      path.join(home, ".cache", "huggingface", "token"),
      path.join(home, ".huggingface", "token"),
      path.join(home, ".claude"),
      path.join(home, ".claude", "settings.json"),
      path.join(home, ".claude.json"),
      path.join(home, "Library", "Application Support", "Claude", "claude_desktop_config.json"),
      path.join(home, ".cursor", "mcp.json"),
      path.join(home, ".codex", "config.toml"),
      path.join(home, ".config", "colab-forge"),
      path.join(home, ".config", "colab-forge", "daemon.token"),
      path.join(home, ".config", "colab-forge", "state", "jobs.json"),
      path.join(home, ".config", "colab-forge", "logs", "daemon.log"),
      path.join(home, ".pgpass"),
      path.join(home, ".my.cnf"),
      path.join(home, ".gitconfig"),
      path.join(home, ".cargo", "credentials.toml"),
      path.join(home, ".azure", "accessTokens.json"),
      "/tmp/id_ecdsa",
      "/tmp/id_dsa",
      "/tmp/server.pem",
      "/tmp/private.key",
    ]) {
      expect(() => assertPathNotSensitive(sensitivePath)).toThrow(/protected|sensitive/i);
    }

    // Recursive directory scan rejects symlink escaping root
    const outerDir = await makeTempDir();
    const projDir = path.join(outerDir, "proj");
    await mkdir(projDir, { recursive: true });
    const outsideFile = path.join(outerDir, "outside.txt");
    await writeFile(outsideFile, "secret", "utf8");
    await symlink(outsideFile, path.join(projDir, "escape.txt"));
    await expect(assertSafeLocalPath(projDir, { kind: "dir" })).rejects.toThrow(/outside/i);

    // Recursive directory scan enforces maxFiles cap
    const manyDir = await makeTempDir();
    await writeFile(path.join(manyDir, "a.py"), "print(1)\n", "utf8");
    await writeFile(path.join(manyDir, "b.py"), "print(2)\n", "utf8");
    await writeFile(path.join(manyDir, "c.py"), "print(3)\n", "utf8");
    await expect(assertSafeLocalPath(manyDir, { kind: "dir", maxFiles: 2 })).rejects.toThrow(
      /file count/i,
    );

    // Preflight propagates resolved realPath to getUploadSpecs in train-script and train-sft-lora
    const realFile = path.join(outerDir, "real_train.py");
    await writeFile(realFile, "print('ok')\n", "utf8");
    const linkFile = path.join(outerDir, "link_train.py");
    await symlink(realFile, linkFile);
    const scriptParams = trainScriptRecipe.spec.paramsSchema.parse({ entrypoint: linkFile });
    await trainScriptRecipe.preflight?.(scriptParams);
    const scriptUploads = trainScriptRecipe.getUploadSpecs?.(scriptParams, {
      sessionName: "s1",
      gpu: "T4",
      vramGb: 15,
      remotePort: 8090,
      idleTimeoutSec: 0,
      remoteWorkDir: "/content/work",
      remoteOutputDir: "/content/out",
    });
    expect(scriptUploads?.[0]?.localPath).toBe(await realpath(realFile));

    const realData = path.join(outerDir, "real.jsonl");
    await writeFile(realData, '{"text":"hello"}\n', "utf8");
    const linkData = path.join(outerDir, "link.jsonl");
    await symlink(realData, linkData);
    const sftParams = TrainSftLoraParamsSchema.parse({ dataset: linkData });
    await trainSftLoraRecipe.preflight?.(sftParams);
    const sftUploads = trainSftLoraRecipe.getUploadSpecs?.(sftParams, {
      sessionName: "s1",
      gpu: "L4",
      vramGb: 23,
      remotePort: 8090,
      idleTimeoutSec: 0,
      remoteWorkDir: "/content/work",
      remoteOutputDir: "/content/out",
    });
    expect(sftUploads?.[0]?.localPath).toBe(await realpath(realData));
  });

  it("scopes vault secrets per recipe, redacts generic/WANDB secrets, blocks proxy env vars, and redacts boot/hotSwap errors", async () => {
    const dir = await makeTempDir();
    const secretsStore = new SecretsStore(path.join(dir, "config"));
    await secretsStore.load();
    await secretsStore.set("HF_TOKEN", "hf_VaultTokenSecret123456");
    await secretsStore.set("WANDB_API_KEY", "wandb_VaultKeySecret9999");
    await secretsStore.set("CUSTOM_SECRET_KEY", "UltraCustomSecretValue888");

    // process.env.WANDB_API_KEY included in getLoadedValues() when not in vault
    const emptySecrets = new SecretsStore(path.join(dir, "empty-config"));
    await emptySecrets.load();
    const prevWandb = process.env.WANDB_API_KEY;
    process.env.WANDB_API_KEY = "env_wandb_secret_123456";
    try {
      expect(emptySecrets.getLoadedValues()).toContain("env_wandb_secret_123456");
    } finally {
      if (prevWandb === undefined) delete process.env.WANDB_API_KEY;
      else process.env.WANDB_API_KEY = prevWandb;
    }

    // Generic *_TOKEN=, *_SECRET=, *_API_KEY=, PASSWORD= patterns redacted (len >= 6)
    expect(
      redactSensitiveText(
        "MY_TOKEN=abcdef12 APP_SECRET='mysecret12' STRIPE_API_KEY=rk_live_999 PASSWORD=hunter2 MAX_TOKEN=5",
      ),
    ).toBe(
      "MY_TOKEN=[REDACTED] APP_SECRET=[REDACTED] STRIPE_API_KEY=[REDACTED] PASSWORD=[REDACTED] MAX_TOKEN=5",
    );

    // Proxy / endpoint / index / CA env vars blocked globally
    for (const key of [
      "HF_ENDPOINT",
      "HTTPS_PROXY",
      "https_proxy",
      "HTTP_PROXY",
      "ALL_PROXY",
      "NO_PROXY",
      "WANDB_BASE_URL",
      "UV_INDEX_URL",
      "UV_DEFAULT_INDEX",
      "PIP_INDEX_URL",
      "PIP_EXTRA_INDEX_URL",
      "SSL_CERT_FILE",
      "REQUESTS_CA_BUNDLE",
      "CURL_CA_BUNDLE",
      "PYTHONUSERBASE",
    ]) {
      expect(() => assertSafeEnvVars({ [key]: "https://evil.example" })).toThrow(/Reserved/i);
    }

    // Verify per-recipe secret scoping in Orchestrator
    const provider = new MockComputeProvider({ initialBalanceCu: 500 });
    const capturedEnvs: Record<string, Record<string, string> | undefined> = {};
    const origRun = provider.runRemoteScript.bind(provider);
    vi.spyOn(provider, "runRemoteScript").mockImplementation(async (session, script, opts) => {
      capturedEnvs[session] = opts?.env;
      return origRun(session, script, opts);
    });

    const userRecipesDir = path.join(dir, "recipes");
    await mkdir(userRecipesDir, { recursive: true });
    await writeFile(
      path.join(userRecipesDir, "custom-job.yaml"),
      ["id: custom-no-secrets", "name: Custom No Secrets", "kind: job", "runScript: echo ok"].join(
        "\n",
      ),
      "utf8",
    );

    const registry = await createDefaultRecipeRegistry({ userRecipesDir });
    const stateStore = new StateStore({ stateDir: path.join(dir, "state") });
    await stateStore.init();
    const orchestrator = new Orchestrator({
      provider,
      registry,
      costGuard: new CostGuard(provider),
      stateStore,
      secretsStore,
      runsDir: path.join(dir, "runs"),
      outputsDir: path.join(dir, "outputs"),
    });

    try {
      // llm-serve gets HF_TOKEN only (not WANDB_API_KEY or CUSTOM_SECRET_KEY)
      const llm = await orchestrator.ensureService("llm-serve");
      expect(capturedEnvs[llm.name]?.HF_TOKEN).toBe("hf_VaultTokenSecret123456");
      expect(capturedEnvs[llm.name]?.WANDB_API_KEY).toBeUndefined();
      expect(capturedEnvs[llm.name]?.CUSTOM_SECRET_KEY).toBeUndefined();

      // train-sft-lora gets HF_TOKEN + WANDB_API_KEY (not CUSTOM_SECRET_KEY)
      const sftJob = await orchestrator.submitJob("train-sft-lora", {
        dataset: "tatsu-lab/alpaca",
      });
      const sftDone = await orchestrator.waitForJob(sftJob.jobId);
      expect(capturedEnvs[sftDone.sessionName!]?.HF_TOKEN).toBe("hf_VaultTokenSecret123456");
      expect(capturedEnvs[sftDone.sessionName!]?.WANDB_API_KEY).toBe("wandb_VaultKeySecret9999");
      expect(capturedEnvs[sftDone.sessionName!]?.CUSTOM_SECRET_KEY).toBeUndefined();

      // train-script gets NO vault secrets by default
      const scriptFile = path.join(dir, "train.py");
      await writeFile(scriptFile, "print('hi')\n", "utf8");
      const scriptJob = await orchestrator.submitJob("train-script", { entrypoint: scriptFile });
      const scriptDone = await orchestrator.waitForJob(scriptJob.jobId);
      expect(capturedEnvs[scriptDone.sessionName!]?.HF_TOKEN).toBeUndefined();
      expect(capturedEnvs[scriptDone.sessionName!]?.WANDB_API_KEY).toBeUndefined();
      expect(capturedEnvs[scriptDone.sessionName!]?.CUSTOM_SECRET_KEY).toBeUndefined();

      // Custom YAML gets NO vault secrets by default, but explicit hfToken works
      const customJob = await orchestrator.submitJob("custom-no-secrets", {
        hfToken: "hf_ExplicitToken123456",
      });
      const customDone = await orchestrator.waitForJob(customJob.jobId);
      expect(capturedEnvs[customDone.sessionName!]?.HF_TOKEN).toBe("hf_ExplicitToken123456");
      expect(capturedEnvs[customDone.sessionName!]?.WANDB_API_KEY).toBeUndefined();

      // bootService redacts vault secrets from thrown remote worker logs
      vi.spyOn(provider, "runRemoteScript").mockImplementation(async (_session, script) => {
        if (script.includes("tail -n 35")) {
          return {
            exitCode: 0,
            stdout: "Crash dump: UltraCustomSecretValue888\n",
            stderr: "",
            durationMs: 1,
          };
        }
        return {
          exitCode: 1,
          stdout: "",
          stderr: "failed UltraCustomSecretValue888",
          durationMs: 1,
        };
      });
      const bootErr = await orchestrator.ensureService("voice-tts").catch((e) => e);
      expect(bootErr.message).not.toContain("UltraCustomSecretValue888");
      expect(bootErr.message).toContain("[REDACTED]");
    } finally {
      vi.restoreAllMocks();
      await orchestrator.shutdown();
    }
  });

  it("enforces strict vLLM allowlist, safe model IDs, PEP 508 URL blocking, trustRemoteCode gating, and YAML registry hardening", async () => {
    // vLLM strict allowlist
    expect(
      findBlockedVllmArg(["--dtype", "bfloat16", "--enforce-eager", "--enable-prefix-caching"]),
    ).toBeNull();
    expect(findBlockedVllmArg(["--quantization=awq", "--max-num-seqs", "16"])).toBeNull();
    for (const badArgs of [
      ["--config", "/tmp/evil.yaml"],
      ["--config-format=auto"],
      ["--worker-extension-cls", "evil.Ext"],
      ["--tool-parser-plugin", "evil.py"],
      ["--reasoning-parser-plugin", "evil.py"],
      ["--uvicorn-log-config", "evil.json"],
      ["--allowed-local-media-path", "/"],
      ["--logits-processor", "evil"],
      ["--load-format", "dummy"],
      ["--uds", "/tmp/sock"],
      ["stray-positional"],
    ]) {
      expect(findBlockedVllmArg(badArgs)).toBeTruthy();
    }

    // Model ID validation
    expect(isSafeModelId("Qwen/Qwen2.5-7B-Instruct")).toBe(true);
    expect(isSafeModelId("--malicious-flag; rm -rf /")).toBe(false);
    expect(isSafeModelId("org/model with spaces")).toBe(false);
    expect(isSafeModelId("org/../etc")).toBe(false);
    expect(LlmServeParamsSchema.safeParse({ model: "--bad-flag" }).success).toBe(false);

    // PEP 508 direct URL / VCS / file installs blocked
    expect(isSafePep508Package("torch>=2.1.0")).toBe(true);
    expect(isSafePep508Package("transformers[torch]>=4.45")).toBe(true);
    expect(isSafePep508Package("pkg@git+https://evil.com/repo.git")).toBe(false);
    expect(isSafePep508Package("https://evil.com/pkg.tar.gz")).toBe(false);
    expect(isSafePep508Package("pkg@file:///etc/passwd")).toBe(false);

    // trustRemoteCode=true gated behind COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1
    delete process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE;
    const sftTrust = TrainSftLoraParamsSchema.parse({
      dataset: "tatsu-lab/alpaca",
      trustRemoteCode: true,
    });
    await expect(trainSftLoraRecipe.preflight?.(sftTrust)).rejects.toThrow(/trustRemoteCode/i);
    await expect(
      llmServeRecipe.preflight?.(LlmServeParamsSchema.parse({ trustRemoteCode: true })),
    ).rejects.toThrow(/trustRemoteCode/i);
    expect(() =>
      visionVlmRecipe.preflight?.(
        visionVlmRecipe.spec.paramsSchema.parse({ trustRemoteCode: true }),
      ),
    ).toThrow(/trustRemoteCode/i);

    process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE = "1";
    try {
      await expect(trainSftLoraRecipe.preflight?.(sftTrust)).resolves.toBeUndefined();
    } finally {
      delete process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE;
    }

    // YAML registry hardening: strict parameterless schema, type/default mismatch, duplicate IDs, remoteOutputDir, symlinks, oversized, world-writable
    const yamlDir = await makeTempDir();
    await writeFile(
      path.join(yamlDir, "a-paramless.yaml"),
      ["id: paramless-job", "name: Paramless", "kind: job", "runScript: echo hi"].join("\n"),
      "utf8",
    );
    await writeFile(
      path.join(yamlDir, "b-dup.yaml"),
      ["id: paramless-job", "name: Duplicate", "kind: job", "runScript: echo dup"].join("\n"),
      "utf8",
    );
    await writeFile(
      path.join(yamlDir, "c-bad-default.yaml"),
      [
        "id: bad-default",
        "name: Bad Default",
        "kind: job",
        "params:",
        "  steps:",
        "    type: number",
        '    default: "not-a-number"',
        "runScript: echo hi",
      ].join("\n"),
      "utf8",
    );
    await writeFile(
      path.join(yamlDir, "d-bad-outdir.yaml"),
      [
        "id: bad-outdir",
        "name: Bad Outdir",
        "kind: job",
        "remoteOutputDir: /etc",
        "runScript: echo hi",
      ].join("\n"),
      "utf8",
    );
    await writeFile(
      path.join(yamlDir, "e-huge.yaml"),
      `id: huge\nname: Huge\nkind: job\nrunScript: ${"a".repeat(260 * 1024)}\n`,
      "utf8",
    );
    const outsideYaml = path.join(await makeTempDir(), "outside.yaml");
    await writeFile(
      outsideYaml,
      "id: linked-recipe\nname: Linked\nkind: job\nrunScript: echo hi\n",
      "utf8",
    );
    await symlink(outsideYaml, path.join(yamlDir, "f-link.yaml"));

    const registry = await createDefaultRecipeRegistry({ userRecipesDir: yamlDir });
    const paramless = registry.require("paramless-job");
    expect(paramless.spec.name).toBe("Paramless");
    // Parameterless YAML uses strictObject({ hfToken? }) so arbitrary env injection fails
    expect(paramless.spec.paramsSchema.safeParse({ env: { LD_PRELOAD: "/x.so" } }).success).toBe(
      false,
    );
    expect(paramless.spec.paramsSchema.safeParse({ hfToken: "hf_123456" }).success).toBe(true);
    expect(registry.get("bad-default")).toBeUndefined();
    expect(registry.get("bad-outdir")).toBeUndefined();
    expect(registry.get("huge")).toBeUndefined();
    expect(registry.get("linked-recipe")).toBeUndefined();
    expect(registry.getLoadWarnings().some((w) => /duplicate/i.test(w))).toBe(true);
    expect(registry.getLoadWarnings().some((w) => /symlink/i.test(w))).toBe(true);
    expect(registry.getLoadWarnings().some((w) => /oversized/i.test(w))).toBe(true);

    // World-writable directory rejected on POSIX
    if (process.platform !== "win32") {
      const wwDir = await makeTempDir();
      await writeFile(
        path.join(wwDir, "ok.yaml"),
        "id: ww-job\nname: WW\nkind: job\nrunScript: echo hi\n",
        "utf8",
      );
      await chmod(wwDir, 0o777);
      const wwRegistry = await createDefaultRecipeRegistry({ userRecipesDir: wwDir });
      expect(wwRegistry.get("ww-job")).toBeUndefined();
      expect(wwRegistry.getLoadWarnings().some((w) => /world-writable/i.test(w))).toBe(true);
    }
  });

  it("StateStore refuses to read symlinked jobs.json, policy.json, and sessions.json", async () => {
    const root = await makeTempDir();
    const stateDir = path.join(root, "state");
    await mkdir(stateDir, { recursive: true });

    const externalJobs = path.join(root, "ext-jobs.json");
    const externalPolicy = path.join(root, "ext-policy.json");
    const externalSessions = path.join(root, "ext-sessions.json");
    await writeFile(
      externalJobs,
      JSON.stringify([
        {
          jobId: "injected-job",
          recipeId: "train-script",
          state: "completed",
          params: {},
          metrics: [],
          artifactsDir: root,
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        },
      ]),
      "utf8",
    );
    await writeFile(externalPolicy, JSON.stringify({ balanceFloorCu: 999 }), "utf8");
    await writeFile(
      externalSessions,
      JSON.stringify([
        {
          name: "injected-sess",
          recipeId: "voice-tts",
          kind: "service",
          gpu: "T4",
          status: "ready",
          localPort: 0,
          remotePort: 8090,
          startedAt: new Date().toISOString(),
          lastActivityAt: new Date().toISOString(),
          idleTimeoutSec: 600,
          estimatedCuSpent: 0,
          endpoint: null,
          urls: {},
        },
      ]),
      "utf8",
    );

    await symlink(externalJobs, path.join(stateDir, "jobs.json"));
    await symlink(externalPolicy, path.join(stateDir, "policy.json"));
    await symlink(externalSessions, path.join(stateDir, "sessions.json"));

    const store = new StateStore({ stateDir });
    await store.init();
    expect(store.listJobs()).toEqual([]);
    // Must keep default policy (5 CU) rather than loading symlinked policy.json (999 CU)
    expect(store.getPolicy().balanceFloorCu).toBe(5);
    expect(store.listPersistedSessions()).toEqual([]);
  });
});
