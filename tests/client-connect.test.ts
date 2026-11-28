import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  DEFAULT_MCP_URL,
  MCP_REMOTE_PACKAGE,
  applyClientConnect,
  defaultConfigPath,
  inspectClientStatusAsync,
  invalidateClientStatusCache,
  mergeJsonMcpConfig,
  mergeTomlMcpConfig,
  planClientConnect,
} from "../src/cli/connect.js";

describe("colab-forge connect", () => {
  let tempDir: string;

  beforeEach(() => {
    tempDir = mkdtempSync(join(tmpdir(), "colab-forge-connect-"));
  });

  afterEach(() => {
    rmSync(tempDir, { recursive: true, force: true });
  });

  describe("defaultConfigPath", () => {
    it("resolves default paths for all supported clients", () => {
      expect(defaultConfigPath("claude-code", { home: "/tmp/home", env: {} })).toBe(
        "/tmp/home/.claude.json",
      );
      expect(defaultConfigPath("cursor", { home: "/tmp/home", env: {} })).toBe(
        "/tmp/home/.cursor/mcp.json",
      );
      expect(defaultConfigPath("codex", { home: "/tmp/home", env: {} })).toBe(
        "/tmp/home/.codex/config.toml",
      );
      expect(
        defaultConfigPath("claude-desktop", {
          home: "/tmp/home",
          platform: "darwin",
          env: {},
        }),
      ).toBe("/tmp/home/Library/Application Support/Claude/claude_desktop_config.json");
      expect(
        defaultConfigPath("claude-desktop", {
          home: "/tmp/home",
          platform: "linux",
          env: {},
        }),
      ).toBe("/tmp/home/.config/Claude/claude_desktop_config.json");
    });
  });

  describe("dry-run safety", () => {
    it("does not create files, parent dirs, or backups on --dry-run", () => {
      const target = join(tempDir, "nested", ".claude.json");
      const res = applyClientConnect({
        client: "claude-code",
        configPath: target,
        dryRun: true,
      });

      expect(res.dryRun).toBe(true);
      expect(res.changed).toBe(true);
      expect(res.backupPath).toBeUndefined();
      expect(existsSync(target)).toBe(false);
      expect(existsSync(`${target}.bak`)).toBe(false);

      const parsed = JSON.parse(res.after);
      expect(parsed.mcpServers["colab-forge"]).toEqual({
        type: "http",
        url: DEFAULT_MCP_URL,
      });
    });

    it("does not mutate an existing file on --dry-run", () => {
      const target = join(tempDir, "config.toml");
      const original = 'model = "o3"\n';
      writeFileSync(target, original, "utf8");

      const res = applyClientConnect({
        client: "codex",
        configPath: target,
        dryRun: true,
      });

      expect(res.dryRun).toBe(true);
      expect(res.changed).toBe(true);
      expect(res.after).toContain("[mcp_servers.colab-forge]");
      expect(readFileSync(target, "utf8")).toBe(original);
      expect(existsSync(`${target}.bak`)).toBe(false);
    });
  });

  describe("JSON clients (claude-code, cursor, claude-desktop)", () => {
    it("creates fresh config for claude-code, cursor, and claude-desktop", () => {
      const ccPath = join(tempDir, "cc", ".claude.json");
      const ccRes = applyClientConnect({
        client: "claude-code",
        configPath: ccPath,
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(ccRes.changed).toBe(true);
      expect(ccRes.backupPath).toBeUndefined();
      expect(JSON.parse(readFileSync(ccPath, "utf8"))).toEqual({
        mcpServers: {
          "colab-forge": { type: "http", url: "http://127.0.0.1:7860/mcp" },
        },
      });

      const cursorPath = join(tempDir, "cursor", "mcp.json");
      const cursorRes = applyClientConnect({
        client: "cursor",
        configPath: cursorPath,
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(cursorRes.changed).toBe(true);
      expect(JSON.parse(readFileSync(cursorPath, "utf8"))).toEqual({
        mcpServers: {
          "colab-forge": { url: "http://127.0.0.1:7860/mcp" },
        },
      });

      const desktopPath = join(tempDir, "desktop", "claude_desktop_config.json");
      const desktopRes = applyClientConnect({
        client: "claude-desktop",
        configPath: desktopPath,
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(desktopRes.changed).toBe(true);
      expect(JSON.parse(readFileSync(desktopPath, "utf8"))).toEqual({
        mcpServers: {
          "colab-forge": {
            command: "npx",
            args: [
              "-y",
              MCP_REMOTE_PACKAGE,
              "http://127.0.0.1:7860/mcp",
              "--transport",
              "http-only",
            ],
          },
        },
      });
    });

    it("preserves existing MCP servers and unrelated keys and creates .bak backup", () => {
      const target = join(tempDir, "mcp.json");
      const original = `${JSON.stringify(
        {
          theme: "dark",
          mcpServers: {
            existingServer: { url: "http://127.0.0.1:9999/mcp" },
          },
        },
        null,
        2,
      )}\n`;
      writeFileSync(target, original, "utf8");

      const res = applyClientConnect({
        client: "cursor",
        configPath: target,
        url: "http://127.0.0.1:7860/mcp",
      });

      expect(res.changed).toBe(true);
      expect(res.backupPath).toBe(`${target}.bak`);
      expect(existsSync(`${target}.bak`)).toBe(true);
      expect(readFileSync(`${target}.bak`, "utf8")).toBe(original);

      const updated = JSON.parse(readFileSync(target, "utf8"));
      expect(updated.theme).toBe("dark");
      expect(updated.mcpServers.existingServer).toEqual({ url: "http://127.0.0.1:9999/mcp" });
      expect(updated.mcpServers["colab-forge"]).toEqual({ url: "http://127.0.0.1:7860/mcp" });

      // Idempotent second call reports changed=false
      const second = applyClientConnect({
        client: "cursor",
        configPath: target,
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(second.changed).toBe(false);
    });

    it("removes only colab-forge on --remove and backs up before editing", () => {
      const target = join(tempDir, ".claude.json");
      const before = `${JSON.stringify(
        {
          mcpServers: {
            keepMe: { type: "http", url: "http://127.0.0.1:7777/mcp" },
            "colab-forge": { type: "http", url: "http://127.0.0.1:7860/mcp" },
          },
        },
        null,
        2,
      )}\n`;
      writeFileSync(target, before, "utf8");

      const res = applyClientConnect({
        client: "claude-code",
        configPath: target,
        remove: true,
      });

      expect(res.changed).toBe(true);
      expect(res.backupPath).toBe(`${target}.bak`);
      expect(readFileSync(`${target}.bak`, "utf8")).toBe(before);

      const after = JSON.parse(readFileSync(target, "utf8"));
      expect(after.mcpServers).toEqual({
        keepMe: { type: "http", url: "http://127.0.0.1:7777/mcp" },
      });
    });

    it("refuses malformed JSON without modifying file", () => {
      const target = join(tempDir, "broken.json");
      writeFileSync(target, "{ not valid json", "utf8");

      expect(() =>
        applyClientConnect({
          client: "claude-code",
          configPath: target,
        }),
      ).toThrow(/could not be parsed/i);
      expect(readFileSync(target, "utf8")).toBe("{ not valid json");
    });
  });

  describe("Codex TOML client", () => {
    it("creates fresh config.toml for codex", () => {
      const target = join(tempDir, ".codex", "config.toml");
      const res = applyClientConnect({
        client: "codex",
        configPath: target,
        url: "http://127.0.0.1:7860/mcp",
      });

      expect(res.changed).toBe(true);
      expect(res.backupPath).toBeUndefined();
      expect(readFileSync(target, "utf8")).toBe(
        '[mcp_servers.colab-forge]\nurl = "http://127.0.0.1:7860/mcp"\n',
      );
    });

    it("preserves existing TOML comments, settings, and other MCP servers, creates .bak, and removes cleanly", () => {
      const target = join(tempDir, "config.toml");
      const original = [
        "# User codex configuration",
        'model = "gpt-5"',
        "",
        "[mcp_servers.plughive]",
        'url = "http://127.0.0.1:7777/mcp"',
        "",
      ].join("\n");
      writeFileSync(target, original, "utf8");

      const added = applyClientConnect({
        client: "codex",
        configPath: target,
        url: "http://127.0.0.1:7860/mcp",
      });

      expect(added.changed).toBe(true);
      expect(added.backupPath).toBe(`${target}.bak`);
      expect(readFileSync(`${target}.bak`, "utf8")).toBe(original);

      const content = readFileSync(target, "utf8");
      expect(content).toContain("# User codex configuration");
      expect(content).toContain('model = "gpt-5"');
      expect(content).toContain("[mcp_servers.plughive]");
      expect(content).toContain('url = "http://127.0.0.1:7777/mcp"');
      expect(content).toContain("[mcp_servers.colab-forge]");
      expect(content).toContain('url = "http://127.0.0.1:7860/mcp"');

      // Updating URL replaces the section rather than duplicating it
      const updated = applyClientConnect({
        client: "codex",
        configPath: target,
        url: "http://127.0.0.1:8888/mcp",
      });
      expect(updated.changed).toBe(true);
      const updatedText = readFileSync(target, "utf8");
      expect(updatedText.match(/\[mcp_servers\.colab-forge\]/g)?.length).toBe(1);
      expect(updatedText).toContain('url = "http://127.0.0.1:8888/mcp"');

      // Removing cleans up only [mcp_servers.colab-forge]
      const removed = applyClientConnect({
        client: "codex",
        configPath: target,
        remove: true,
      });
      expect(removed.changed).toBe(true);
      const afterRemove = readFileSync(target, "utf8");
      expect(afterRemove).not.toContain("colab-forge");
      expect(afterRemove).toContain("[mcp_servers.plughive]");
      expect(afterRemove).toContain('url = "http://127.0.0.1:7777/mcp"');
    });

    it("handles pure merge helpers and URL validation", () => {
      const mergedJson = mergeJsonMcpConfig(null, "colab-forge", {
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(JSON.parse(mergedJson).mcpServers["colab-forge"].url).toBe(
        "http://127.0.0.1:7860/mcp",
      );

      const mergedToml = mergeTomlMcpConfig(
        '[mcp_servers."colab-forge"]\nurl = "http://old"\n\n[other]\nkey = true\n',
        "colab-forge",
        null,
      );
      expect(mergedToml).toBe("[other]\nkey = true\n");

      expect(() =>
        planClientConnect({
          client: "cursor",
          url: "ftp://invalid-scheme/mcp",
          configPath: join(tempDir, "mcp.json"),
        }),
      ).toThrow(/http:\/\/ or https:\/\//i);
    });
  });

  describe("security & async inspection hardening", () => {
    it("rejects symlink configs in planClientConnect and inspectClientStatusAsync", async () => {
      const realTarget = join(tempDir, "real-secret.json");
      const linkPath = join(tempDir, "symlink-config.json");
      writeFileSync(realTarget, JSON.stringify({ mcpServers: {} }), "utf8");
      symlinkSync(realTarget, linkPath);

      expect(() =>
        planClientConnect({
          client: "claude-code",
          configPath: linkPath,
        }),
      ).toThrow(/symlink/i);

      const status = await inspectClientStatusAsync("claude-code", { configPath: linkPath });
      expect(status.connected).toBe(false);
      expect(status.parseError).toMatch(/symlink/i);
    });

    it("writes .bak backups with 0o600 permissions and inspects JSON/TOML configs asynchronously", async () => {
      const jsonPath = join(tempDir, "claude.json");
      writeFileSync(jsonPath, JSON.stringify({ theme: "dark" }), "utf8");

      const beforeStatus = await inspectClientStatusAsync("claude-code", { configPath: jsonPath });
      expect(beforeStatus.exists).toBe(true);
      expect(beforeStatus.connected).toBe(false);

      const applied = applyClientConnect({
        client: "claude-code",
        configPath: jsonPath,
        url: "http://127.0.0.1:7860/mcp",
      });
      expect(applied.backupPath).toBe(`${jsonPath}.bak`);
      if (process.platform !== "win32") {
        expect(statSync(applied.backupPath!).mode & 0o777).toBe(0o600);
      }

      const afterStatus = await inspectClientStatusAsync("claude-code", { configPath: jsonPath });
      expect(afterStatus.exists).toBe(true);
      expect(afterStatus.connected).toBe(true);
      expect(afterStatus.parseError).toBeUndefined();

      const tomlPath = join(tempDir, "codex.toml");
      writeFileSync(tomlPath, '[mcp_servers.colab-forge]\nurl = "http://127.0.0.1:7860/mcp"\n');
      const tomlStatus = await inspectClientStatusAsync("codex", { configPath: tomlPath });
      expect(tomlStatus.exists).toBe(true);
      expect(tomlStatus.connected).toBe(true);
    });

    it("caches inspectClientStatusAsync by (path, mtimeMs, size) and invalidates on connect/disconnect", async () => {
      const target = join(tempDir, "cached-claude.json");
      writeFileSync(target, JSON.stringify({ theme: "dark" }), "utf8");

      const first = await inspectClientStatusAsync("claude-code", { configPath: target });
      expect(first.connected).toBe(false);

      // Second read hits cache and returns identical status
      const second = await inspectClientStatusAsync("claude-code", { configPath: target });
      expect(second).toEqual(first);

      // applyClientConnect invalidates cache immediately
      applyClientConnect({
        client: "claude-code",
        configPath: target,
        url: "http://127.0.0.1:7860/mcp",
      });
      const third = await inspectClientStatusAsync("claude-code", { configPath: target });
      expect(third.connected).toBe(true);

      // Explicit invalidation and removal
      applyClientConnect({
        client: "claude-code",
        configPath: target,
        remove: true,
      });
      invalidateClientStatusCache(target);
      const fourth = await inspectClientStatusAsync("claude-code", { configPath: target });
      expect(fourth.connected).toBe(false);
    });
  });
});
