import { randomBytes } from "node:crypto";
import { lstatSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { lstat as lstatAsync, readFile as readFileAsync } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";

export const CONNECT_CLIENTS = ["claude-code", "cursor", "codex", "claude-desktop"] as const;
export type ConnectClientId = (typeof CONNECT_CLIENTS)[number];

export const DEFAULT_MCP_URL = `http://${DEFAULT_DAEMON_HOST}:${DEFAULT_DAEMON_PORT}/mcp`;
export const DEFAULT_SERVER_NAME = "colab-forge";
export const MCP_REMOTE_PACKAGE = "mcp-remote@0.1.15";
export const MAX_CLIENT_CONFIG_BYTES = 5 * 1024 * 1024;

const CONNECT_HELP = `Usage: colab-forge connect <client> [options]

Safely injects or removes the colab-forge MCP server entry in a local AI client's config file.
Automatically creates a .bak backup before modifying any existing config file.

Clients:
  claude-code      ~/.claude.json (JSON)
  cursor           ~/.cursor/mcp.json (JSON)
  codex            ~/.codex/config.toml (TOML)
  claude-desktop   Claude Desktop claude_desktop_config.json (JSON via ${MCP_REMOTE_PACKAGE})

Options:
  --url <url>           MCP server URL (default: ${DEFAULT_MCP_URL})
  --dry-run             Print resulting config without modifying disk
  --remove              Remove colab-forge entry instead of adding it
  --config-path <path>  Override target config file path
  -h, --help            Show this help
`;

export interface DefaultPathOptions {
  home?: string;
  platform?: NodeJS.Platform;
  env?: Record<string, string | undefined>;
}

export interface ClientConnectOptions {
  client: ConnectClientId;
  url?: string;
  serverName?: string;
  remove?: boolean;
  dryRun?: boolean;
  configPath?: string;
  home?: string;
  platform?: NodeJS.Platform;
  env?: Record<string, string | undefined>;
}

export interface ClientConnectPlan {
  client: ConnectClientId;
  path: string;
  before: string | null;
  after: string;
  changed: boolean;
}

export interface ClientConnectResult extends ClientConnectPlan {
  dryRun: boolean;
  backupPath?: string;
}

export interface ClientInspectionStatus {
  id: ConnectClientId;
  path: string;
  exists: boolean;
  connected: boolean;
  parseError?: string;
}

export function isConnectClientId(value: string): value is ConnectClientId {
  return (CONNECT_CLIENTS as readonly string[]).includes(value);
}

export function defaultConfigPath(client: ConnectClientId, opts: DefaultPathOptions = {}): string {
  const home = opts.home ?? homedir();
  const platform = opts.platform ?? process.platform;
  const env = opts.env ?? process.env;

  switch (client) {
    case "claude-code": {
      const dir = env.CLAUDE_CONFIG_DIR;
      return dir ? join(dir, ".claude.json") : join(home, ".claude.json");
    }
    case "cursor":
      return join(home, ".cursor", "mcp.json");
    case "codex":
      return join(env.CODEX_HOME ?? join(home, ".codex"), "config.toml");
    case "claude-desktop":
      if (platform === "win32") {
        return join(
          env.APPDATA ?? join(home, "AppData", "Roaming"),
          "Claude",
          "claude_desktop_config.json",
        );
      }
      if (platform === "darwin") {
        return join(home, "Library", "Application Support", "Claude", "claude_desktop_config.json");
      }
      return join(home, ".config", "Claude", "claude_desktop_config.json");
  }
}

export function validateMcpUrl(rawUrl: string): string {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(`Invalid MCP URL: "${rawUrl}"`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`MCP URL must use http:// or https:// (got "${rawUrl}")`);
  }
  return parsed.toString();
}

function buildJsonEntry(
  client: Exclude<ConnectClientId, "codex">,
  url: string,
): Record<string, unknown> {
  if (client === "claude-code") {
    return { type: "http", url };
  }
  if (client === "cursor") {
    return { url };
  }
  // claude-desktop connects to HTTP MCP servers via a pinned mcp-remote stdio bridge
  return {
    command: "npx",
    args: ["-y", MCP_REMOTE_PACKAGE, url, "--transport", "http-only"],
  };
}

export function mergeJsonMcpConfig(
  raw: string | null,
  serverName: string,
  entry: Record<string, unknown> | null,
): string {
  let root: Record<string, unknown> = {};
  if (raw !== null && raw.trim().length > 0) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (err: unknown) {
      throw new Error(
        `Existing JSON config could not be parsed: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Existing JSON config root must be a JSON object.");
    }
    root = { ...(parsed as Record<string, unknown>) };
  }

  const existingSection = root.mcpServers;
  if (
    existingSection !== undefined &&
    (typeof existingSection !== "object" ||
      existingSection === null ||
      Array.isArray(existingSection))
  ) {
    throw new Error('Existing "mcpServers" field must be a JSON object.');
  }

  const servers: Record<string, unknown> = existingSection
    ? { ...(existingSection as Record<string, unknown>) }
    : {};

  if (entry === null) {
    delete servers[serverName];
    if (Object.keys(servers).length === 0 && existingSection !== undefined) {
      root.mcpServers = {};
    } else if (existingSection !== undefined) {
      root.mcpServers = servers;
    }
  } else {
    servers[serverName] = entry;
    root.mcpServers = servers;
  }

  return `${JSON.stringify(root, null, 2)}\n`;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function tomlString(value: string): string {
  return JSON.stringify(value);
}

function buildTomlHeaderRegex(serverName: string): RegExp {
  const escaped = escapeRegExp(serverName);
  return new RegExp(
    `^\\s*\\[mcp_servers\\.(?:${escaped}|"${escaped}"|'${escaped}')(?:\\.[A-Za-z0-9_.-]+)?\\]\\s*(?:#.*)?$`,
  );
}

/**
 * Safely inserts, replaces, or removes `[mcp_servers.<serverName>]` in a Codex TOML file
 * without clobbering unrelated sections, keys, or comments.
 */
export function mergeTomlMcpConfig(
  raw: string | null,
  serverName: string,
  url: string | null,
): string {
  const headerRe = buildTomlHeaderRegex(serverName);
  const anyTableHeaderRe = /^\s*\[(?:\[)?[^\]]+\](?:\])?\s*(?:#.*)?$/;

  const lines = raw === null ? [] : raw.replace(/\r\n/g, "\n").split("\n");
  // Drop trailing single empty element caused by trailing newline so we can reconstruct cleanly
  if (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }

  const kept: string[] = [];
  let inTargetSection = false;

  for (const line of lines) {
    if (headerRe.test(line)) {
      inTargetSection = true;
      continue;
    }
    if (inTargetSection && anyTableHeaderRe.test(line)) {
      inTargetSection = false;
    }
    if (!inTargetSection) {
      kept.push(line);
    }
  }

  // Trim trailing blank lines left behind when a removed section was at EOF
  while (kept.length > 0 && kept[kept.length - 1]?.trim() === "") {
    kept.pop();
  }

  if (url !== null) {
    if (kept.length > 0) {
      kept.push("");
    }
    kept.push(`[mcp_servers.${serverName}]`);
    kept.push(`url = ${tomlString(url)}`);
  }

  return kept.length > 0 ? `${kept.join("\n")}\n` : "";
}

function readExistingConfigSafelySync(filePath: string): string | null {
  let st: ReturnType<typeof lstatSync>;
  try {
    st = lstatSync(filePath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
      return null;
    }
    throw err;
  }

  if (st.isSymbolicLink()) {
    throw new Error(`Refusing to read symlink config file: ${filePath}`);
  }
  if (!st.isFile()) {
    throw new Error(`Refusing to read non-regular config file: ${filePath}`);
  }
  if (st.size > MAX_CLIENT_CONFIG_BYTES) {
    throw new Error(
      `Client config file "${filePath}" exceeds maximum allowed size (${MAX_CLIENT_CONFIG_BYTES} bytes).`,
    );
  }
  return readFileSync(filePath, "utf8");
}

interface ClientStatusCacheEntry {
  mtimeMs: number;
  size: number;
  status: ClientInspectionStatus;
}

const clientStatusCache = new Map<string, ClientStatusCacheEntry>();

export function invalidateClientStatusCache(configPath?: string): void {
  if (!configPath) {
    clientStatusCache.clear();
    return;
  }
  const resolved = resolve(configPath);
  for (const key of clientStatusCache.keys()) {
    if (key.endsWith(`:${resolved}`)) {
      clientStatusCache.delete(key);
    }
  }
}

/**
 * Asynchronously inspects whether `serverName` is configured in a client's config file
 * without re-serializing large JSON files (such as `~/.claude.json`), cached by `(path, mtimeMs, size)`.
 */
export async function inspectClientStatusAsync(
  client: ConnectClientId,
  opts: DefaultPathOptions & { configPath?: string; serverName?: string } = {},
): Promise<ClientInspectionStatus> {
  const serverName = opts.serverName ?? DEFAULT_SERVER_NAME;
  const configPath = opts.configPath ? resolve(opts.configPath) : defaultConfigPath(client, opts);
  const cacheKey = `${client}:${serverName}:${configPath}`;

  let st: Awaited<ReturnType<typeof lstatAsync>>;
  try {
    st = await lstatAsync(configPath);
  } catch (err) {
    clientStatusCache.delete(cacheKey);
    if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
      return { id: client, path: configPath, exists: false, connected: false };
    }
    return {
      id: client,
      path: configPath,
      exists: false,
      connected: false,
      parseError: err instanceof Error ? err.message : String(err),
    };
  }

  if (st.isSymbolicLink()) {
    clientStatusCache.delete(cacheKey);
    return {
      id: client,
      path: configPath,
      exists: true,
      connected: false,
      parseError: `Refusing to read symlink config file: ${configPath}`,
    };
  }
  if (!st.isFile()) {
    clientStatusCache.delete(cacheKey);
    return {
      id: client,
      path: configPath,
      exists: true,
      connected: false,
      parseError: `Refusing to read non-regular config file: ${configPath}`,
    };
  }
  if (st.size > MAX_CLIENT_CONFIG_BYTES) {
    clientStatusCache.delete(cacheKey);
    return {
      id: client,
      path: configPath,
      exists: true,
      connected: false,
      parseError: `Client config file exceeds maximum allowed size (${MAX_CLIENT_CONFIG_BYTES} bytes).`,
    };
  }

  const cached = clientStatusCache.get(cacheKey);
  if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) {
    return { ...cached.status };
  }

  let raw: string;
  try {
    raw = await readFileAsync(configPath, "utf8");
  } catch (err) {
    return {
      id: client,
      path: configPath,
      exists: true,
      connected: false,
      parseError: err instanceof Error ? err.message : String(err),
    };
  }

  let result: ClientInspectionStatus;
  if (client === "codex") {
    const headerRe = buildTomlHeaderRegex(serverName);
    const connected = raw
      .replace(/\r\n/g, "\n")
      .split("\n")
      .some((line) => headerRe.test(line));
    result = { id: client, path: configPath, exists: true, connected };
  } else if (raw.trim().length === 0) {
    result = { id: client, path: configPath, exists: true, connected: false };
  } else {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        result = {
          id: client,
          path: configPath,
          exists: true,
          connected: false,
          parseError: "Existing JSON config root must be a JSON object.",
        };
      } else {
        const mcpServers = (parsed as Record<string, unknown>).mcpServers;
        if (
          mcpServers !== undefined &&
          (typeof mcpServers !== "object" || mcpServers === null || Array.isArray(mcpServers))
        ) {
          result = {
            id: client,
            path: configPath,
            exists: true,
            connected: false,
            parseError: 'Existing "mcpServers" field must be a JSON object.',
          };
        } else {
          const connected = Boolean(
            mcpServers && Object.prototype.hasOwnProperty.call(mcpServers, serverName),
          );
          result = { id: client, path: configPath, exists: true, connected };
        }
      }
    } catch (err) {
      result = {
        id: client,
        path: configPath,
        exists: true,
        connected: false,
        parseError: `Existing JSON config could not be parsed: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  clientStatusCache.set(cacheKey, {
    mtimeMs: st.mtimeMs,
    size: st.size,
    status: result,
  });
  return { ...result };
}

export function planClientConnect(opts: ClientConnectOptions): ClientConnectPlan {
  const serverName = opts.serverName ?? DEFAULT_SERVER_NAME;
  const targetPath = opts.configPath
    ? resolve(opts.configPath)
    : defaultConfigPath(opts.client, {
        home: opts.home,
        platform: opts.platform,
        env: opts.env,
      });

  const before = readExistingConfigSafelySync(targetPath);
  const validatedUrl = opts.remove ? null : validateMcpUrl(opts.url ?? DEFAULT_MCP_URL);

  const after =
    opts.client === "codex"
      ? mergeTomlMcpConfig(before, serverName, validatedUrl)
      : mergeJsonMcpConfig(
          before,
          serverName,
          validatedUrl ? buildJsonEntry(opts.client, validatedUrl) : null,
        );

  const changed = before === null ? !opts.remove : before !== after;
  return {
    client: opts.client,
    path: targetPath,
    before,
    after,
    changed,
  };
}

function assertNotSymlink(filePath: string): void {
  try {
    const st = lstatSync(filePath);
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to modify symlink config file: ${filePath}`);
    }
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      throw err;
    }
  }
}

function writeAtomic(filePath: string, content: string): void {
  assertNotSymlink(filePath);
  mkdirSync(dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${randomBytes(6).toString("hex")}.tmp`;
  writeFileSync(tmpPath, content, { encoding: "utf8", flag: "wx", mode: 0o600 });
  try {
    renameSync(tmpPath, filePath);
  } catch (err) {
    try {
      unlinkSync(tmpPath);
    } catch {
      // ignore temp cleanup failure
    }
    throw err;
  }
}

export function applyClientConnect(opts: ClientConnectOptions): ClientConnectResult {
  const plan = planClientConnect(opts);

  if (opts.dryRun || !plan.changed) {
    return {
      ...plan,
      dryRun: Boolean(opts.dryRun),
    };
  }

  assertNotSymlink(plan.path);

  let backupPath: string | undefined;
  if (plan.before !== null) {
    const candidateBackup = `${plan.path}.bak`;
    try {
      // Atomically create backup without following symlinks and with restrictive 0o600 permissions
      writeFileSync(candidateBackup, plan.before, {
        encoding: "utf8",
        flag: "wx",
        mode: 0o600,
      });
      backupPath = candidateBackup;
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "EEXIST") {
        throw err;
      }
    }
  }

  writeAtomic(plan.path, plan.after);
  invalidateClientStatusCache(plan.path);

  return {
    ...plan,
    dryRun: false,
    ...(backupPath ? { backupPath } : {}),
  };
}

export async function runConnectCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      url: { type: "string" },
      "dry-run": { type: "boolean", default: false },
      remove: { type: "boolean", default: false },
      "config-path": { type: "string" },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help || positionals.length === 0) {
    console.log(CONNECT_HELP);
    return values.help ? 0 : 2;
  }

  const rawClient = positionals[0]!;
  if (!isConnectClientId(rawClient)) {
    console.error(
      `Unsupported client "${rawClient}". Expected one of: ${CONNECT_CLIENTS.join(", ")}`,
    );
    return 2;
  }

  const result = applyClientConnect({
    client: rawClient,
    url: values.url ?? DEFAULT_MCP_URL,
    dryRun: values["dry-run"],
    remove: values.remove,
    configPath: values["config-path"],
  });

  if (result.dryRun) {
    console.log(`[dry-run] ${result.path} (${result.changed ? "would change" : "no changes"}):\n`);
    console.log(result.after);
    return 0;
  }

  if (!result.changed) {
    console.log(
      values.remove
        ? `No "${DEFAULT_SERVER_NAME}" entry found in ${result.path}.`
        : `Already configured in ${result.path}.`,
    );
    return 0;
  }

  console.log(
    values.remove
      ? `Removed "${DEFAULT_SERVER_NAME}" from ${result.path}`
      : `Connected "${rawClient}" in ${result.path}`,
  );
  if (result.backupPath) {
    console.log(`Backup saved to ${result.backupPath}`);
  }
  return 0;
}
