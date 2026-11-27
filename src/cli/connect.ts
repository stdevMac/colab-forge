import { randomBytes } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";

export const CONNECT_CLIENTS = ["claude-code", "cursor", "codex", "claude-desktop"] as const;
export type ConnectClientId = (typeof CONNECT_CLIENTS)[number];

export const DEFAULT_MCP_URL = `http://${DEFAULT_DAEMON_HOST}:${DEFAULT_DAEMON_PORT}/mcp`;
export const DEFAULT_SERVER_NAME = "colab-forge";

const CONNECT_HELP = `Usage: colab-forge connect <client> [options]

Safely injects or removes the colab-forge MCP server entry in a local AI client's config file.
Automatically creates a .bak backup before modifying any existing config file.

Clients:
  claude-code      ~/.claude.json (JSON)
  cursor           ~/.cursor/mcp.json (JSON)
  codex            ~/.codex/config.toml (TOML)
  claude-desktop   Claude Desktop claude_desktop_config.json (JSON via mcp-remote)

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
  // claude-desktop connects to HTTP MCP servers via mcp-remote stdio bridge
  return {
    command: "npx",
    args: ["-y", "mcp-remote", url, "--transport", "http-only"],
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

/**
 * Safely inserts, replaces, or removes `[mcp_servers.<serverName>]` in a Codex TOML file
 * without clobbering unrelated sections, keys, or comments.
 */
export function mergeTomlMcpConfig(
  raw: string | null,
  serverName: string,
  url: string | null,
): string {
  const escaped = escapeRegExp(serverName);
  const headerRe = new RegExp(
    `^\\s*\\[mcp_servers\\.(?:${escaped}|"${escaped}"|'${escaped}')(?:\\.[A-Za-z0-9_.-]+)?\\]\\s*(?:#.*)?$`,
  );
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

export function planClientConnect(opts: ClientConnectOptions): ClientConnectPlan {
  const serverName = opts.serverName ?? DEFAULT_SERVER_NAME;
  const targetPath = opts.configPath
    ? resolve(opts.configPath)
    : defaultConfigPath(opts.client, {
        home: opts.home,
        platform: opts.platform,
        env: opts.env,
      });

  const before = existsSync(targetPath) ? readFileSync(targetPath, "utf8") : null;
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
    if (!existsSync(candidateBackup)) {
      assertNotSymlink(candidateBackup);
      copyFileSync(plan.path, candidateBackup);
      backupPath = candidateBackup;
    }
  }

  writeAtomic(plan.path, plan.after);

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
