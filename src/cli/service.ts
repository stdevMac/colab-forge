import { execFileSync } from "node:child_process";
import { existsSync, lstatSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT } from "../core/types.js";

export const LAUNCH_AGENT_LABEL = "io.colab-forge.daemon";
export const SYSTEMD_UNIT_NAME = "colab-forge.service";

const SERVICE_HELP = `Usage: colab-forge service <install|status|uninstall> [--port ${DEFAULT_DAEMON_PORT}] [--dry-run]

Manages the OS user login service for the colab-forge daemon:
  macOS: ~/Library/LaunchAgents/${LAUNCH_AGENT_LABEL}.plist
  Linux: ~/.config/systemd/user/${SYSTEMD_UNIT_NAME}
`;

export interface ServiceDefinition {
  platform: NodeJS.Platform;
  filePath: string;
  content: string;
  logsDir: string;
  workingDir: string;
  outputsDir: string;
  runsDir: string;
  startCommands: Array<[string, string[]]>;
  stopCommands: Array<[string, string[]]>;
  queryCommand: [string, string[]];
}

function escapeXml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/**
 * Escapes a value for use inside a quoted systemd unit directive or Environment="KEY=VALUE".
 * Strips/rejects CR/LF/NUL to prevent unit-directive injection, and escapes `\`, `"`, and `%`.
 */
export function escapeSystemdValue(text: string): string {
  return text
    .replace(/[\0\r\n]+/g, " ")
    .replace(/\\/g, "\\\\")
    .replace(/"/g, '\\"')
    .replace(/%/g, "%%");
}

function resolveServiceDataDir(home: string, platform: NodeJS.Platform): string {
  if (platform === "darwin") {
    return join(home, "Library", "Application Support", "colab-forge");
  }
  return join(home, ".local", "share", "colab-forge");
}

export function buildLaunchAgentPlist(opts: {
  nodePath: string;
  cliPath: string;
  port: number;
  logsDir: string;
  workingDir?: string;
  outputsDir?: string;
  runsDir?: string;
  pathEnv?: string;
}): string {
  const workingDir = opts.workingDir ?? dirname(opts.logsDir);
  const outputsDir = opts.outputsDir ?? join(workingDir, "outputs");
  const runsDir = opts.runsDir ?? join(workingDir, "runs");
  const pathEntry = opts.pathEnv
    ? `    <key>PATH</key><string>${escapeXml(opts.pathEnv)}</string>\n`
    : "";
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LAUNCH_AGENT_LABEL}</string>
  <key>WorkingDirectory</key>
  <string>${escapeXml(workingDir)}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${escapeXml(opts.nodePath)}</string>
    <string>${escapeXml(opts.cliPath)}</string>
    <string>start</string>
    <string>--port</string>
    <string>${opts.port}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
${pathEntry}    <key>COLAB_FORGE_PORT</key><string>${opts.port}</string>
    <key>COLAB_FORGE_OUTPUTS_DIR</key><string>${escapeXml(outputsDir)}</string>
    <key>COLAB_FORGE_RUNS_DIR</key><string>${escapeXml(runsDir)}</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>StandardOutPath</key>
  <string>${escapeXml(join(opts.logsDir, "stdout.log"))}</string>
  <key>StandardErrorPath</key>
  <string>${escapeXml(join(opts.logsDir, "stderr.log"))}</string>
</dict>
</plist>
`;
}

export function buildSystemdUserUnit(opts: {
  nodePath: string;
  cliPath: string;
  port: number;
  workingDir?: string;
  outputsDir?: string;
  runsDir?: string;
  pathEnv?: string;
}): string {
  const workingDir = opts.workingDir ?? resolveServiceDataDir(homedir(), "linux");
  const outputsDir = opts.outputsDir ?? join(workingDir, "outputs");
  const runsDir = opts.runsDir ?? join(workingDir, "runs");
  const pathLine = opts.pathEnv ? `Environment="PATH=${escapeSystemdValue(opts.pathEnv)}"\n` : "";
  return `[Unit]
Description=colab-forge daemon (local GPU orchestration & MCP server)
After=network-online.target

[Service]
Type=simple
WorkingDirectory="${escapeSystemdValue(workingDir)}"
ExecStart="${escapeSystemdValue(opts.nodePath)}" "${escapeSystemdValue(opts.cliPath)}" start --port ${opts.port}
${pathLine}Environment="COLAB_FORGE_PORT=${opts.port}"
Environment="COLAB_FORGE_OUTPUTS_DIR=${escapeSystemdValue(outputsDir)}"
Environment="COLAB_FORGE_RUNS_DIR=${escapeSystemdValue(runsDir)}"
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
`;
}

function resolveCliEntry(): string {
  const here = fileURLToPath(import.meta.url);
  const builtCandidate = resolve(dirname(here), "..", "cli.js");
  if (here.endsWith(".js") && existsSync(builtCandidate)) {
    return builtCandidate;
  }
  return resolve(dirname(here), "..", "..", "dist", "src", "cli.js");
}

function assertNotSymlinkPath(filePath: string): void {
  try {
    const st = lstatSync(filePath);
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to write service file through symlink: ${filePath}`);
    }
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      throw err;
    }
  }
}

export function buildServiceDefinition(opts: {
  port: number;
  home?: string;
  platform?: NodeJS.Platform;
  uid?: number;
  nodePath?: string;
  cliPath?: string;
  pathEnv?: string;
}): ServiceDefinition {
  const home = opts.home ?? homedir();
  const platform = opts.platform ?? process.platform;
  const nodePath = opts.nodePath ?? process.execPath;
  const cliPath = opts.cliPath ?? resolveCliEntry();
  const logsDir = join(home, ".config", "colab-forge", "logs");
  const workingDir = resolveServiceDataDir(home, platform);
  const outputsDir = join(workingDir, "outputs");
  const runsDir = join(workingDir, "runs");
  const pathEnv = opts.pathEnv ?? process.env.PATH;

  if (platform === "darwin") {
    const filePath = join(home, "Library", "LaunchAgents", `${LAUNCH_AGENT_LABEL}.plist`);
    const domain = `gui/${opts.uid ?? (typeof process.getuid === "function" ? process.getuid() : 501)}`;
    return {
      platform,
      filePath,
      logsDir,
      workingDir,
      outputsDir,
      runsDir,
      content: buildLaunchAgentPlist({
        nodePath,
        cliPath,
        port: opts.port,
        logsDir,
        workingDir,
        outputsDir,
        runsDir,
        pathEnv,
      }),
      stopCommands: [["launchctl", ["bootout", `${domain}/${LAUNCH_AGENT_LABEL}`]]],
      startCommands: [["launchctl", ["bootstrap", domain, filePath]]],
      queryCommand: ["launchctl", ["print", `${domain}/${LAUNCH_AGENT_LABEL}`]],
    };
  }

  if (platform === "linux") {
    const filePath = join(home, ".config", "systemd", "user", SYSTEMD_UNIT_NAME);
    return {
      platform,
      filePath,
      logsDir,
      workingDir,
      outputsDir,
      runsDir,
      content: buildSystemdUserUnit({
        nodePath,
        cliPath,
        port: opts.port,
        workingDir,
        outputsDir,
        runsDir,
        pathEnv,
      }),
      stopCommands: [["systemctl", ["--user", "disable", "--now", SYSTEMD_UNIT_NAME]]],
      startCommands: [
        ["systemctl", ["--user", "daemon-reload"]],
        ["systemctl", ["--user", "enable", "--now", SYSTEMD_UNIT_NAME]],
      ],
      queryCommand: ["systemctl", ["--user", "is-active", "--quiet", SYSTEMD_UNIT_NAME]],
    };
  }

  throw new Error(`OS service management is supported on macOS and Linux (got "${platform}").`);
}

function execSilent(cmd: string, args: string[]): { ok: boolean; stderr: string } {
  try {
    execFileSync(cmd, args, { stdio: ["ignore", "pipe", "pipe"], encoding: "utf8" });
    return { ok: true, stderr: "" };
  } catch (err: unknown) {
    const e = err as { stderr?: string; message?: string };
    return { ok: false, stderr: (e.stderr ?? e.message ?? "").trim() };
  }
}

async function isDaemonHealthy(port: number): Promise<boolean> {
  try {
    const res = await fetch(`http://${DEFAULT_DAEMON_HOST}:${port}/api/health`, {
      signal: AbortSignal.timeout(1500),
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function runServiceCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    options: {
      port: { type: "string" },
      "dry-run": { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help || positionals.length === 0) {
    console.log(SERVICE_HELP);
    return values.help ? 0 : 2;
  }

  const action = positionals[0]!;
  if (action !== "install" && action !== "status" && action !== "uninstall") {
    console.error(`Unknown service action "${action}". Expected: install, status, or uninstall.`);
    return 2;
  }

  let port = DEFAULT_DAEMON_PORT;
  if (values.port !== undefined) {
    const trimmed = values.port.trim();
    const parsed = Number.parseInt(trimmed, 10);
    if (!/^\d+$/.test(trimmed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
      console.error(`Invalid --port value: "${values.port}" (expected integer 1..65535)`);
      return 2;
    }
    port = parsed;
  }
  const def = buildServiceDefinition({ port });

  if (action === "status") {
    const installed = existsSync(def.filePath);
    const serviceActive = installed && execSilent(def.queryCommand[0], def.queryCommand[1]).ok;
    const healthy = await isDaemonHealthy(port);
    console.log(`Service file: ${installed ? def.filePath : "not installed"}`);
    console.log(`OS manager:   ${serviceActive ? "running" : "stopped"}`);
    console.log(
      `Daemon HTTP:  ${healthy ? `healthy on http://${DEFAULT_DAEMON_HOST}:${port}` : "not reachable"}`,
    );
    return installed && serviceActive ? 0 : 1;
  }

  if (values["dry-run"]) {
    console.log(`# ${def.filePath}`);
    console.log(def.content);
    const cmds =
      action === "install" ? [...def.stopCommands, ...def.startCommands] : def.stopCommands;
    for (const [cmd, args] of cmds) {
      console.log(`$ ${cmd} ${args.join(" ")}`);
    }
    return 0;
  }

  if (action === "install") {
    mkdirSync(def.logsDir, { recursive: true });
    mkdirSync(def.workingDir, { recursive: true });
    mkdirSync(def.outputsDir, { recursive: true });
    mkdirSync(def.runsDir, { recursive: true });
    mkdirSync(dirname(def.filePath), { recursive: true });
    assertNotSymlinkPath(dirname(def.filePath));
    assertNotSymlinkPath(def.filePath);
    for (const [cmd, args] of def.stopCommands) {
      execSilent(cmd, args);
    }
    writeFileSync(def.filePath, def.content, { encoding: "utf8", mode: 0o644 });
    for (const [cmd, args] of def.startCommands) {
      const res = execSilent(cmd, args);
      if (!res.ok) {
        console.error(`Failed running "${cmd} ${args.join(" ")}": ${res.stderr}`);
        return 1;
      }
    }
    console.log(`Installed and started colab-forge service: ${def.filePath}`);
    console.log(`Working directory: ${def.workingDir}`);
    console.log(`Logs directory: ${def.logsDir}`);
    return 0;
  }

  // uninstall
  for (const [cmd, args] of def.stopCommands) {
    execSilent(cmd, args);
  }
  rmSync(def.filePath, { force: true });
  if (def.platform === "linux") {
    execSilent("systemctl", ["--user", "daemon-reload"]);
  }
  console.log(`Uninstalled colab-forge service (${def.filePath}).`);
  return 0;
}
