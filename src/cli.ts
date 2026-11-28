#!/usr/bin/env node
import { runConnectCommand } from "./cli/connect.js";
import { runDashboardCommand } from "./cli/dashboard.js";
import { runDoctorCommand } from "./cli/doctor.js";
import { runGenerateCommand } from "./cli/generate.js";
import { runJobsCommand } from "./cli/jobs.js";
import { runRecipesCommand } from "./cli/recipes.js";
import { runServiceCommand } from "./cli/service.js";
import { runStartCommand } from "./cli/start.js";
import { runStatusCommand } from "./cli/status.js";
import { runStopCommand } from "./cli/stop.js";
import { runTrainCommand } from "./cli/train.js";
import { runUpCommand } from "./cli/up.js";
import { getAppVersion } from "./http/version.js";

const MAIN_HELP = `colab-forge — On-demand GPU orchestration on Google Colab CLI

Usage:
  colab-forge <command> [options]

Commands:
  doctor                          Check Node, colab CLI, OAuth, CU balance, and SSH key
  start [--port 7860] [--open]    Start local daemon (Web Studio, MCP, OpenAI gateway)
  dashboard [--port 7860]         Open (or --print) the Web Studio dashboard URL
  status [--port 7860]            Show live CU balance, active GPUs, and recent jobs
  recipes                         List built-in and user YAML recipes
  generate <image|speech|transcribe|chat|music|video|vision|embed>  Run GenAI inference via the local gateway
  train <lora|script> [options]   Run a LoRA fine-tuning or custom Python training job
  jobs <list|status|logs|cancel>  Inspect or cancel training jobs (offline fallback supported)
  up <recipe> [options]           Start an on-demand GPU service recipe
  stop [name | --all]             Stop an active Colab GPU session or all sessions
  connect <client> [options]      Configure MCP in claude-code, cursor, codex, or claude-desktop
  service <install|status|uninstall>  Manage OS login service (LaunchAgent / systemd)

Options:
  -h, --help                      Show help for a command
  -v, --version                   Show version
`;

async function main(argv: string[]): Promise<number> {
  const [command, ...rest] = argv;

  if (!command || command === "-h" || command === "--help" || command === "help") {
    console.log(MAIN_HELP);
    return 0;
  }

  if (command === "-v" || command === "--version") {
    console.log(`colab-forge ${getAppVersion()}`);
    return 0;
  }

  switch (command) {
    case "doctor":
      return runDoctorCommand(rest);
    case "start":
      return runStartCommand(rest);
    case "dashboard":
      return runDashboardCommand(rest);
    case "status":
      return runStatusCommand(rest);
    case "recipes":
      return runRecipesCommand(rest);
    case "generate":
      return runGenerateCommand(rest);
    case "train":
      return runTrainCommand(rest);
    case "jobs":
      return runJobsCommand(rest);
    case "up":
      return runUpCommand(rest);
    case "stop":
      return runStopCommand(rest);
    case "connect":
      return runConnectCommand(rest);
    case "service":
      return runServiceCommand(rest);
    default:
      console.error(`Unknown command: "${command}"\n`);
      console.error(MAIN_HELP);
      return 2;
  }
}

function isParseArgsError(err: unknown): boolean {
  if (!err || typeof err !== "object" || !("code" in err)) {
    return false;
  }
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" && code.startsWith("ERR_PARSE_ARGS_");
}

main(process.argv.slice(2))
  .then((code) => {
    process.exitCode = code;
  })
  .catch((err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    if (isParseArgsError(err)) {
      console.error(`Invalid arguments: ${message}`);
      process.exitCode = 2;
      return;
    }
    console.error(`colab-forge error: ${message}`);
    process.exitCode = 1;
  });
