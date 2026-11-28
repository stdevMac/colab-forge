import { parseArgs } from "node:util";
import { StateStore } from "../core/state-store.js";
import { DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, type JobRecord } from "../core/types.js";
import { getDaemonAuthHeaders } from "./auth.js";

const JOBS_HELP = `Usage:
  colab-forge jobs list [--limit N] [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge jobs status <jobId> [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge jobs logs <jobId> [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]
  colab-forge jobs cancel <jobId> [--port ${DEFAULT_DAEMON_PORT}] [--base-url URL] [--json]

Inspects or cancels training jobs via the running daemon. For list, status, and
logs, gracefully falls back to local StateStore (~/.config/colab-forge/state/)
if the daemon is offline.
`;

export interface RunJobsCommandOptions {
  stateDir?: string;
}

function resolveBaseUrl(
  portRaw?: string,
  baseUrlRaw?: string,
): { baseUrl?: string; error?: string } {
  if (baseUrlRaw && baseUrlRaw.trim().length > 0) {
    return { baseUrl: baseUrlRaw.trim().replace(/\/+$/, "") };
  }
  const port = portRaw ? Number.parseInt(portRaw, 10) : DEFAULT_DAEMON_PORT;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { error: `Invalid --port value: "${portRaw}"` };
  }
  return { baseUrl: `http://${DEFAULT_DAEMON_HOST}:${port}` };
}

function pad(text: string, width: number): string {
  return text.length >= width ? `${text} ` : text.padEnd(width, " ");
}

async function fetchDaemonJson<T>(
  url: string,
  init?: RequestInit,
): Promise<
  | { reachable: true; ok: true; status: number; data: T }
  | { reachable: true; ok: false; status: number; error: string }
  | { reachable: false }
> {
  try {
    const headers = {
      ...getDaemonAuthHeaders(url),
      ...(init?.headers as Record<string, string> | undefined),
    };
    const res = await fetch(url, {
      ...init,
      headers,
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) {
      let errorMsg = `HTTP ${res.status}`;
      try {
        const parsed = (await res.json()) as { error?: string };
        if (typeof parsed.error === "string") errorMsg = parsed.error;
      } catch {
        // ignore JSON parse failure
      }
      return { reachable: true, ok: false, status: res.status, error: errorMsg };
    }
    const data = (await res.json()) as T;
    return { reachable: true, ok: true, status: res.status, data };
  } catch {
    return { reachable: false };
  }
}

async function loadOfflineStore(stateDir?: string): Promise<StateStore> {
  const store = new StateStore({ stateDir });
  await store.init();
  return store;
}

function printJobList(jobs: JobRecord[], source: "daemon" | "local"): void {
  if (jobs.length === 0) {
    console.log(`No jobs found (${source}).`);
    return;
  }
  console.log(
    `${pad("JOB ID", 28)}${pad("RECIPE", 18)}${pad("STATE", 13)}${pad("GPU", 7)}${pad("LOSS", 10)}CREATED`,
  );
  console.log("-".repeat(98));
  for (const j of jobs) {
    const loss = j.latestMetrics?.loss !== undefined ? j.latestMetrics.loss.toFixed(4) : "-";
    console.log(
      `${pad(j.jobId, 28)}${pad(j.recipeId, 18)}${pad(j.state, 13)}${pad(j.gpu ?? "-", 7)}${pad(loss, 10)}${j.createdAt}`,
    );
  }
}

function printJobStatus(job: JobRecord, source: "daemon" | "local"): void {
  console.log(`Job ${job.jobId} (${source})`);
  console.log(`  Recipe:     ${job.recipeId}`);
  console.log(`  State:      ${job.state}`);
  if (job.gpu) console.log(`  GPU:        ${job.gpu}`);
  if (job.sessionName) console.log(`  Session:    ${job.sessionName}`);
  if (job.progress !== undefined) {
    console.log(`  Progress:   ${Math.round(job.progress * 100)}%`);
  }
  if (job.latestMetrics) {
    const parts: string[] = [`step=${job.latestMetrics.step}`];
    if (job.latestMetrics.maxSteps !== undefined) {
      parts[0] = `step=${job.latestMetrics.step}/${job.latestMetrics.maxSteps}`;
    }
    if (job.latestMetrics.loss !== undefined) {
      parts.push(`loss=${job.latestMetrics.loss.toFixed(4)}`);
    }
    if (job.latestMetrics.gpuMemGb !== undefined) {
      parts.push(`vram=${job.latestMetrics.gpuMemGb.toFixed(1)}GB`);
    }
    console.log(`  Metrics:    ${parts.join("  ")}`);
  }
  console.log(`  Artifacts:  ${job.artifactsDir}`);
  console.log(`  Created:    ${job.createdAt}`);
  if (job.finishedAt) console.log(`  Finished:   ${job.finishedAt}`);
  if (job.error) console.log(`  Error:      ${job.error}`);
}

export async function runJobsCommand(
  argv: string[],
  opts: RunJobsCommandOptions = {},
): Promise<number> {
  const [action, ...rest] = argv;
  if (!action || action === "-h" || action === "--help" || action === "help") {
    console.log(JOBS_HELP);
    return 0;
  }

  const { values, positionals } = parseArgs({
    args: rest,
    options: {
      port: { type: "string" },
      "base-url": { type: "string" },
      limit: { type: "string" },
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: true,
  });

  if (values.help) {
    console.log(JOBS_HELP);
    return 0;
  }

  const resolved = resolveBaseUrl(values.port, values["base-url"]);
  if (!resolved.baseUrl) {
    console.error(resolved.error);
    return 2;
  }
  const baseUrl = resolved.baseUrl;

  if (action === "list") {
    let limit: number | undefined;
    if (values.limit !== undefined) {
      limit = Number.parseInt(values.limit, 10);
      if (!Number.isInteger(limit) || limit < 1) {
        console.error(`Invalid --limit value: "${values.limit}"`);
        return 2;
      }
    }

    const query = limit !== undefined ? `?limit=${limit}` : "";
    const remote = await fetchDaemonJson<{ jobs: JobRecord[] }>(`${baseUrl}/api/jobs${query}`);
    if (remote.reachable) {
      if (!remote.ok) {
        console.error(`Failed to list jobs: ${remote.error}`);
        return 1;
      }
      if (values.json) {
        console.log(JSON.stringify({ source: "daemon", jobs: remote.data.jobs }, null, 2));
        return 0;
      }
      printJobList(remote.data.jobs, "daemon");
      return 0;
    }

    const store = await loadOfflineStore(opts.stateDir);
    const jobs = store.listJobs(limit);
    if (values.json) {
      console.log(JSON.stringify({ source: "local", jobs }, null, 2));
      return 0;
    }
    printJobList(jobs, "local");
    return 0;
  }

  if (action === "status" || action === "logs") {
    const jobId = positionals[0];
    if (!jobId) {
      console.error(`Missing required <jobId>.\nUsage: colab-forge jobs ${action} <jobId>`);
      return 2;
    }

    let source: "daemon" | "local" = "daemon";
    let job: JobRecord | undefined;

    const remote = await fetchDaemonJson<{ job: JobRecord }>(
      `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`,
    );
    if (remote.reachable) {
      if (!remote.ok) {
        console.error(remote.status === 404 ? `Job "${jobId}" not found.` : remote.error);
        return 1;
      }
      job = remote.data.job;
    } else {
      source = "local";
      const store = await loadOfflineStore(opts.stateDir);
      job = store.getJob(jobId);
      if (!job) {
        console.error(`Job "${jobId}" not found in local state (${store.getStateDir()}).`);
        return 1;
      }
    }

    if (action === "status") {
      if (values.json) {
        console.log(JSON.stringify({ source, job }, null, 2));
        return 0;
      }
      printJobStatus(job, source);
      return 0;
    }

    // logs
    const logs = job.logs ?? [];
    if (values.json) {
      console.log(JSON.stringify({ source, jobId: job.jobId, logs }, null, 2));
      return 0;
    }
    if (logs.length === 0) {
      console.log(`(no logs recorded for job ${job.jobId})`);
      return 0;
    }
    for (const entry of logs) {
      console.log(`[${entry.timestamp}] [${entry.stream}] ${entry.line}`);
    }
    return 0;
  }

  if (action === "cancel") {
    const jobId = positionals[0];
    if (!jobId) {
      console.error("Missing required <jobId>.\nUsage: colab-forge jobs cancel <jobId>");
      return 2;
    }

    const remote = await fetchDaemonJson<{ job: JobRecord }>(
      `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST" },
    );
    if (!remote.reachable) {
      console.error(
        `Cannot cancel job "${jobId}": colab-forge daemon is not reachable at ${baseUrl}.\nStart the daemon with "colab-forge start" or run "colab-forge stop --all" to stop active Colab VMs.`,
      );
      return 1;
    }
    if (!remote.ok) {
      console.error(remote.status === 404 ? `Job "${jobId}" not found.` : remote.error);
      return 1;
    }

    if (values.json) {
      console.log(JSON.stringify({ job: remote.data.job }, null, 2));
      return 0;
    }
    console.log(`Job ${remote.data.job.jobId} state: ${remote.data.job.state}`);
    return 0;
  }

  console.error(`Unknown jobs subcommand: "${action}" (expected list, status, logs, or cancel)\n`);
  console.error(JOBS_HELP);
  return 2;
}
