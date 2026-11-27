// recipes/train-script.ts
//
// Universal custom Python training script / project runner recipe.

import path from "node:path";
import {
  type JobMetricPoint,
  type RecipeBuildContext,
  type RecipeUploadSpec,
  defineRecipe,
  z,
} from "../src/core/recipe-api.js";
import { buildColabPreamble, shellQuote } from "./shared/remote-watchdog.js";

export const TrainScriptParamsSchema = z.object({
  entrypoint: z.string().min(1),
  projectDir: z.string().min(1).optional(),
  dataDir: z.string().min(1).optional(),
  args: z.array(z.string()).default([]),
  requirementsFile: z.string().min(1).optional(),
  packages: z.array(z.string().min(1)).default([]),
  env: z.record(z.string(), z.string()).optional(),
});

export type TrainScriptParams = z.infer<typeof TrainScriptParamsSchema>;

const REMOTE_DATA_DIR = "/content/data";

function toPosixPath(value: string): string {
  return value.replace(/\\/g, "/");
}

function isInsideDir(targetPath: string, dirPath: string): boolean {
  const rel = path.relative(path.resolve(dirPath), path.resolve(targetPath));
  return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
}

function resolveEntrypointRelativePath(params: TrainScriptParams): string {
  if (!params.projectDir) {
    return path.posix.basename(toPosixPath(params.entrypoint));
  }
  if (isInsideDir(params.entrypoint, params.projectDir)) {
    return toPosixPath(
      path.relative(path.resolve(params.projectDir), path.resolve(params.entrypoint)),
    );
  }
  const normalized = toPosixPath(params.entrypoint).replace(/^\.\//, "");
  if (!path.posix.isAbsolute(normalized) && !normalized.startsWith("..")) {
    return normalized;
  }
  return path.posix.basename(normalized);
}

function resolveRemoteRequirementsPath(
  params: TrainScriptParams,
  ctx: RecipeBuildContext,
): string | null {
  const workDir = ctx.remoteWorkDir.replace(/\/+$/, "");
  if (!params.requirementsFile) {
    return `${workDir}/requirements.txt`;
  }
  if (params.projectDir && isInsideDir(params.requirementsFile, params.projectDir)) {
    const rel = toPosixPath(
      path.relative(path.resolve(params.projectDir), path.resolve(params.requirementsFile)),
    );
    return `${workDir}/${rel}`;
  }
  return `${workDir}/requirements.txt`;
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function parseScriptProgressLine(
  line: string,
): (Partial<JobMetricPoint> & Record<string, unknown>) | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
    return null;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return null;
  }

  const obj = parsed as Record<string, unknown>;
  const step = asFiniteNumber(obj.step);
  const loss = asFiniteNumber(obj.loss);
  if (step === undefined && loss === undefined) {
    return null;
  }

  const result: Partial<JobMetricPoint> & Record<string, unknown> = {};
  if (step !== undefined) result.step = step;
  if (loss !== undefined) result.loss = loss;

  const maxSteps = asFiniteNumber(obj.max_steps ?? obj.maxSteps);
  const lr = asFiniteNumber(obj.lr ?? obj.learning_rate);
  const epoch = asFiniteNumber(obj.epoch);
  const gpuMemGb = asFiniteNumber(obj.gpu_mem_gb ?? obj.gpuMemGb);

  if (maxSteps !== undefined) result.maxSteps = maxSteps;
  if (lr !== undefined) result.lr = lr;
  if (epoch !== undefined) result.epoch = epoch;
  if (gpuMemGb !== undefined) result.gpuMemGb = gpuMemGb;

  return result;
}

export const trainScriptRecipe = defineRecipe({
  spec: {
    id: "train-script",
    name: "Custom Python Training Script",
    description:
      "Uploads a local Python training script or project folder (plus optional dataset directory), runs it on a Colab GPU, streams logs/metrics, and retrieves outputs.",
    kind: "job",
    capability: "training",
    gpuPreferences: ["T4", "L4", "A100", "G4"],
    minVramGb: 12,
    packages: [],
    defaultIdleTimeoutSec: 0,
    estColdStartSec: 25,
    paramsSchema: TrainScriptParamsSchema,
  },
  remoteOutputDir: "/content/output",

  getUploadSpecs(params, ctx): RecipeUploadSpec[] {
    const workDir = ctx.remoteWorkDir.replace(/\/+$/, "");
    const specs: RecipeUploadSpec[] = [];

    if (params.projectDir) {
      specs.push({
        localPath: params.projectDir,
        remotePath: workDir,
      });
    } else {
      const filename = path.posix.basename(toPosixPath(params.entrypoint));
      specs.push({
        localPath: params.entrypoint,
        remotePath: `${workDir}/${filename}`,
      });
    }

    if (params.dataDir) {
      specs.push({
        localPath: params.dataDir,
        remotePath: REMOTE_DATA_DIR,
      });
    }

    if (
      params.requirementsFile &&
      (!params.projectDir || !isInsideDir(params.requirementsFile, params.projectDir))
    ) {
      specs.push({
        localPath: params.requirementsFile,
        remotePath: `${workDir}/requirements.txt`,
      });
    }

    return specs;
  },

  buildBootstrapScript(params, ctx): string {
    const lines = [
      buildColabPreamble(ctx.env),
      `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)} ${shellQuote(REMOTE_DATA_DIR)}`,
    ];

    const reqPath = resolveRemoteRequirementsPath(params, ctx);
    if (reqPath) {
      lines.push(
        `if [ -f ${shellQuote(reqPath)} ]; then uv pip install --system --quiet -r ${shellQuote(reqPath)}; fi`,
      );
    }

    if (params.packages.length > 0) {
      const quotedPkgs = params.packages.map(shellQuote).join(" ");
      lines.push(`uv pip install --system --quiet ${quotedPkgs}`);
    }

    return lines.join("\n");
  },

  buildRunScript(params, ctx): string {
    const env: Record<string, string> = {
      ...(ctx.env ?? {}),
      ...(params.env ?? {}),
      PYTHONUNBUFFERED: "1",
      COLAB_FORGE_OUTPUT_DIR: ctx.remoteOutputDir,
      COLAB_FORGE_DATA_DIR: REMOTE_DATA_DIR,
    };

    const entrypointRel = resolveEntrypointRelativePath(params);
    const argsStr = params.args.map(shellQuote).join(" ");
    const cmd = argsStr
      ? `python3 -u ${shellQuote(entrypointRel)} ${argsStr}`
      : `python3 -u ${shellQuote(entrypointRel)}`;

    return [
      buildColabPreamble(env),
      `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)} ${shellQuote(REMOTE_DATA_DIR)}`,
      `cd ${shellQuote(ctx.remoteWorkDir)}`,
      cmd,
    ].join("\n");
  },

  parseProgressLine: parseScriptProgressLine,
});
