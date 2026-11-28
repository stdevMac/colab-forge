// recipes/train-script.ts
//
// Universal custom Python training script / project runner recipe.

import os from "node:os";
import path from "node:path";
import { assertSafeLocalPath } from "../src/core/path-safety.js";
import {
  type JobMetricPoint,
  PreflightValidationError,
  type RecipeBuildContext,
  type RecipeUploadSpec,
  defineRecipe,
  z,
} from "../src/core/recipe-api.js";
import { buildColabPreamble, shellQuote } from "./shared/remote-watchdog.js";

export const SAFE_PEP508_PACKAGE_RE =
  /^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?(?:\[[A-Za-z0-9._,-]+\])?(?:(?:===|==|!=|<=|>=|~=|<|>)[A-Za-z0-9._*+-]+(?:,(?:===|==|!=|<=|>=|~=|<|>)[A-Za-z0-9._*+-]+)*)?$/;
const VALID_ENV_KEY_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

export const RESERVED_TRAIN_ENV_KEYS = new Set([
  "PATH",
  "LD_PRELOAD",
  "LD_LIBRARY_PATH",
  "LD_AUDIT",
  "PYTHONPATH",
  "PYTHONHOME",
  "PYTHONSTARTUP",
  "PYTHONUSERBASE",
  "BASH_ENV",
  "ENV",
  "IFS",
  "HF_ENDPOINT",
  "HTTPS_PROXY",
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
  "COLAB_FORGE_OUTPUT_DIR",
  "COLAB_FORGE_DATA_DIR",
]);

export function assertSafeEnvVars(env?: Record<string, string>): void {
  if (!env) {
    return;
  }
  for (const [key, value] of Object.entries(env)) {
    if (!VALID_ENV_KEY_RE.test(key)) {
      throw new PreflightValidationError(
        `Invalid environment variable name "${key}". Keys must match /^[A-Za-z_][A-Za-z0-9_]*$/.`,
      );
    }
    if (RESERVED_TRAIN_ENV_KEYS.has(key) || RESERVED_TRAIN_ENV_KEYS.has(key.toUpperCase())) {
      throw new PreflightValidationError(
        `Reserved environment variable "${key}" cannot be overridden in params.env.`,
      );
    }
    if (typeof value !== "string" || value.includes("\0")) {
      throw new PreflightValidationError(`Invalid environment variable value for "${key}".`);
    }
  }
}

export function isSafePep508Package(pkg: string): boolean {
  return (
    typeof pkg === "string" &&
    pkg.length > 0 &&
    !pkg.startsWith("-") &&
    !pkg.includes("@") &&
    !pkg.includes(":") &&
    !pkg.includes("/") &&
    SAFE_PEP508_PACKAGE_RE.test(pkg)
  );
}

export function assertSafePackages(packages: readonly string[]): void {
  for (const pkg of packages) {
    if (!isSafePep508Package(pkg)) {
      throw new PreflightValidationError(
        `Invalid Python package specifier "${pkg}". Packages must match PEP 508 naming rules and cannot start with "-" (pip flags are disallowed).`,
      );
    }
  }
}

export const TrainScriptParamsSchema = z.object({
  entrypoint: z.string().min(1),
  projectDir: z.string().min(1).optional(),
  dataDir: z.string().min(1).optional(),
  args: z.array(z.string()).default([]),
  requirementsFile: z.string().min(1).optional(),
  packages: z
    .array(
      z
        .string()
        .min(1)
        .refine(
          isSafePep508Package,
          'Invalid Python package specifier (must match PEP 508 and cannot start with "-")',
        ),
    )
    .default([]),
  env: z.record(z.string(), z.string()).optional(),
});

export type TrainScriptParams = z.infer<typeof TrainScriptParamsSchema>;

const REMOTE_DATA_DIR = "/content/data";
const REMOTE_DEFAULT_OUTPUT_DIR = "/content/output";

function expandHomePath(filePath: string): string {
  const trimmed = filePath.trim();
  if (trimmed === "~") {
    return os.homedir();
  }
  if (trimmed.startsWith("~/")) {
    return path.join(os.homedir(), trimmed.slice(2));
  }
  return trimmed;
}

function toPosixPath(value: string): string {
  return value.replace(/\\/g, "/");
}

function isInsideDir(targetPath: string, dirPath: string): boolean {
  const rel = path.relative(path.resolve(dirPath), path.resolve(targetPath));
  return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
}

export function resolveEntrypointRelativePath(params: TrainScriptParams): string {
  const rawEntry = typeof params.entrypoint === "string" ? params.entrypoint.trim() : "";
  if (!rawEntry || rawEntry.includes("\0")) {
    throw new PreflightValidationError("Entrypoint path is invalid.");
  }

  const rawProject = typeof params.projectDir === "string" ? params.projectDir.trim() : "";
  if (!rawProject) {
    const normalizedSingle = path.posix.normalize(toPosixPath(rawEntry));
    const base = path.posix.basename(normalizedSingle);
    if (!base || base === "." || base === "..") {
      throw new PreflightValidationError(`Invalid entrypoint filename: "${params.entrypoint}"`);
    }
    return base;
  }

  const expandedProject = expandHomePath(rawProject);
  const expandedEntry = expandHomePath(rawEntry);
  if (isInsideDir(expandedEntry, expandedProject)) {
    const rel = path.posix.normalize(
      toPosixPath(path.relative(path.resolve(expandedProject), path.resolve(expandedEntry))),
    );
    if (
      !rel ||
      rel === "." ||
      rel === ".." ||
      rel.startsWith("../") ||
      rel.startsWith("/") ||
      path.posix.isAbsolute(rel)
    ) {
      throw new PreflightValidationError(
        `Entrypoint "${params.entrypoint}" escapes projectDir "${params.projectDir}".`,
      );
    }
    return rel;
  }

  // Normalize BEFORE checking for traversal (`..`) or leading `/`.
  const normalized = path.posix.normalize(toPosixPath(rawEntry));
  if (
    !normalized ||
    normalized === "." ||
    normalized === ".." ||
    normalized.startsWith("..") ||
    normalized.startsWith("/") ||
    path.posix.isAbsolute(normalized)
  ) {
    throw new PreflightValidationError(
      `Entrypoint "${params.entrypoint}" must be a relative path inside projectDir "${params.projectDir}" without ".." traversal or leading "/".`,
    );
  }
  return normalized;
}

function resolveRemoteRequirementsPath(
  params: TrainScriptParams,
  ctx: RecipeBuildContext,
): string | null {
  const workDir = ctx.remoteWorkDir.replace(/\/+$/, "");
  const trimmedReq = params.requirementsFile?.trim();
  if (!trimmedReq) {
    return `${workDir}/requirements.txt`;
  }
  const trimmedProject = params.projectDir?.trim();
  if (trimmedProject) {
    const expandedProject = expandHomePath(trimmedProject);
    const expandedReq = expandHomePath(trimmedReq);
    if (isInsideDir(expandedReq, expandedProject)) {
      const rel = path.posix.normalize(
        toPosixPath(path.relative(path.resolve(expandedProject), path.resolve(expandedReq))),
      );
      return `${workDir}/${rel}`;
    }
  }
  return `${workDir}/requirements.txt`;
}

function buildEnsureDirsCommand(ctx: RecipeBuildContext): string {
  const dirs = new Set<string>([
    REMOTE_DEFAULT_OUTPUT_DIR,
    ctx.remoteWorkDir,
    ctx.remoteOutputDir,
    REMOTE_DATA_DIR,
  ]);
  return `mkdir -p ${[...dirs].map(shellQuote).join(" ")}`;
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

interface ResolvedTrainScriptPaths {
  projectDir?: string;
  entrypoint?: string;
  dataDir?: string;
  requirementsFile?: string;
}

const resolvedTrainScriptPaths = new WeakMap<object, ResolvedTrainScriptPaths>();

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
  remoteOutputDir: REMOTE_DEFAULT_OUTPUT_DIR,

  async preflight(params): Promise<void> {
    assertSafePackages(params.packages);
    assertSafeEnvVars(params.env);

    const resolved: ResolvedTrainScriptPaths = {};

    const projectDir = params.projectDir !== undefined ? params.projectDir.trim() : undefined;
    if (params.projectDir !== undefined && !projectDir) {
      throw new PreflightValidationError("Project directory path must not be blank.");
    }

    if (projectDir) {
      const safeProject = await assertSafeLocalPath(expandHomePath(projectDir), {
        kind: "dir",
        label: "Project directory",
      });
      const entrypointRel = resolveEntrypointRelativePath(params);
      const entryCandidate = path.resolve(safeProject.resolvedPath, entrypointRel);
      const safeEntry = await assertSafeLocalPath(entryCandidate, {
        kind: "file",
        label: "Entrypoint script",
      });
      if (!isInsideDir(safeEntry.realPath, safeProject.realPath)) {
        throw new PreflightValidationError(
          `Entrypoint script "${params.entrypoint}" resolves outside project directory "${params.projectDir}".`,
        );
      }
      resolved.projectDir = safeProject.realPath;
      resolved.entrypoint = safeEntry.realPath;
    } else {
      resolveEntrypointRelativePath(params);
      const safeEntry = await assertSafeLocalPath(expandHomePath(params.entrypoint), {
        kind: "file",
        label: "Entrypoint script",
      });
      resolved.entrypoint = safeEntry.realPath;
    }

    if (params.dataDir !== undefined) {
      const trimmedData = params.dataDir.trim();
      if (!trimmedData) {
        throw new PreflightValidationError("Data directory path must not be blank.");
      }
      const safeData = await assertSafeLocalPath(expandHomePath(trimmedData), {
        kind: "dir",
        label: "Data directory",
      });
      resolved.dataDir = safeData.realPath;
    }

    if (params.requirementsFile !== undefined) {
      const trimmedReq = params.requirementsFile.trim();
      if (!trimmedReq) {
        throw new PreflightValidationError("Requirements file path must not be blank.");
      }
      const safeReq = await assertSafeLocalPath(expandHomePath(trimmedReq), {
        kind: "file",
        maxBytes: 10 * 1024 * 1024,
        label: "Requirements file",
      });
      resolved.requirementsFile = safeReq.realPath;
    }

    resolvedTrainScriptPaths.set(params, resolved);
  },

  getUploadSpecs(params, ctx): RecipeUploadSpec[] {
    const workDir = ctx.remoteWorkDir.replace(/\/+$/, "");
    const specs: RecipeUploadSpec[] = [];
    const preflighted = resolvedTrainScriptPaths.get(params);

    const projectDir =
      preflighted?.projectDir ??
      (params.projectDir?.trim() ? expandHomePath(params.projectDir) : undefined);
    const entrypoint = preflighted?.entrypoint ?? expandHomePath(params.entrypoint);
    const dataDir =
      preflighted?.dataDir ?? (params.dataDir?.trim() ? expandHomePath(params.dataDir) : undefined);
    const requirementsFile =
      preflighted?.requirementsFile ??
      (params.requirementsFile?.trim() ? expandHomePath(params.requirementsFile) : undefined);

    if (projectDir) {
      specs.push({
        localPath: projectDir,
        remotePath: workDir,
      });
    } else {
      const filename = resolveEntrypointRelativePath(params);
      specs.push({
        localPath: entrypoint,
        remotePath: `${workDir}/${filename}`,
      });
    }

    if (dataDir) {
      specs.push({
        localPath: dataDir,
        remotePath: REMOTE_DATA_DIR,
      });
    }

    if (requirementsFile && (!projectDir || !isInsideDir(requirementsFile, projectDir))) {
      specs.push({
        localPath: requirementsFile,
        remotePath: `${workDir}/requirements.txt`,
      });
    }

    return specs;
  },

  buildBootstrapScript(params, ctx): string {
    assertSafePackages(params.packages);

    const lines = [buildColabPreamble(ctx.env), buildEnsureDirsCommand(ctx)];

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
    assertSafeEnvVars(params.env);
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
      buildEnsureDirsCommand(ctx),
      `cd ${shellQuote(ctx.remoteWorkDir)}`,
      cmd,
    ].join("\n");
  },

  parseProgressLine: parseScriptProgressLine,
});
