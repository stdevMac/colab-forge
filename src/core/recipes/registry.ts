// src/core/recipes/registry.ts
//
// RecipeRegistry: loads built-in TypeScript recipes and optional user-defined
// YAML recipes from `~/.config/colab-forge/recipes/*.{yaml,yml}`.

import { lstat, readFile, readdir } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { parse as parseYaml } from "yaml";
import { embedServeRecipe } from "../../../recipes/embed-serve.js";
import { imageFluxRecipe } from "../../../recipes/image-flux.js";
import { llmServeRecipe } from "../../../recipes/llm-serve.js";
import { musicGenRecipe } from "../../../recipes/music-gen.js";
import {
  assertSafeRemotePort,
  buildColabPreamble,
  shellQuote,
} from "../../../recipes/shared/remote-watchdog.js";
import {
  isSafePep508Package,
  parseScriptProgressLine,
  trainScriptRecipe,
} from "../../../recipes/train-script.js";
import { trainSftLoraRecipe } from "../../../recipes/train-sft-lora.js";
import { videoGenRecipe } from "../../../recipes/video-gen.js";
import { visionVlmRecipe } from "../../../recipes/vision-vlm.js";
import { voiceTtsRecipe } from "../../../recipes/voice-tts.js";
import { whisperSttRecipe } from "../../../recipes/whisper-stt.js";
import {
  type Capability,
  CapabilitySchema,
  DEFAULT_REMOTE_PORT,
  GpuTierSchema,
  RESERVED_COLAB_PORT,
  type RecipeBuildContext,
  type RecipePlugin,
  type SerializedRecipeSpec,
  WorkloadKindSchema,
  defineRecipe,
  serializeRecipeSpec,
  z,
} from "../recipe-api.js";

export const DEFAULT_USER_RECIPES_DIR = path.join(
  os.homedir(),
  ".config",
  "colab-forge",
  "recipes",
);

export const BUILTIN_RECIPES: RecipePlugin[] = [
  trainSftLoraRecipe as unknown as RecipePlugin,
  trainScriptRecipe as unknown as RecipePlugin,
  imageFluxRecipe as unknown as RecipePlugin,
  voiceTtsRecipe as unknown as RecipePlugin,
  whisperSttRecipe as unknown as RecipePlugin,
  llmServeRecipe as unknown as RecipePlugin,
  musicGenRecipe as unknown as RecipePlugin,
  videoGenRecipe as unknown as RecipePlugin,
  visionVlmRecipe as unknown as RecipePlugin,
  embedServeRecipe as unknown as RecipePlugin,
];

export const BUILTIN_RECIPE_IDS: ReadonlySet<string> = new Set(
  BUILTIN_RECIPES.map((recipe) => recipe.spec.id),
);

import { SECRET_NAME_RE } from "../secrets-store.js";

export const MAX_USER_YAML_RECIPE_BYTES = 256 * 1024;

export function isSafeRemoteOutputDir(dir: string): boolean {
  if (typeof dir !== "string" || dir.length === 0 || /[\0\r\n]/.test(dir)) {
    return false;
  }
  if (!dir.startsWith("/")) {
    return false;
  }
  if (dir.split("/").includes("..")) {
    return false;
  }
  const normalized = path.posix.normalize(dir);
  return (
    normalized === "/content" ||
    normalized.startsWith("/content/") ||
    normalized.startsWith("/tmp/")
  );
}

const YamlParamDefSchema = z
  .object({
    type: z.enum(["string", "number", "boolean"]).default("string"),
    default: z.union([z.string(), z.number(), z.boolean()]).optional(),
    required: z.boolean().default(false),
    description: z.string().optional(),
  })
  .refine(
    (val) => {
      if (val.default === undefined) return true;
      if (val.type === "string") return typeof val.default === "string";
      if (val.type === "number") return typeof val.default === "number";
      return typeof val.default === "boolean";
    },
    {
      message: "Parameter default value must match its declared type",
      path: ["default"],
    },
  );

export const UserYamlRecipeSchema = z
  .object({
    id: z
      .string()
      .min(1)
      .regex(/^[a-z0-9][a-z0-9_-]*$/, "Recipe id must be lowercase alphanumeric with - or _"),
    name: z.string().min(1),
    description: z.string().default(""),
    kind: WorkloadKindSchema,
    capability: CapabilitySchema.default("custom"),
    gpuPreferences: z.array(GpuTierSchema).min(1).default(["T4", "L4"]),
    minVramGb: z.number().nonnegative().default(8),
    packages: z
      .array(
        z
          .string()
          .min(1)
          .refine(
            isSafePep508Package,
            'Invalid package specifier (must match PEP 508 and cannot start with "-")',
          ),
      )
      .default([]),
    remotePort: z.number().int().positive().max(65535).optional(),
    healthPath: z.string().min(1).optional(),
    defaultIdleTimeoutSec: z.number().int().nonnegative().optional(),
    estColdStartSec: z.number().int().positive().optional(),
    endpoints: z.array(z.string().min(1)).optional(),
    remoteOutputDir: z
      .string()
      .min(1)
      .refine(
        isSafeRemoteOutputDir,
        'remoteOutputDir must be under "/content/" or "/tmp/" without ".." traversal',
      )
      .optional(),
    secrets: z.array(z.string().regex(SECRET_NAME_RE)).optional(),
    env: z.record(z.string(), z.string()).optional(),
    params: z.record(z.string(), YamlParamDefSchema).optional(),
    bootstrapScript: z.string().optional(),
    runScript: z.string().min(1),
  })
  .refine((val) => val.remotePort !== RESERVED_COLAB_PORT, {
    message: `remotePort cannot be reserved Colab port ${RESERVED_COLAB_PORT}`,
    path: ["remotePort"],
  });

export type UserYamlRecipe = z.infer<typeof UserYamlRecipeSchema>;

function buildYamlParamsSchema(defs: UserYamlRecipe["params"]): z.ZodType<Record<string, unknown>> {
  if (!defs || Object.keys(defs).length === 0) {
    return z.strictObject({
      hfToken: z.string().min(1).optional(),
    });
  }

  const shape: Record<string, z.ZodTypeAny> = {};
  for (const [key, def] of Object.entries(defs)) {
    let field: z.ZodTypeAny;
    switch (def.type) {
      case "number":
        field = z.number();
        break;
      case "boolean":
        field = z.boolean();
        break;
      default:
        field = z.string();
        break;
    }

    if (def.description) {
      field = field.describe(def.description);
    }

    if (def.default !== undefined) {
      field = field.default(def.default);
    } else if (!def.required) {
      field = field.optional();
    }

    shape[key] = field;
  }

  if (!Object.prototype.hasOwnProperty.call(shape, "hfToken")) {
    shape.hfToken = z.string().min(1).optional();
  }

  return z.object(shape);
}

function interpolateTemplate(
  template: string,
  params: Record<string, unknown>,
  ctx: RecipeBuildContext,
  declaredParamKeys: ReadonlySet<string>,
  recipeId: string,
): string {
  const builtins: Record<string, string> = {
    sessionName: ctx.sessionName,
    jobId: ctx.jobId ?? "",
    gpu: ctx.gpu,
    vramGb: String(ctx.vramGb),
    remotePort: String(ctx.remotePort),
    idleTimeoutSec: String(ctx.idleTimeoutSec),
    remoteWorkDir: ctx.remoteWorkDir,
    remoteOutputDir: ctx.remoteOutputDir,
  };

  return template.replace(/\{\{\s*([a-zA-Z0-9_.-]*)\s*\}\}/g, (_match, rawKey: string) => {
    if (!rawKey) {
      throw new Error(`Unknown empty template placeholder "{{}}" in recipe "${recipeId}".`);
    }

    if (rawKey.startsWith("params.")) {
      const paramKey = rawKey.slice("params.".length);
      if (!paramKey) {
        throw new Error(`Invalid template placeholder "{{${rawKey}}}" in recipe "${recipeId}".`);
      }
      const isDeclared = declaredParamKeys.size > 0 && declaredParamKeys.has(paramKey);
      const isProvided = Object.prototype.hasOwnProperty.call(params, paramKey);
      if (declaredParamKeys.size > 0 ? !isDeclared : !isProvided) {
        throw new Error(
          `Unknown template parameter placeholder "{{${rawKey}}}" in recipe "${recipeId}".`,
        );
      }
      const val = params[paramKey];
      return shellQuote(val === undefined || val === null ? "" : String(val));
    }

    if (Object.prototype.hasOwnProperty.call(builtins, rawKey)) {
      return builtins[rawKey] ?? "";
    }

    throw new Error(`Unknown template placeholder "{{${rawKey}}}" in recipe "${recipeId}".`);
  });
}

function buildYamlEnvWithParams(
  raw: UserYamlRecipe,
  params: Record<string, unknown>,
  ctx: RecipeBuildContext,
): Record<string, string> {
  const paramsJsonBase64 = Buffer.from(JSON.stringify(params ?? {}), "utf8").toString("base64");
  return {
    ...(raw.env ?? {}),
    ...(ctx.env ?? {}),
    COLAB_FORGE_PARAMS_JSON: paramsJsonBase64,
  };
}

export function adaptYamlRecipe(raw: UserYamlRecipe): RecipePlugin {
  const paramsSchema = buildYamlParamsSchema(raw.params);
  const declaredParamKeys = new Set(Object.keys(raw.params ?? {}));
  const defaultIdleTimeoutSec = raw.defaultIdleTimeoutSec ?? (raw.kind === "service" ? 600 : 0);
  const remotePort =
    raw.kind === "service" ? (raw.remotePort ?? DEFAULT_REMOTE_PORT) : raw.remotePort;
  const healthPath = raw.kind === "service" ? (raw.healthPath ?? "/health") : raw.healthPath;

  const plugin = defineRecipe({
    spec: {
      id: raw.id,
      name: raw.name,
      description: raw.description,
      kind: raw.kind,
      capability: raw.capability,
      gpuPreferences: raw.gpuPreferences,
      minVramGb: raw.minVramGb,
      packages: raw.packages,
      ...(remotePort !== undefined ? { remotePort } : {}),
      ...(healthPath !== undefined ? { healthPath } : {}),
      defaultIdleTimeoutSec,
      ...(raw.estColdStartSec !== undefined ? { estColdStartSec: raw.estColdStartSec } : {}),
      ...(raw.endpoints !== undefined ? { endpoints: raw.endpoints } : {}),
      ...(raw.secrets && raw.secrets.length > 0 ? { allowedSecrets: raw.secrets } : {}),
      source: "user-yaml",
      paramsSchema,
    },
    ...(raw.remoteOutputDir !== undefined ? { remoteOutputDir: raw.remoteOutputDir } : {}),

    buildBootstrapScript(params, ctx): string {
      if (raw.kind === "service") {
        assertSafeRemotePort(ctx.remotePort);
      }
      const mergedEnv = buildYamlEnvWithParams(raw, params, ctx);
      const lines = [
        buildColabPreamble(mergedEnv),
        `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)}`,
      ];

      if (raw.packages.length > 0) {
        const quotedPkgs = raw.packages.map(shellQuote).join(" ");
        lines.push(`uv pip install --system --quiet ${quotedPkgs}`);
      }

      if (raw.bootstrapScript) {
        lines.push(
          interpolateTemplate(raw.bootstrapScript, params, ctx, declaredParamKeys, raw.id),
        );
      }

      return lines.join("\n");
    },

    buildRunScript(params, ctx): string {
      if (raw.kind === "service") {
        assertSafeRemotePort(ctx.remotePort);
      }
      const mergedEnv = buildYamlEnvWithParams(raw, params, ctx);
      const lines = [
        buildColabPreamble(mergedEnv),
        interpolateTemplate(raw.runScript, params, ctx, declaredParamKeys, raw.id),
      ];
      return lines.join("\n");
    },

    ...(raw.kind === "job" ? { parseProgressLine: parseScriptProgressLine } : {}),
  });

  return plugin as unknown as RecipePlugin;
}

export interface RecipeRegistryOptions {
  userRecipesDir?: string;
  includeBuiltins?: boolean;
  onWarning?: (message: string) => void;
}

export class RecipeRegistry {
  private readonly recipes = new Map<string, RecipePlugin>();
  private readonly userRecipesDir: string;
  private readonly includeBuiltins: boolean;
  private readonly onWarning: (message: string) => void;
  private readonly loadWarnings: string[] = [];

  constructor(opts: RecipeRegistryOptions = {}) {
    this.userRecipesDir = opts.userRecipesDir ?? DEFAULT_USER_RECIPES_DIR;
    this.includeBuiltins = opts.includeBuiltins ?? true;
    this.onWarning = opts.onWarning ?? ((msg) => console.warn(`[colab-forge] ${msg}`));
  }

  private warn(message: string): void {
    this.loadWarnings.push(message);
    this.onWarning(message);
  }

  getLoadWarnings(): string[] {
    return [...this.loadWarnings];
  }

  async load(): Promise<void> {
    this.recipes.clear();
    this.loadWarnings.length = 0;

    if (this.includeBuiltins) {
      for (const recipe of BUILTIN_RECIPES) {
        this.register(recipe);
      }
    }

    await this.loadUserYamlRecipes();
  }

  private async loadUserYamlRecipes(): Promise<void> {
    try {
      const dirStat = await lstat(this.userRecipesDir);
      if (dirStat.isSymbolicLink() || !dirStat.isDirectory()) {
        this.warn(
          `Refusing to load user recipes from non-directory or symlink path "${this.userRecipesDir}".`,
        );
        return;
      }
      if (process.platform !== "win32" && (dirStat.mode & 0o002) !== 0) {
        this.warn(
          `Refusing to load user recipes from world-writable directory "${this.userRecipesDir}". Run chmod 700 to secure it.`,
        );
        return;
      }
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === "ENOENT" || code === "ENOTDIR") {
        return;
      }
      this.warn(
        `Unable to inspect user recipes directory "${this.userRecipesDir}": ${
          err instanceof Error ? err.message : String(err)
        }`,
      );
      return;
    }

    let entries: string[];
    try {
      entries = await readdir(this.userRecipesDir);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === "ENOENT" || code === "ENOTDIR") {
        return;
      }
      this.warn(
        `Unable to read user recipes directory "${this.userRecipesDir}": ${
          err instanceof Error ? err.message : String(err)
        }`,
      );
      return;
    }

    const yamlFiles = entries
      .filter((name) => name.endsWith(".yaml") || name.endsWith(".yml"))
      .sort((a, b) => a.localeCompare(b));

    const seenYamlIds = new Set<string>();

    for (const filename of yamlFiles) {
      const fullPath = path.join(this.userRecipesDir, filename);
      try {
        const fileStat = await lstat(fullPath);
        if (fileStat.isSymbolicLink() || !fileStat.isFile()) {
          this.warn(`Skipping non-regular or symlink recipe file "${fullPath}".`);
          continue;
        }
        if (process.platform !== "win32" && (fileStat.mode & 0o002) !== 0) {
          this.warn(`Skipping world-writable recipe file "${fullPath}".`);
          continue;
        }
        if (fileStat.size > MAX_USER_YAML_RECIPE_BYTES) {
          this.warn(
            `Skipping oversized recipe YAML "${fullPath}" (${fileStat.size} bytes > ${MAX_USER_YAML_RECIPE_BYTES} bytes).`,
          );
          continue;
        }

        const rawText = await readFile(fullPath, "utf8");
        const parsedYaml: unknown = parseYaml(rawText);

        const result = UserYamlRecipeSchema.safeParse(parsedYaml);
        if (!result.success) {
          const issues = result.error.issues
            .map((issue) => `${issue.path.join(".") || "root"}: ${issue.message}`)
            .join("; ");
          this.warn(`Skipping invalid recipe YAML "${fullPath}": ${issues}`);
          continue;
        }

        if (BUILTIN_RECIPE_IDS.has(result.data.id)) {
          this.warn(
            `Refusing user recipe "${result.data.id}" from "${fullPath}": cannot override built-in recipe ID.`,
          );
          continue;
        }

        if (seenYamlIds.has(result.data.id)) {
          this.warn(
            `Skipping duplicate user recipe ID "${result.data.id}" in "${fullPath}" (already loaded from another YAML file).`,
          );
          continue;
        }
        seenYamlIds.add(result.data.id);

        this.register(adaptYamlRecipe(result.data));
      } catch (err) {
        this.warn(
          `Skipping malformed or unreadable recipe YAML "${fullPath}": ${
            err instanceof Error ? err.message : String(err)
          }`,
        );
      }
    }
  }

  register(recipe: RecipePlugin): void {
    if (recipe.spec.remotePort === RESERVED_COLAB_PORT) {
      throw new Error(
        `Recipe "${recipe.spec.id}" cannot use reserved Colab port ${RESERVED_COLAB_PORT}.`,
      );
    }
    this.recipes.set(recipe.spec.id, recipe);
  }

  get(id: string): RecipePlugin | undefined {
    return this.recipes.get(id);
  }

  require(id: string): RecipePlugin {
    const recipe = this.recipes.get(id);
    if (!recipe) {
      const available = [...this.recipes.keys()].join(", ") || "(none)";
      throw new Error(`Unknown recipe "${id}". Available recipes: ${available}`);
    }
    return recipe;
  }

  list(): RecipePlugin[] {
    return [...this.recipes.values()];
  }

  listSerialized(): SerializedRecipeSpec[] {
    return this.list().map((recipe) => serializeRecipeSpec(recipe.spec));
  }

  findByCapability(capability: Capability): RecipePlugin[] {
    return this.list().filter((recipe) => recipe.spec.capability === capability);
  }
}

export async function createDefaultRecipeRegistry(
  opts?: RecipeRegistryOptions,
): Promise<RecipeRegistry> {
  const registry = new RecipeRegistry(opts);
  await registry.load();
  return registry;
}
