// src/core/recipe-api.ts
//
// Public, zero-side-effect Recipe Plugin API exported as `colab-forge/recipe`.
// Built-in recipes under `recipes/` and user recipes import types and helpers
// from this module without pulling in any daemon state.

import { z } from "zod";
import {
  CAPABILITIES,
  type Capability,
  CapabilitySchema,
  DEFAULT_REMOTE_PORT,
  GPU_SPECS,
  GPU_TIERS,
  type GpuSpec,
  type GpuTier,
  GpuTierSchema,
  type JobMetricPoint,
  RESERVED_COLAB_PORT,
  WORKLOAD_KINDS,
  type WorkloadKind,
  WorkloadKindSchema,
} from "./types.js";

export {
  z,
  CAPABILITIES,
  CapabilitySchema,
  DEFAULT_REMOTE_PORT,
  GPU_SPECS,
  GPU_TIERS,
  GpuTierSchema,
  RESERVED_COLAB_PORT,
  WORKLOAD_KINDS,
  WorkloadKindSchema,
};
export type { Capability, GpuSpec, GpuTier, JobMetricPoint, WorkloadKind };

export interface RecipeBuildContext {
  sessionName: string;
  jobId?: string;
  gpu: GpuTier;
  vramGb: number;
  remotePort: number;
  idleTimeoutSec: number;
  remoteWorkDir: string;
  remoteOutputDir: string;
  env?: Record<string, string>;
}

export interface RecipeSpec<TParams extends z.ZodTypeAny = z.ZodTypeAny> {
  id: string;
  name: string;
  description: string;
  kind: WorkloadKind;
  capability: Capability;
  gpuPreferences: GpuTier[];
  minVramGb: number;
  packages: string[];
  remotePort?: number;
  healthPath?: string;
  defaultIdleTimeoutSec: number;
  paramsSchema: TParams;
  estColdStartSec?: number;
  endpoints?: string[];
  allowedSecrets?: string[];
  source?: "builtin" | "user-yaml";
}

export interface RecipeUploadSpec {
  localPath: string;
  remotePath: string;
}

export class PreflightValidationError extends Error {
  readonly statusCode = 400;
  readonly code = "PREFLIGHT_FAILED";

  constructor(message: string) {
    super(message);
    this.name = "PreflightValidationError";
  }
}

export interface RecipePlugin<TParams extends z.ZodTypeAny = z.ZodTypeAny> {
  spec: RecipeSpec<TParams>;
  preflight?(params: z.infer<TParams>): Promise<void> | void;
  buildBootstrapScript(params: z.infer<TParams>, ctx: RecipeBuildContext): string;
  buildRunScript(params: z.infer<TParams>, ctx: RecipeBuildContext): string;
  parseProgressLine?(line: string): (Partial<JobMetricPoint> & Record<string, unknown>) | null;
  getUploadSpecs?(params: z.infer<TParams>, ctx: RecipeBuildContext): RecipeUploadSpec[];
  remoteOutputDir?: string;
}

export interface SerializedRecipeSpec {
  id: string;
  name: string;
  description: string;
  kind: WorkloadKind;
  capability: Capability;
  gpuPreferences: GpuTier[];
  minVramGb: number;
  packages: string[];
  remotePort: number;
  healthPath?: string;
  defaultIdleTimeoutSec: number;
  estColdStartSec?: number;
  endpoints?: string[];
  source?: "builtin" | "user-yaml";
  estCuPerHrRange: { min: number; max: number };
  paramsJsonSchema: Record<string, unknown>;
}

/**
 * Type-safe identity helper for defining a recipe plugin.
 * Validates static port invariants without performing any I/O or side effects.
 */
export function defineRecipe<TParams extends z.ZodTypeAny>(
  plugin: RecipePlugin<TParams>,
): RecipePlugin<TParams> {
  if (plugin.spec.remotePort === RESERVED_COLAB_PORT) {
    throw new Error(
      `Recipe "${plugin.spec.id}" cannot use reserved Colab port ${RESERVED_COLAB_PORT}; use ${DEFAULT_REMOTE_PORT}+ instead.`,
    );
  }
  return plugin;
}

/**
 * Converts a RecipeSpec (including its Zod paramsSchema) into a JSON-safe
 * representation suitable for HTTP APIs, MCP tool responses, and CLI output.
 */
export function serializeRecipeSpec(spec: RecipeSpec): SerializedRecipeSpec {
  const rates = spec.gpuPreferences.map((tier) => GPU_SPECS[tier].estCuPerHr);
  const minRate = rates.length > 0 ? Math.min(...rates) : 0;
  const maxRate = rates.length > 0 ? Math.max(...rates) : 0;

  let paramsJsonSchema: Record<string, unknown>;
  try {
    paramsJsonSchema = z.toJSONSchema(spec.paramsSchema, {
      unrepresentable: "any",
    }) as Record<string, unknown>;
  } catch {
    paramsJsonSchema = { type: "object" };
  }

  const serialized: SerializedRecipeSpec = {
    id: spec.id,
    name: spec.name,
    description: spec.description,
    kind: spec.kind,
    capability: spec.capability,
    gpuPreferences: [...spec.gpuPreferences],
    minVramGb: spec.minVramGb,
    packages: [...spec.packages],
    remotePort: spec.remotePort ?? DEFAULT_REMOTE_PORT,
    defaultIdleTimeoutSec: spec.defaultIdleTimeoutSec,
    estCuPerHrRange: { min: minRate, max: maxRate },
    paramsJsonSchema,
  };

  if (spec.healthPath !== undefined) {
    serialized.healthPath = spec.healthPath;
  }
  if (spec.estColdStartSec !== undefined) {
    serialized.estColdStartSec = spec.estColdStartSec;
  }
  if (spec.endpoints !== undefined) {
    serialized.endpoints = [...spec.endpoints];
  }
  if (spec.source !== undefined) {
    serialized.source = spec.source;
  }

  return serialized;
}
