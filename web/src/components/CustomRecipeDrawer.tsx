import { useEffect, useMemo, useRef, useState } from "react";
import { type GpuTier, type SerializedRecipeSpec, startServiceSession, submitJob } from "../api";
import { ForgeSelect } from "./ForgeSelect";
import { PlayIcon, SlidersIcon, XIcon } from "./Icons";
import { useToast } from "./Toast";

interface JsonSchemaProp {
  type?: string | string[];
  default?: unknown;
  description?: string;
  enum?: unknown[];
  minimum?: number;
  maximum?: number;
}

interface ParsedParamField {
  key: string;
  kind: "string" | "number" | "integer" | "boolean" | "enum";
  required: boolean;
  defaultValue: unknown;
  description?: string;
  enumValues?: string[];
  minimum?: number;
  maximum?: number;
}

const GPU_TIERS: readonly GpuTier[] = ["T4", "L4", "A100", "G4"];

function resolveSchemaType(rawType: string | string[] | undefined): string {
  if (typeof rawType === "string") return rawType;
  if (Array.isArray(rawType)) {
    return rawType.find((t) => t !== "null") ?? "string";
  }
  return "string";
}

function parseRecipeFields(schema: Record<string, unknown> | undefined): ParsedParamField[] {
  if (!schema || typeof schema !== "object") return [];
  const rawProps = schema.properties;
  if (!rawProps || typeof rawProps !== "object" || Array.isArray(rawProps)) return [];
  const requiredSet = new Set(
    Array.isArray(schema.required)
      ? schema.required.filter((r): r is string => typeof r === "string")
      : [],
  );

  const fields: ParsedParamField[] = [];
  for (const [key, rawDef] of Object.entries(rawProps as Record<string, unknown>)) {
    if (key === "hfToken") continue; // Secrets are injected via Local Secrets Vault
    if (!rawDef || typeof rawDef !== "object") continue;
    const def = rawDef as JsonSchemaProp;
    const enumVals = Array.isArray(def.enum) ? def.enum.map((v) => String(v)) : undefined;
    const typeName = resolveSchemaType(def.type);

    let kind: ParsedParamField["kind"] = "string";
    if (enumVals && enumVals.length > 0) {
      kind = "enum";
    } else if (typeName === "boolean") {
      kind = "boolean";
    } else if (typeName === "integer") {
      kind = "integer";
    } else if (typeName === "number") {
      kind = "number";
    }

    fields.push({
      key,
      kind,
      required: requiredSet.has(key),
      defaultValue: def.default,
      description: typeof def.description === "string" ? def.description : undefined,
      enumValues: enumVals,
      minimum: typeof def.minimum === "number" ? def.minimum : undefined,
      maximum: typeof def.maximum === "number" ? def.maximum : undefined,
    });
  }
  return fields;
}

function buildInitialValues(fields: ParsedParamField[]): Record<string, string | boolean> {
  const values: Record<string, string | boolean> = {};
  for (const field of fields) {
    if (field.kind === "boolean") {
      values[field.key] = Boolean(field.defaultValue);
    } else if (field.defaultValue !== undefined && field.defaultValue !== null) {
      values[field.key] = String(field.defaultValue);
    } else if (field.kind === "enum" && field.enumValues?.[0]) {
      values[field.key] = field.enumValues[0];
    } else {
      values[field.key] = "";
    }
  }
  return values;
}

interface CustomRecipeDrawerProps {
  recipe: SerializedRecipeSpec | null;
  onClose: () => void;
  onLaunched: (result: { kind: "service" | "job"; jobId?: string; recipeId: string }) => void;
}

export function CustomRecipeDrawer({ recipe, onClose, onLaunched }: CustomRecipeDrawerProps) {
  const { pushToast } = useToast();
  const fields = useMemo(() => parseRecipeFields(recipe?.paramsJsonSchema), [recipe]);
  const [values, setValues] = useState<Record<string, string | boolean>>({});
  const [selectedGpus, setSelectedGpus] = useState<GpuTier[]>(["T4", "L4"]);
  const [idleTimeoutSec, setIdleTimeoutSec] = useState("600");
  const [keepAlive, setKeepAlive] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!recipe) return;
    setValues(buildInitialValues(parseRecipeFields(recipe.paramsJsonSchema)));
    setSelectedGpus(recipe.gpuPreferences.length > 0 ? [...recipe.gpuPreferences] : ["T4", "L4"]);
    setIdleTimeoutSec(String(recipe.defaultIdleTimeoutSec || 600));
    setKeepAlive(false);
    setError(null);
  }, [recipe]);

  useEffect(() => {
    if (!recipe) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus?.();
    };
  }, [recipe, onClose]);

  if (!recipe) return null;

  function toggleGpu(tier: GpuTier) {
    setSelectedGpus((prev) => {
      if (prev.includes(tier)) {
        const next = prev.filter((g) => g !== tier);
        return next.length > 0 ? next : [tier];
      }
      return [...prev, tier];
    });
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!recipe || submitting) return;
    setSubmitting(true);
    setError(null);

    try {
      const params: Record<string, unknown> = {};
      for (const field of fields) {
        const raw = values[field.key];
        if (field.kind === "boolean") {
          params[field.key] = Boolean(raw);
        } else if (field.kind === "number" || field.kind === "integer") {
          const text = typeof raw === "string" ? raw.trim() : "";
          if (text.length === 0) {
            if (field.required) {
              throw new Error(`Parameter "${field.key}" is required.`);
            }
            continue;
          }
          const num =
            field.kind === "integer" ? Number.parseInt(text, 10) : Number.parseFloat(text);
          if (!Number.isFinite(num)) {
            throw new Error(`Parameter "${field.key}" must be a valid number.`);
          }
          params[field.key] = num;
        } else {
          const text = typeof raw === "string" ? raw.trim() : "";
          if (text.length === 0) {
            if (field.required) {
              throw new Error(`Parameter "${field.key}" is required.`);
            }
            continue;
          }
          params[field.key] = text;
        }
      }

      if (recipe.kind === "service") {
        const parsedIdle = Number.parseInt(idleTimeoutSec, 10);
        await startServiceSession(recipe.id, {
          params,
          gpuPreferences: selectedGpus,
          ...(Number.isFinite(parsedIdle) && parsedIdle > 0 ? { idleTimeoutSec: parsedIdle } : {}),
        });
        pushToast(`Started custom service ${recipe.id}`, "ok");
        onLaunched({ kind: "service", recipeId: recipe.id });
        onClose();
      } else {
        const job = await submitJob({
          recipeId: recipe.id,
          params,
          gpuPreferences: selectedGpus,
          keepAlive,
        });
        pushToast(`Submitted custom job ${recipe.id} (${job.jobId.slice(0, 10)})`, "ok");
        onLaunched({ kind: "job", jobId: job.jobId, recipeId: recipe.id });
        onClose();
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      pushToast(msg, "error");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      className="drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      <dialog
        open
        className="slide-drawer custom-recipe-drawer"
        aria-modal="true"
        aria-label={`Configure and run ${recipe.name}`}
      >
        <div className="drawer-head">
          <div className="drawer-head-text">
            <div className="drawer-title-row">
              <SlidersIcon size={16} />
              <h2 className="card-title">{recipe.name}</h2>
              <span className="badge accent">
                {recipe.kind === "job" ? "Custom Job" : "Custom Service"}
              </span>
            </div>
            <div className="drawer-sub-row">
              <code>{recipe.id}</code>
              {recipe.description && <span className="card-sub">{recipe.description}</span>}
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="icon-btn"
            aria-label="Close recipe runner"
            onClick={onClose}
          >
            <XIcon size={16} />
          </button>
        </div>

        {error && (
          <div className="banner error" role="alert">
            {error}
          </div>
        )}

        <form className="form-stack drawer-form" onSubmit={(e) => void handleSubmit(e)}>
          {fields.length === 0 ? (
            <div className="empty-mini">
              This recipe takes no custom parameters — pick your preferred GPUs and launch.
            </div>
          ) : (
            fields.map((field) => {
              const inputId = `custom-param-${field.key}`;
              const val = values[field.key];

              if (field.kind === "boolean") {
                return (
                  <div className="field" key={field.key}>
                    <label className="checkbox-row" htmlFor={inputId}>
                      <input
                        id={inputId}
                        type="checkbox"
                        checked={Boolean(val)}
                        onChange={(e) =>
                          setValues((prev) => ({ ...prev, [field.key]: e.target.checked }))
                        }
                      />
                      <span>
                        <strong>{field.key}</strong>
                        {field.description ? ` — ${field.description}` : ""}
                      </span>
                    </label>
                  </div>
                );
              }

              if (field.kind === "enum" && field.enumValues) {
                return (
                  <div className="field" key={field.key}>
                    <label htmlFor={inputId}>
                      {field.key}
                      {field.required ? " *" : ""}
                    </label>
                    <ForgeSelect
                      id={inputId}
                      value={typeof val === "string" ? val : ""}
                      onChange={(next) => setValues((prev) => ({ ...prev, [field.key]: next }))}
                      options={field.enumValues.map((opt) => ({ value: opt, label: opt }))}
                      ariaLabel={field.key}
                    />
                    {field.description && <span className="card-sub">{field.description}</span>}
                  </div>
                );
              }

              const isNumeric = field.kind === "number" || field.kind === "integer";
              return (
                <div className="field" key={field.key}>
                  <label htmlFor={inputId}>
                    {field.key}
                    {field.required ? " *" : ""}
                  </label>
                  <input
                    id={inputId}
                    type={isNumeric ? "number" : "text"}
                    step={field.kind === "integer" ? 1 : "any"}
                    min={field.minimum}
                    max={field.maximum}
                    className="input"
                    value={typeof val === "string" ? val : ""}
                    onChange={(e) =>
                      setValues((prev) => ({ ...prev, [field.key]: e.target.value }))
                    }
                    placeholder={
                      field.defaultValue !== undefined ? String(field.defaultValue) : undefined
                    }
                    required={field.required}
                  />
                  {field.description && <span className="card-sub">{field.description}</span>}
                </div>
              );
            })
          )}

          <div className="field">
            <span className="field-caption">GPU Fallback Priority</span>
            <div className="gpu-selector-grid">
              {GPU_TIERS.map((tier) => {
                const rank = selectedGpus.indexOf(tier);
                const active = rank >= 0;
                return (
                  <button
                    key={tier}
                    type="button"
                    aria-pressed={active}
                    className={`gpu-select-chip ${active ? "active" : ""}`}
                    onClick={() => toggleGpu(tier)}
                  >
                    <span className="gpu-chip-head">
                      {active && <span className="gpu-priority-badge">#{rank + 1}</span>}
                      <strong>{tier}</strong>
                    </span>
                    <span className="card-sub">{active ? "Selected" : "Click to add"}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {recipe.kind === "service" ? (
            <div className="field">
              <label htmlFor="custom-idle-timeout">Idle Auto-Stop (seconds)</label>
              <input
                id="custom-idle-timeout"
                type="number"
                min={60}
                step={60}
                className="input"
                value={idleTimeoutSec}
                onChange={(e) => setIdleTimeoutSec(e.target.value)}
              />
            </div>
          ) : (
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={keepAlive}
                onChange={(e) => setKeepAlive(e.target.checked)}
              />
              <span>Keep VM warm after completion (auto-stops after idle timeout)</span>
            </label>
          )}

          <div className="drawer-footer">
            <button type="button" className="btn btn-sm" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary btn-sm" disabled={submitting}>
              <PlayIcon size={12} />
              <span>
                {submitting
                  ? "Launching…"
                  : recipe.kind === "service"
                    ? "Start Custom Service"
                    : "Run Custom Job"}
              </span>
            </button>
          </div>
        </form>
      </dialog>
    </div>
  );
}
