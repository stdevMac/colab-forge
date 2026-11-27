// src/core/secrets-store.ts
//
// File-secured local secrets vault for HF_TOKEN and optional user API keys.
// Stored under ~/.config/colab-forge/secrets.json with 0o700 dir / 0o600 file perms.
// Never exposed verbatim over HTTP/MCP APIs or persisted in JobRecord / jobs.json.

import { randomBytes } from "node:crypto";
import { chmod, lstat, mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { SecretMetadata } from "./types.js";

export const SECRET_NAME_RE = /^[A-Z][A-Z0-9_]{1,63}$/;

export const KNOWN_SECRETS: ReadonlyArray<{ name: string; description: string }> = [
  {
    name: "HF_TOKEN",
    description:
      "Hugging Face access token for gated models (FLUX, Llama, Qwen-VL) and Hub uploads",
  },
  {
    name: "WANDB_API_KEY",
    description: "Optional Weights & Biases API key for training telemetry",
  },
];

interface StoredSecretEntry {
  value: string;
  updatedAt: string;
}

interface StoredSecretsFile {
  version: 1;
  secrets: Record<string, StoredSecretEntry>;
}

const SENSITIVE_KEY_RE =
  /(?:^|[_-])(token|secret|password|passwd|apikey|api_key|auth|credential|private_key)$/i;

export function maskSecretValue(value: string): string {
  const trimmed = value.trim();
  if (trimmed.length <= 6) return "••••••";
  const prefix = trimmed.slice(0, Math.min(4, Math.floor(trimmed.length / 3)));
  const suffix = trimmed.slice(-3);
  return `${prefix}…${suffix}`;
}

export function isSensitiveKey(key: string): boolean {
  const lower = key.toLowerCase();
  if (
    lower === "hftoken" ||
    lower === "hf_token" ||
    lower === "authorization" ||
    lower === "cookie" ||
    lower === "set-cookie"
  ) {
    return true;
  }
  return SENSITIVE_KEY_RE.test(key);
}

/**
 * Deeply redacts secret parameters (such as hfToken or env values) before
 * storing JobRecord.params on disk or exposing them via HTTP/MCP/SSE.
 */
export function redactSensitiveParams(params: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (key === "env" && value && typeof value === "object" && !Array.isArray(value)) {
      const redactedEnv: Record<string, string> = {};
      for (const envKey of Object.keys(value as Record<string, unknown>)) {
        redactedEnv[envKey] = "[REDACTED]";
      }
      out[key] = redactedEnv;
      continue;
    }
    if (isSensitiveKey(key)) {
      if (typeof value === "string" && value.length > 0) {
        out[key] = "[REDACTED]";
      }
      continue;
    }
    if (value && typeof value === "object" && !Array.isArray(value)) {
      out[key] = redactSensitiveParams(value as Record<string, unknown>);
      continue;
    }
    out[key] = value;
  }
  return out;
}

/**
 * Redacts common token shapes (Hugging Face hf_*, OpenAI sk-*, Bearer headers)
 * from logs and error messages.
 */
export function redactSensitiveText(text: string): string {
  return text
    .replace(/\bhf_[A-Za-z0-9]{12,}\b/g, "hf_[REDACTED]")
    .replace(/\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b/g, "sk-[REDACTED]")
    .replace(/\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi, "$1[REDACTED]")
    .replace(/(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|WANDB_API_KEY)=([^\s'"]+)/g, "$1=[REDACTED]");
}

export class SecretsStore {
  readonly filePath: string;
  private entries = new Map<string, StoredSecretEntry>();
  private loaded = false;

  constructor(configDir?: string) {
    const baseDir = configDir ?? join(homedir(), ".config", "colab-forge");
    this.filePath = join(baseDir, "secrets.json");
  }

  async load(): Promise<void> {
    this.loaded = true;
    this.entries.clear();
    try {
      const st = await lstat(this.filePath);
      if (st.isSymbolicLink() || !st.isFile()) {
        throw new Error(`Refusing to read non-regular secrets file: ${this.filePath}`);
      }
      const raw = await readFile(this.filePath, "utf8");
      const parsed = JSON.parse(raw) as Partial<StoredSecretsFile>;
      if (parsed && typeof parsed.secrets === "object" && parsed.secrets !== null) {
        for (const [name, entry] of Object.entries(parsed.secrets)) {
          if (
            SECRET_NAME_RE.test(name) &&
            entry &&
            typeof entry.value === "string" &&
            entry.value.length > 0
          ) {
            this.entries.set(name, {
              value: entry.value,
              updatedAt:
                typeof entry.updatedAt === "string" ? entry.updatedAt : new Date().toISOString(),
            });
          }
        }
      }
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === "ENOENT") return;
      throw err;
    }
  }

  private async ensureLoaded(): Promise<void> {
    if (!this.loaded) {
      await this.load();
    }
  }

  async get(name: string): Promise<string | undefined> {
    await this.ensureLoaded();
    const envFallback = process.env[name];
    return this.entries.get(name)?.value ?? (envFallback?.trim() || undefined);
  }

  async getAll(): Promise<Record<string, string>> {
    await this.ensureLoaded();
    const result: Record<string, string> = {};
    for (const [name, entry] of this.entries.entries()) {
      result[name] = entry.value;
    }
    // Include process.env HF_TOKEN fallback if not explicitly overridden in vault
    if (!result.HF_TOKEN && process.env.HF_TOKEN?.trim()) {
      result.HF_TOKEN = process.env.HF_TOKEN.trim();
    }
    return result;
  }

  async listMetadata(): Promise<SecretMetadata[]> {
    await this.ensureLoaded();
    const knownMap = new Map(KNOWN_SECRETS.map((k) => [k.name, k.description]));
    const names = new Set<string>([...KNOWN_SECRETS.map((k) => k.name), ...this.entries.keys()]);
    const list: SecretMetadata[] = [];

    for (const name of names) {
      const stored = this.entries.get(name);
      const envVal = !stored ? process.env[name]?.trim() : undefined;
      if (stored) {
        list.push({
          name,
          isSet: true,
          preview: maskSecretValue(stored.value),
          updatedAt: stored.updatedAt,
          description: knownMap.get(name),
        });
      } else if (envVal) {
        list.push({
          name,
          isSet: true,
          preview: `${maskSecretValue(envVal)} (env)`,
          description: knownMap.get(name),
        });
      } else {
        list.push({
          name,
          isSet: false,
          description: knownMap.get(name),
        });
      }
    }
    return list;
  }

  async set(name: string, value: string): Promise<SecretMetadata> {
    await this.ensureLoaded();
    if (!SECRET_NAME_RE.test(name)) {
      throw new Error(
        `Invalid secret name "${name}". Must match ${SECRET_NAME_RE.source} (uppercase letters, digits, underscores).`,
      );
    }
    const trimmed = value.trim();
    if (!trimmed) {
      throw new Error(`Secret "${name}" cannot be empty. Use DELETE to remove it.`);
    }
    if (trimmed.length > 4096) {
      throw new Error(`Secret "${name}" exceeds maximum length (4096 chars).`);
    }

    const updatedAt = new Date().toISOString();
    this.entries.set(name, { value: trimmed, updatedAt });
    await this.persist();

    const known = KNOWN_SECRETS.find((k) => k.name === name);
    return {
      name,
      isSet: true,
      preview: maskSecretValue(trimmed),
      updatedAt,
      description: known?.description,
    };
  }

  async delete(name: string): Promise<boolean> {
    await this.ensureLoaded();
    const existed = this.entries.delete(name);
    if (existed) {
      await this.persist();
    }
    return existed;
  }

  private async persist(): Promise<void> {
    const dir = dirname(this.filePath);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700).catch(() => {});

    // Refuse writing through a symlink target
    try {
      const st = await lstat(this.filePath);
      if (st.isSymbolicLink()) {
        throw new Error(`Refusing to overwrite symlink secrets file: ${this.filePath}`);
      }
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
        throw err;
      }
    }

    const payload: StoredSecretsFile = {
      version: 1,
      secrets: Object.fromEntries(this.entries.entries()),
    };
    const tmpPath = `${this.filePath}.${randomBytes(8).toString("hex")}.tmp`;
    await writeFile(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, {
      encoding: "utf8",
      mode: 0o600,
      flag: "wx",
    });
    try {
      await chmod(tmpPath, 0o600).catch(() => {});
      await rename(tmpPath, this.filePath);
      await chmod(this.filePath, 0o600).catch(() => {});
    } catch (err) {
      await unlink(tmpPath).catch(() => {});
      throw err;
    }
  }
}
