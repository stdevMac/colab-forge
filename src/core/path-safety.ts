// src/core/path-safety.ts
//
// Local filesystem path validation to prevent arbitrary sensitive file reads,
// symlink escapes, and oversized preflight reads from HTTP/MCP inputs.

import { lstat, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, extname, isAbsolute, resolve, sep } from "node:path";
import { PreflightValidationError } from "./recipe-api.js";

export interface SafePathOptions {
  /** Expected entry type when the path exists. Default: "any". */
  kind?: "file" | "dir" | "any";
  /** Maximum permitted file size in bytes (only enforced for files). */
  maxBytes?: number;
  /** Human-readable field label for clear error messages. */
  label?: string;
  /** Base directory used when inputPath is relative. Default: process.cwd(). */
  cwd?: string;
}

export interface SafePathResult {
  resolvedPath: string;
  realPath: string;
  sizeBytes?: number;
}

const SAFE_OUTPUT_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".wav",
  ".mp3",
  ".ogg",
  ".flac",
  ".mp4",
  ".webm",
  ".json",
  ".txt",
]);

export function isSafeOutputExtension(filePath: string): boolean {
  return SAFE_OUTPUT_EXTENSIONS.has(extname(filePath).toLowerCase());
}

export function sanitizeFilename(name: string): string {
  const base = basename(name).replace(/[^a-zA-Z0-9._-]/g, "_");
  return base.replace(/^\.+/, "") || "file";
}

function getBlockedPrefixes(): string[] {
  const home = homedir();
  const prefixes = [
    resolve(home, ".ssh"),
    resolve(home, ".aws"),
    resolve(home, ".gnupg"),
    resolve(home, ".kube"),
    resolve(home, ".docker"),
    resolve(home, ".netrc"),
    resolve(home, ".npmrc"),
    resolve(home, ".pypirc"),
    resolve(home, ".git-credentials"),
    resolve(home, ".bash_history"),
    resolve(home, ".zsh_history"),
    resolve(home, "Library", "Keychains"),
    resolve(home, "Library", "Cookies"),
    resolve(home, "Library", "Application Support", "Google", "Chrome"),
    resolve(home, ".config", "gcloud"),
    resolve(home, ".config", "gh"),
    resolve(home, ".config", "colab-forge", "secrets.json"),
    resolve(home, ".config", "colab-forge", "sessions.json"),
    resolve(home, ".config", "colab-forge", "id_ed25519"),
    resolve(home, ".config", "colab-forge", "id_ed25519.pub"),
    "/etc/shadow",
    "/etc/master.passwd",
    "/etc/sudoers",
    "/private/etc/shadow",
    "/private/etc/master.passwd",
    "/private/etc/sudoers",
    "/proc",
    "/sys",
    "/dev",
  ];
  return prefixes;
}

function isWithinOrEqual(candidate: string, blocked: string): boolean {
  if (process.platform === "darwin") {
    const lowerCandidate = candidate.toLowerCase();
    const lowerBlocked = blocked.toLowerCase();
    return lowerCandidate === lowerBlocked || lowerCandidate.startsWith(`${lowerBlocked}${sep}`);
  }
  return candidate === blocked || candidate.startsWith(`${blocked}${sep}`);
}

export function assertPathNotSensitive(candidatePath: string, label = "Path"): void {
  const normalized = resolve(candidatePath);
  for (const blocked of getBlockedPrefixes()) {
    if (isWithinOrEqual(normalized, blocked)) {
      throw new PreflightValidationError(
        `${label} points to a protected system or credential location and cannot be accessed.`,
      );
    }
  }
  const base = basename(normalized).toLowerCase();
  if (
    base === ".env" ||
    base.startsWith(".env.") ||
    base === "id_rsa" ||
    base === "id_ed25519" ||
    base === "secrets.json"
  ) {
    throw new PreflightValidationError(
      `${label} references a sensitive credential file ("${basename(normalized)}") and cannot be accessed.`,
    );
  }
}

/**
 * Validates that a local file or directory path exists, is not a sensitive
 * credential/system file (even through symlinks), matches the expected type,
 * and respects any maxBytes limit.
 */
export async function assertSafeLocalPath(
  inputPath: string,
  opts: SafePathOptions = {},
): Promise<SafePathResult> {
  const label = opts.label ?? "Path";
  if (!inputPath || typeof inputPath !== "string" || inputPath.includes("\0")) {
    throw new PreflightValidationError(`${label} is invalid.`);
  }

  const baseDir = opts.cwd ?? process.cwd();
  const resolvedPath = isAbsolute(inputPath) ? resolve(inputPath) : resolve(baseDir, inputPath);
  assertPathNotSensitive(resolvedPath, label);

  let linkStat: Awaited<ReturnType<typeof lstat>>;
  try {
    linkStat = await lstat(resolvedPath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
      throw new PreflightValidationError(`${label} not found: ${resolvedPath}`);
    }
    throw new PreflightValidationError(
      `${label} cannot be accessed: ${err instanceof Error ? err.message : String(err)}`,
    );
  }

  const realPath = await realpath(resolvedPath);
  assertPathNotSensitive(realPath, label);

  const targetStat = linkStat.isSymbolicLink() ? await stat(realPath) : linkStat;

  const kind = opts.kind ?? "any";
  if (kind === "file" && !targetStat.isFile()) {
    throw new PreflightValidationError(`${label} must be a regular file: ${resolvedPath}`);
  }
  if (kind === "dir" && !targetStat.isDirectory()) {
    throw new PreflightValidationError(`${label} must be a directory: ${resolvedPath}`);
  }
  if (!targetStat.isFile() && !targetStat.isDirectory()) {
    throw new PreflightValidationError(
      `${label} must be a regular file or directory: ${resolvedPath}`,
    );
  }

  if (targetStat.isFile() && opts.maxBytes !== undefined && targetStat.size > opts.maxBytes) {
    const limitMb = (opts.maxBytes / (1024 * 1024)).toFixed(1);
    const actualMb = (targetStat.size / (1024 * 1024)).toFixed(1);
    throw new PreflightValidationError(
      `${label} (${actualMb} MiB) exceeds maximum allowed size (${limitMb} MiB).`,
    );
  }

  return {
    resolvedPath,
    realPath,
    sizeBytes: targetStat.isFile() ? targetStat.size : undefined,
  };
}
