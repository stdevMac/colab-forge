// src/core/path-safety.ts
//
// Local filesystem path validation to prevent arbitrary sensitive file reads,
// ancestor-directory exfiltration, symlink escapes, and oversized preflight
// reads from HTTP/MCP inputs.

import { lstat, readdir, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, extname, isAbsolute, join, parse, resolve, sep } from "node:path";
import { PreflightValidationError } from "./recipe-api.js";

export interface SafePathOptions {
  /** Expected entry type when the path exists. Default: "any". */
  kind?: "file" | "dir" | "any";
  /** Maximum permitted file size in bytes (only enforced for files, or dir total if maxTotalBytes unset). */
  maxBytes?: number;
  /** Maximum permitted file count when recursively scanning a directory. Default: 10_000. */
  maxFiles?: number;
  /** Maximum permitted aggregate size in bytes when recursively scanning a directory. Default: 2 GiB. */
  maxTotalBytes?: number;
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

const DEFAULT_MAX_DIR_FILES = 10_000;
const DEFAULT_MAX_DIR_TOTAL_BYTES = 2 * 1024 * 1024 * 1024;
const SKIPPED_SCAN_DIRS = new Set([".git", "node_modules", ".venv", "__pycache__"]);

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
    resolve(home, ".azure"),
    resolve(home, ".gnupg"),
    resolve(home, ".kube"),
    resolve(home, ".docker"),
    resolve(home, ".netrc"),
    resolve(home, ".npmrc"),
    resolve(home, ".pypirc"),
    resolve(home, ".pgpass"),
    resolve(home, ".my.cnf"),
    resolve(home, ".gitconfig"),
    resolve(home, ".git-credentials"),
    resolve(home, ".bash_history"),
    resolve(home, ".zsh_history"),
    resolve(home, ".claude"),
    resolve(home, ".claude.json"),
    resolve(home, ".cursor", "mcp.json"),
    resolve(home, ".codex", "config.toml"),
    resolve(home, ".cache", "huggingface", "token"),
    resolve(home, ".huggingface", "token"),
    resolve(home, ".cargo", "credentials.toml"),
    resolve(home, ".cargo", "credentials"),
    resolve(home, "Library", "Keychains"),
    resolve(home, "Library", "Cookies"),
    resolve(home, "Library", "Application Support", "Claude"),
    resolve(home, "Library", "Application Support", "Google", "Chrome"),
    resolve(home, "Library", "Application Support", "Arc"),
    resolve(home, "Library", "Application Support", "BraveSoftware"),
    resolve(home, "Library", "Application Support", "Firefox"),
    resolve(home, ".config", "google-chrome"),
    resolve(home, ".config", "BraveSoftware"),
    resolve(home, ".mozilla"),
    resolve(home, ".config", "gcloud"),
    resolve(home, ".config", "gh"),
    resolve(home, ".config", "colab-forge"),
    resolve(home, ".config", "colab-forge", "secrets.json"),
    resolve(home, ".config", "colab-forge", "sessions.json"),
    resolve(home, ".config", "colab-forge", "state", "jobs.json"),
    resolve(home, ".config", "colab-forge", "logs"),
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

function normalizeForCompare(p: string): string {
  return process.platform === "darwin" ? p.toLowerCase() : p;
}

function isWithinOrEqual(candidate: string, ancestor: string): boolean {
  const normCandidate = normalizeForCompare(candidate);
  const normAncestor = normalizeForCompare(ancestor);
  if (normCandidate === normAncestor) {
    return true;
  }
  const prefix = normAncestor.endsWith(sep) ? normAncestor : `${normAncestor}${sep}`;
  return normCandidate.startsWith(prefix);
}

export function assertPathNotSensitive(
  candidatePath: string,
  label = "Path",
  opts?: { kind?: "file" | "dir" | "any" },
): void {
  const normalized = resolve(candidatePath);
  const rootDir = parse(normalized).root;
  const homeDir = resolve(homedir());

  if (normalized === rootDir || normalizeForCompare(normalized) === normalizeForCompare(homeDir)) {
    throw new PreflightValidationError(
      `${label} points to a protected root or home directory and cannot be accessed.`,
    );
  }

  for (const blocked of getBlockedPrefixes()) {
    if (isWithinOrEqual(normalized, blocked)) {
      throw new PreflightValidationError(
        `${label} points to a protected system or credential location and cannot be accessed.`,
      );
    }
    if (opts?.kind === "dir" || opts?.kind === undefined || opts?.kind === "any") {
      if (isWithinOrEqual(blocked, normalized)) {
        throw new PreflightValidationError(
          `${label} is an ancestor of a protected system or credential location and cannot be accessed.`,
        );
      }
    }
  }

  const base = basename(normalized).toLowerCase();
  if (
    base === ".env" ||
    base.startsWith(".env.") ||
    base === "id_rsa" ||
    base === "id_ed25519" ||
    base === "id_ecdsa" ||
    base === "id_dsa" ||
    base === "secrets.json" ||
    base.endsWith(".pem") ||
    base.endsWith(".key")
  ) {
    throw new PreflightValidationError(
      `${label} references a sensitive credential file ("${basename(normalized)}") and cannot be accessed.`,
    );
  }
}

async function validateDirectoryTree(
  realRoot: string,
  label: string,
  maxFiles: number,
  maxTotalBytes: number,
): Promise<void> {
  let fileCount = 0;
  let totalBytes = 0;
  const visitedDirs = new Set<string>([normalizeForCompare(realRoot)]);

  async function walk(currentDir: string): Promise<void> {
    const entries = await readdir(currentDir);
    for (const name of entries) {
      if (SKIPPED_SCAN_DIRS.has(name)) {
        continue;
      }
      const entryPath = join(currentDir, name);
      let entryStat: Awaited<ReturnType<typeof lstat>>;
      try {
        entryStat = await lstat(entryPath);
      } catch (err) {
        throw new PreflightValidationError(
          `${label} contains an unreadable entry ("${name}"): ${err instanceof Error ? err.message : String(err)}`,
        );
      }

      if (entryStat.isSymbolicLink()) {
        let targetReal: string;
        try {
          targetReal = await realpath(entryPath);
        } catch {
          throw new PreflightValidationError(
            `${label} contains a broken symlink ("${entryPath}") and cannot be accessed.`,
          );
        }
        if (!isWithinOrEqual(targetReal, realRoot)) {
          throw new PreflightValidationError(
            `${label} contains a symlink ("${entryPath}") resolving outside the directory root.`,
          );
        }
        assertPathNotSensitive(targetReal, label, { kind: "any" });

        const targetStat = await stat(targetReal);
        if (targetStat.isDirectory()) {
          const key = normalizeForCompare(targetReal);
          if (!visitedDirs.has(key)) {
            visitedDirs.add(key);
            await walk(targetReal);
          }
        } else if (targetStat.isFile()) {
          fileCount += 1;
          totalBytes += targetStat.size;
        } else {
          throw new PreflightValidationError(
            `${label} contains a symlink to a special file ("${entryPath}").`,
          );
        }
      } else if (entryStat.isDirectory()) {
        const key = normalizeForCompare(entryPath);
        if (!visitedDirs.has(key)) {
          visitedDirs.add(key);
          await walk(entryPath);
        }
      } else if (entryStat.isFile()) {
        fileCount += 1;
        totalBytes += entryStat.size;
      } else {
        throw new PreflightValidationError(
          `${label} contains an unsupported special file ("${entryPath}").`,
        );
      }

      if (fileCount > maxFiles) {
        throw new PreflightValidationError(
          `${label} exceeds maximum allowed file count (${maxFiles} files).`,
        );
      }
      if (totalBytes > maxTotalBytes) {
        const limitMb = (maxTotalBytes / (1024 * 1024)).toFixed(1);
        throw new PreflightValidationError(
          `${label} exceeds maximum allowed total size (${limitMb} MiB).`,
        );
      }
    }
  }

  await walk(realRoot);
}

/**
 * Validates that a local file or directory path exists, is not a sensitive
 * credential/system file (even through symlinks or ancestor directories),
 * matches the expected type, and respects size/file-count limits.
 */
export async function assertSafeLocalPath(
  inputPath: string,
  opts: SafePathOptions = {},
): Promise<SafePathResult> {
  const label = opts.label ?? "Path";
  if (!inputPath || typeof inputPath !== "string" || inputPath.includes("\0")) {
    throw new PreflightValidationError(`${label} is invalid.`);
  }

  const kind = opts.kind ?? "any";
  const baseDir = opts.cwd ?? process.cwd();
  const resolvedPath = isAbsolute(inputPath) ? resolve(inputPath) : resolve(baseDir, inputPath);
  assertPathNotSensitive(resolvedPath, label, { kind });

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
  const targetStat = linkStat.isSymbolicLink() ? await stat(realPath) : linkStat;
  const effectiveKind = targetStat.isDirectory() ? "dir" : "file";
  assertPathNotSensitive(realPath, label, { kind: effectiveKind });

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

  if (targetStat.isDirectory()) {
    const maxFiles = opts.maxFiles ?? DEFAULT_MAX_DIR_FILES;
    const maxTotalBytes = opts.maxTotalBytes ?? opts.maxBytes ?? DEFAULT_MAX_DIR_TOTAL_BYTES;
    await validateDirectoryTree(realPath, label, maxFiles, maxTotalBytes);
  }

  return {
    resolvedPath,
    realPath,
    sizeBytes: targetStat.isFile() ? targetStat.size : undefined,
  };
}
