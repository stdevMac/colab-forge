import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

let cachedVersion: string | null = null;

/**
 * Resolves the application version from the repository/package `package.json`
 * once and caches it. Falls back to "0.1.0" if unavailable.
 */
export function getAppVersion(): string {
  if (cachedVersion !== null) {
    return cachedVersion;
  }

  let dir = path.dirname(fileURLToPath(import.meta.url));
  for (let i = 0; i < 5; i++) {
    const candidate = path.join(dir, "package.json");
    try {
      const parsed = JSON.parse(readFileSync(candidate, "utf8")) as {
        name?: unknown;
        version?: unknown;
      };
      if (
        typeof parsed.version === "string" &&
        parsed.version.trim().length > 0 &&
        (parsed.name === "colab-forge" || i >= 1)
      ) {
        cachedVersion = parsed.version.trim();
        return cachedVersion;
      }
    } catch {
      // Keep walking upward
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }

  cachedVersion = "0.1.0";
  return cachedVersion;
}
