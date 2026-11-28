// scripts/check-pack.mjs
//
// Checks what `npm pack` would publish, without running any package script:
//   node scripts/check-pack.mjs        (or `pnpm check:pack`, after `pnpm build`)
//
// Fails when a bin or export target is missing from the tarball, when required
// directories/files (dist/src, dist/recipes, web/dist, plugin, README.md, LICENSE) are
// absent, or when the tarball carries something that must never ship: secrets,
// .env files, private keys, plan files, tests, source maps, raw .ts sources,
// or runtime artifact directories (runs/, outputs/).
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

/** Top-level entries the package may contain (npm always adds package.json). */
export const ALLOWED_TOP = new Set([
  "dist",
  "web",
  "plugin",
  "package.json",
  "README.md",
  "LICENSE",
  "NOTICE",
  "CHANGELOG.md",
  "SECURITY.md",
]);

/** What tsc writes under dist/: compiled src/ and recipes/. */
export const ALLOWED_DIST = new Set(["src", "recipes"]);

/**
 * Export conditions that only resolve inside this repository (tsx runs the
 * TypeScript sources with --conditions=colab-forge-source); their targets are
 * not published.
 */
export const REPO_ONLY_CONDITIONS = new Set(["colab-forge-source"]);

export const REQUIRED_PREFIXES = ["dist/src/", "dist/recipes/", "web/dist/", "plugin/"];
export const REQUIRED_FILES = ["README.md", "LICENSE"];

const FORBIDDEN = [
  { test: (base) => /^\.env(\..*)?$/.test(base) && base !== ".env.example", why: "an .env file" },
  { test: (base) => /^id_(ed25519|rsa|ecdsa)(\..*)?$/i.test(base), why: "an SSH key file" },
  { test: (base) => base === "admin-token", why: "an admin token" },
  { test: (base) => base === "secrets.json" || /^\.secrets\./.test(base), why: "a secrets file" },
  { test: (base) => /\.(test|spec)\.[cm]?[jt]sx?(\.map)?$/.test(base), why: "a test file" },
  { test: (base) => base === ".npmrc", why: "an npm config file (it can hold a token)" },
  { test: (base) => /plan.*\.md$/i.test(base), why: "a planning document" },
  { test: (base) => base.endsWith(".map"), why: "a source map" },
  { test: (base) => base.endsWith(".tsbuildinfo"), why: "a TypeScript build info file" },
  {
    test: (base) => /\.[cm]?tsx?$/.test(base) && !/\.d\.[cm]?ts$/.test(base),
    why: "TypeScript source (publish the compiled .js and .d.ts)",
  },
  {
    test: (base) => /\.(pem|key|p12|pfx)$/i.test(base),
    why: "a private key or certificate bundle",
  },
];

const FORBIDDEN_DIRS = new Set([
  "tests",
  "test",
  "__tests__",
  "fixtures",
  "__fixtures__",
  "coverage",
  "runs",
  "outputs",
]);

/** Collect every target path a package.json field points to, as tarball-relative paths. */
export function targetsOf(pkg) {
  const out = [];
  const add = (where, value) => {
    if (typeof value === "string") out.push({ where, path: value.replace(/^\.\//, "") });
  };
  if (typeof pkg.bin === "string") add("bin", pkg.bin);
  else for (const [k, v] of Object.entries(pkg.bin ?? {})) add(`bin.${k}`, v);
  add("main", pkg.main);
  add("types", pkg.types);
  const walk = (where, node) => {
    if (typeof node === "string") add(where, node);
    else if (node && typeof node === "object")
      for (const [k, v] of Object.entries(node))
        if (!REPO_ONLY_CONDITIONS.has(k)) walk(`${where}[${JSON.stringify(k)}]`, v);
  };
  walk("exports", pkg.exports);
  return out;
}

/**
 * Pure check of an `npm pack --json` entry against package.json.
 * Returns the list of problems (empty when the package is fine).
 */
export function checkPack(pkg, packed) {
  const problems = [];
  const paths = packed.files.map((f) => f.path);
  const present = new Set(paths);

  for (const t of targetsOf(pkg)) {
    if (t.path.includes("*")) continue;
    if (!present.has(t.path))
      problems.push(`${t.where} points to ${t.path}, which is not in the package`);
  }

  for (const prefix of REQUIRED_PREFIXES) {
    if (!paths.some((p) => p.startsWith(prefix))) {
      problems.push(`missing required directory contents: ${prefix}`);
    }
  }

  for (const requiredFile of REQUIRED_FILES) {
    if (!present.has(requiredFile)) {
      problems.push(`missing required file: ${requiredFile}`);
    }
  }

  for (const p of paths) {
    const parts = p.split("/");
    const base = parts[parts.length - 1];
    if (!ALLOWED_TOP.has(parts[0])) problems.push(`unexpected top-level entry: ${p}`);
    if (parts[0] === "dist" && parts.length > 1 && !ALLOWED_DIST.has(parts[1])) {
      problems.push(
        `unexpected dist entry: ${p} (a stale or stray build output; rebuild from a clean dist)`,
      );
    }
    if (parts[0] === "web" && parts.length > 1 && parts[1] !== "dist") {
      problems.push(`unexpected web entry: ${p} (only web/dist should be published)`);
    }
    for (const rule of FORBIDDEN) {
      if (rule.test(base)) problems.push(`${p} is ${rule.why}`);
    }
    const dir = parts.slice(0, -1).find((d) => FORBIDDEN_DIRS.has(d));
    if (dir) problems.push(`${p} is inside a ${dir}/ directory`);
  }

  return problems;
}

function runNpmPack(cwd) {
  const npm = process.platform === "win32" ? "npm.cmd" : "npm";
  const r = spawnSync(npm, ["pack", "--dry-run", "--json", "--ignore-scripts"], {
    cwd,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
    shell: process.platform === "win32",
  });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`npm pack failed (exit ${r.status}):\n${r.stderr}`);
  const parsed = JSON.parse(r.stdout);
  if (!Array.isArray(parsed) || !parsed[0]?.files)
    throw new Error("unexpected npm pack --json output");
  return parsed[0];
}

const kb = (n) => `${(n / 1024).toFixed(1)} KiB`;

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const pkg = JSON.parse(readFileSync(resolve(repoRoot, "package.json"), "utf8"));
  const packed = runNpmPack(repoRoot);
  const problems = checkPack(pkg, packed);
  console.log(
    `${packed.name}@${packed.version}: ${packed.entryCount} files, ${kb(packed.size)} packed, ${kb(packed.unpackedSize)} unpacked`,
  );
  if (problems.length > 0) {
    console.error(`check-pack: ${problems.length} problem(s):`);
    for (const p of problems) console.error(`  - ${p}`);
    process.exit(1);
  }
  console.log("check-pack: ok");
}
