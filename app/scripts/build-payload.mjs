#!/usr/bin/env node
// app/scripts/build-payload.mjs
//
// Builds the self-contained daemon payload bundled by the Colab Forge desktop app:
//
//   app/payload/                         -> <App>.app/Contents/Resources/daemon/
//     package.json                       runtime metadata + compiled exports
//     dist/src/...                       compiled daemon & CLI (dist/src/server.js, dist/src/cli.js)
//     dist/recipes/...                   compiled built-in GPU recipes
//     web/dist/...                       compiled React Web Studio SPA
//     plugin/...                         Claude Code / cowork plugin manifest & skills
//     app/launcher.mjs                   orphan-guarded daemon launcher
//     node_modules/                      hoisted production dependencies (zero symlinks)
//   app/src-tauri/binaries/node-<triple> official Node.js 22 LTS binary, sha256-verified
//
// Usage: node scripts/build-payload.mjs [--skip-daemon-build]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const appDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(appDir, "..");
const payload = join(appDir, "payload");
const cache = join(appDir, ".cache");

const NODE_VERSION = "v22.23.5";
/**
 * SHA-256 of each official Node 22 LTS archive from nodejs.org/dist/v22.23.5/SHASUMS256.txt.
 * Checked locally rather than trusting a fetched SHASUMS file alongside the archive.
 */
const NODE_SHA256 = {
  "darwin-arm64": "e7131995759b61a0170b646010d2ad35a5d37b4cb0d471f3e8317eac6f742f3d",
  "darwin-x64": "c53383238206b9ae4db23c5d8a63645e2e753bec8ab51a49cc81939aa64e9422",
  "linux-arm64": "8bd3dc69eee8f3f226315a80d7d1d4faccf217a4c8fae500168ac2e38f3bdba3",
  "linux-x64": "c54118104acc524633b5abe106bbf44a53126ec8b4e5fa105cb92b5d7de8a1a1",
  "win-arm64": "c1856817f611738c77534efbff8a5a17990593eab24046bc8d2c23a77a160d13",
  "win-x64": "4a191082e9706866830379d577d2cc8a50c776fcd9436a8d061b063ed0d9a0e3",
};

const argv = process.argv.slice(2);
const PLATFORM = process.platform;
const ARCH = process.arch;

const TARGETS = {
  "darwin-arm64": { triple: "aarch64-apple-darwin", dist: "darwin-arm64", archive: "tar.gz" },
  "darwin-x64": { triple: "x86_64-apple-darwin", dist: "darwin-x64", archive: "tar.gz" },
  "linux-x64": { triple: "x86_64-unknown-linux-gnu", dist: "linux-x64", archive: "tar.gz" },
  "linux-arm64": { triple: "aarch64-unknown-linux-gnu", dist: "linux-arm64", archive: "tar.gz" },
  "win32-x64": { triple: "x86_64-pc-windows-msvc", dist: "win-x64", archive: "zip" },
  "win32-arm64": { triple: "aarch64-pc-windows-msvc", dist: "win-arm64", archive: "zip" },
};

const TARGET = TARGETS[`${PLATFORM}-${ARCH}`];
if (!TARGET) {
  throw new Error(`Unsupported platform/arch for Colab Forge desktop build: ${PLATFORM}-${ARCH}`);
}
const TRIPLE = TARGET.triple;
const EXE = PLATFORM === "win32" ? ".exe" : "";

function run(cmd, args, opts = {}) {
  const res = spawnSync(cmd, args, { stdio: "inherit", ...opts });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`${cmd} ${args.join(" ")} failed (exit ${res.status})`);
  }
}

function du(targetPath) {
  const st = lstatSync(targetPath);
  if (!st.isDirectory()) return st.size;
  let total = 0;
  for (const entry of readdirSync(targetPath)) {
    total += du(join(targetPath, entry));
  }
  return total;
}

const mb = (bytes) => `${(bytes / 1024 / 1024).toFixed(1)} MB`;

function prune(dir, predicate) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      prune(full, predicate);
    } else if (predicate(entry.name, full)) {
      rmSync(full, { force: true });
    }
  }
}

function packageDirs(nm) {
  const out = [];
  for (const entry of readdirSync(nm, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.name.startsWith(".")) continue;
    const full = join(nm, entry.name);
    if (entry.name.startsWith("@")) {
      for (const scoped of readdirSync(full, { withFileTypes: true })) {
        if (scoped.isDirectory() && existsSync(join(full, scoped.name, "package.json"))) {
          out.push(join(full, scoped.name));
        }
      }
    } else if (existsSync(join(full, "package.json"))) {
      out.push(full);
    }
  }
  return out;
}

function assertNoSymlinks(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isSymbolicLink()) {
      throw new Error(`payload contains a symlink: ${full}`);
    }
    if (entry.isDirectory()) {
      assertNoSymlinks(full);
    }
  }
}

// ---------------------------------------------------------------- 1. root build
const requiredBuildOutputs = [
  "dist/src/server.js",
  "dist/src/cli.js",
  "dist/recipes",
  "web/dist/index.html",
  "plugin",
];

const missingBeforeBuild = requiredBuildOutputs.some((rel) => !existsSync(join(repoRoot, rel)));
if (!argv.includes("--skip-daemon-build") || missingBeforeBuild) {
  run("pnpm", ["build"], { cwd: repoRoot, shell: PLATFORM === "win32" });
}
for (const rel of requiredBuildOutputs) {
  if (!existsSync(join(repoRoot, rel))) {
    throw new Error(`${rel} is missing: run \`pnpm build\` in the repo root`);
  }
}

// ---------------------------------------------------------------- 2. clean + copy
rmSync(payload, { recursive: true, force: true });
mkdirSync(join(payload, "app"), { recursive: true });
mkdirSync(join(payload, "web"), { recursive: true });

cpSync(join(repoRoot, "dist"), join(payload, "dist"), {
  recursive: true,
  filter: (src) => !src.endsWith(".map") && !src.endsWith(".tsbuildinfo"),
});
cpSync(join(repoRoot, "web", "dist"), join(payload, "web", "dist"), {
  recursive: true,
  filter: (src) => !src.endsWith(".map"),
});
cpSync(join(repoRoot, "plugin"), join(payload, "plugin"), { recursive: true });
copyFileSync(join(appDir, "scripts", "launcher.mjs"), join(payload, "app", "launcher.mjs"));

// ---------------------------------------------------------------- 3. package.json
const rootPkg = JSON.parse(readFileSync(join(repoRoot, "package.json"), "utf8"));
const exportsOut = {};
for (const [sub, target] of Object.entries(rootPkg.exports ?? {})) {
  if (typeof target === "string") {
    exportsOut[sub] = target;
  } else if (target && typeof target === "object") {
    const cleaned = {};
    if (target.types) cleaned.types = target.types;
    if (target.import) cleaned.import = target.import;
    if (target.default) cleaned.default = target.default;
    exportsOut[sub] = cleaned;
  }
}

writeFileSync(
  join(payload, "package.json"),
  `${JSON.stringify(
    {
      name: rootPkg.name,
      version: rootPkg.version,
      private: true,
      type: "module",
      bin: rootPkg.bin,
      exports: exportsOut,
      dependencies: rootPkg.dependencies,
      // Kept so copied pnpm-lock.yaml importer matches; never installed (--prod).
      devDependencies: rootPkg.devDependencies,
    },
    null,
    2,
  )}\n`,
);

// ---------------------------------------------------------------- 4. production deps
copyFileSync(join(repoRoot, "pnpm-lock.yaml"), join(payload, "pnpm-lock.yaml"));
run(
  "pnpm",
  [
    "install",
    "--prod",
    "--ignore-workspace",
    "--frozen-lockfile",
    "--config.node-linker=hoisted",
    "--config.package-import-method=copy",
    "--reporter=append-only",
  ],
  {
    cwd: payload,
    shell: PLATFORM === "win32",
  },
);

const nm = join(payload, "node_modules");
rmSync(join(nm, ".bin"), { recursive: true, force: true });
rmSync(join(nm, ".pnpm"), { recursive: true, force: true });
rmSync(join(nm, ".modules.yaml"), { force: true });
rmSync(join(payload, "pnpm-lock.yaml"), { force: true });

// Prune docs, type declarations, source maps, and raw TS sources not needed at runtime.
prune(
  nm,
  (name) => /\.(d\.ts|d\.mts|d\.cts|map|md|markdown)$/i.test(name) && !/^license/i.test(name),
);
prune(nm, (name) => /\.(ts|mts|cts|tsx)$/i.test(name) && !/\.d\.[mc]?ts$/i.test(name));

const JUNK_DIRS = new Set([
  "test",
  "tests",
  "__tests__",
  "benchmark",
  "benchmarks",
  ".github",
  "example",
  "examples",
]);
for (const pkgDir of packageDirs(nm)) {
  for (const entry of readdirSync(pkgDir, { withFileTypes: true })) {
    if (entry.isDirectory() && JUNK_DIRS.has(entry.name)) {
      rmSync(join(pkgDir, entry.name), { recursive: true, force: true });
    }
  }
}

// Drop web-workspace-only React packages if hoisted from the workspace lockfile.
const WEB_ONLY = ["react", "react-dom", "scheduler", "loose-envify", "js-tokens"];
for (const pkgDir of packageDirs(nm)) {
  const name = pkgDir.slice(nm.length + 1).replaceAll("\\", "/");
  if (WEB_ONLY.includes(name)) continue;
  const pj = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
  const deps = { ...pj.dependencies, ...pj.optionalDependencies };
  const needed = WEB_ONLY.filter((pkg) => pkg in deps);
  if (needed.length > 0) {
    throw new Error(`${name} depends on ${needed.join(", ")}: keep them in the payload`);
  }
}
for (const pkg of WEB_ONLY) {
  rmSync(join(nm, pkg), { recursive: true, force: true });
}
assertNoSymlinks(payload);

// ---------------------------------------------------------------- 5. Node 22 sidecar
mkdirSync(cache, { recursive: true });
const base = `node-${NODE_VERSION}-${TARGET.dist}`;
const archive = join(cache, `${base}.${TARGET.archive}`);
const curl = PLATFORM === "win32" ? "curl.exe" : "curl";

if (!existsSync(archive)) {
  run(curl, [
    "-fsSL",
    "--proto",
    "=https",
    "-o",
    archive,
    `https://nodejs.org/dist/${NODE_VERSION}/${base}.${TARGET.archive}`,
  ]);
}

const want = NODE_SHA256[TARGET.dist];
const got = createHash("sha256").update(readFileSync(archive)).digest("hex");
if (!want || want !== got) {
  rmSync(archive, { force: true });
  throw new Error(`sha256 mismatch for ${base}.${TARGET.archive} (expected ${want}, got ${got})`);
}

const member = PLATFORM === "win32" ? `${base}/node.exe` : `${base}/bin/node`;
run("tar", ["-xf", archive, "-C", cache, member]);

const binDir = join(appDir, "src-tauri", "binaries");
mkdirSync(binDir, { recursive: true });
const nodeOut = join(binDir, `node-${TRIPLE}${EXE}`);
copyFileSync(join(cache, member), nodeOut);
if (PLATFORM !== "win32") {
  chmodSync(nodeOut, 0o755);
}

if (PLATFORM === "darwin") {
  run("strip", ["-x", nodeOut]);
  run("codesign", ["--force", "--sign", "-", nodeOut]);
}

run(nodeOut, ["-e", 'process.stdout.write("node sidecar ok " + process.version + "\\n")']);

// ---------------------------------------------------------------- 6. report
console.log("\npayload ready:");
console.log(`  dist                   ${mb(du(join(payload, "dist")))}`);
console.log(`  web/dist               ${mb(du(join(payload, "web", "dist")))}`);
console.log(`  plugin                 ${mb(du(join(payload, "plugin")))}`);
console.log(`  node_modules           ${mb(du(nm))}`);
console.log(`  payload total          ${mb(du(payload))}`);
console.log(
  `  node ${NODE_VERSION} (${PLATFORM}-${ARCH})  ${mb(statSync(nodeOut).size)}  sha256 ok`,
);
