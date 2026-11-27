#!/usr/bin/env node
// app/scripts/bundle.mjs
//
// Runs `tauri build` with the native bundle targets for the current OS:
//   macOS   -> Colab Forge.app (ad-hoc signed)
//   Linux   -> .deb and .AppImage
//   Windows -> NSIS per-user installer
// Extra CLI flags (e.g. `--debug`) are forwarded to `tauri build`.

import { spawnSync } from "node:child_process";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const BUNDLES = {
  darwin: "app",
  linux: "deb,appimage",
  win32: "nsis",
};

const bundles = BUNDLES[process.platform];
if (!bundles) {
  throw new Error(`No desktop bundle configured for platform: ${process.platform}`);
}

const bin = join(dirname(fileURLToPath(import.meta.url)), "..", "node_modules", ".bin");
const pathKey = Object.keys(process.env).find((k) => k.toUpperCase() === "PATH") ?? "PATH";
const env = {
  ...process.env,
  [pathKey]: [bin, process.env[pathKey]].filter(Boolean).join(delimiter),
};

const res = spawnSync("tauri", ["build", "--bundles", bundles, ...process.argv.slice(2)], {
  stdio: "inherit",
  env,
  shell: process.platform === "win32",
});

if (res.error) {
  console.error(`could not run tauri: ${res.error.message}`);
}
process.exit(res.status ?? 1);
