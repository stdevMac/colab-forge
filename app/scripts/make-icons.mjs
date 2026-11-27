#!/usr/bin/env node
// app/scripts/make-icons.mjs
//
// Zero-dependency pure Node PNG generator for Colab Forge icons:
//   src-tauri/icons/source.png               1024x1024 app icon (obsidian squircle + amber GPU/anvil + spark)
//   src-tauri/icons/tray.png                 44x44 monochrome macOS template image (idle)
//   src-tauri/icons/tray-active.png          44x44 monochrome macOS template image (active GPU badge)
//   src-tauri/icons/tray-starting.png        44x44 monochrome macOS template image (dashed starting frame)
//   src-tauri/icons/tray-attention.png       44x44 monochrome macOS template image (error/attention badge)
//   src-tauri/icons/tray-color.png           64x64 colour tray icon for Linux/Windows (idle)
//   src-tauri/icons/tray-color-active.png    64x64 colour tray icon (emerald active dot)
//   src-tauri/icons/tray-color-starting.png  64x64 colour tray icon (amber starting dot)
//   src-tauri/icons/tray-color-attention.png 64x64 colour tray icon (crimson error dot)
//
// Also invokes local `@tauri-apps/cli` (`tauri icon`) to generate `.icns`, `.ico`,
// `32x32.png`, `128x128.png`, `128x128@2x.png`, and `icon.png` from `source.png`.

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const appDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(appDir, "src-tauri", "icons");
mkdirSync(outDir, { recursive: true });

// ---------------------------------------------------------------- PNG encoder
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc = CRC_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBuf = Buffer.from(type, "ascii");
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePng(width, height, rgba) {
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter None
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(raw, { level: 9 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

// ---------------------------------------------------------------- SDF primitives
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (edge0, edge1, x) => {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
};

function sdRoundedBox(px, py, cx, cy, hw, hh, r) {
  const dx = Math.abs(px - cx) - (hw - r);
  const dy = Math.abs(py - cy) - (hh - r);
  const ox = Math.max(dx, 0);
  const oy = Math.max(dy, 0);
  return Math.hypot(ox, oy) + Math.min(Math.max(dx, dy), 0) - r;
}

function sdCircle(px, py, cx, cy, r) {
  return Math.hypot(px - cx, py - cy) - r;
}

/** 4-point forge spark (concave diamond / astroid). */
function sdSpark(px, py, cx, cy, radius) {
  const x = Math.abs(px - cx) / radius;
  const y = Math.abs(py - cy) / radius;
  // Crisp star contour: x^0.62 + y^0.62 <= 1
  const val = x ** 0.62 + y ** 0.62;
  return (val - 1.0) * radius * 0.45;
}

/**
 * Geometric GPU-anvil silhouette in normalized [-1, 1] coordinates:
 * - Upper flared anvil horn / GPU heatsink deck
 * - Tapered waist
 * - Solid forged base plate
 */
function sdAnvil(nx, ny) {
  // Top deck (y from -0.22 to 0.04, wider right horn)
  const deck = sdRoundedBox(nx, ny, 0.02, -0.07, 0.54, 0.14, 0.06);
  // Left beveled horn extension
  const horn = sdRoundedBox(nx, ny, -0.34, -0.1, 0.24, 0.095, 0.05);
  // Narrow waist
  const waist = sdRoundedBox(nx, ny, 0.0, 0.16, 0.24, 0.15, 0.05);
  // Wide solid base
  const base = sdRoundedBox(nx, ny, 0.0, 0.36, 0.48, 0.11, 0.055);
  return Math.min(deck, horn, waist, base);
}

/** GPU pin ticks along the bottom of the anvil base (subtle hardware motif). */
function sdPins(nx, ny) {
  let d = 1e9;
  for (const x of [-0.28, -0.095, 0.095, 0.28]) {
    d = Math.min(d, sdRoundedBox(nx, ny, x, 0.56, 0.045, 0.075, 0.02));
  }
  return d;
}

function blendOver(dst, srcR, srcG, srcB, srcA) {
  const a = clamp(srcA, 0, 1);
  if (a <= 0) return dst;
  const outA = a + dst[3] * (1 - a);
  if (outA <= 1e-6) return [0, 0, 0, 0];
  return [
    (srcR * a + dst[0] * dst[3] * (1 - a)) / outA,
    (srcG * a + dst[1] * dst[3] * (1 - a)) / outA,
    (srcB * a + dst[2] * dst[3] * (1 - a)) / outA,
    outA,
  ];
}

function render(width, height, samples, sampleFn) {
  const buf = Buffer.alloc(width * height * 4);
  const invS = 1 / samples;
  const weight = invS * invS;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      for (let sy = 0; sy < samples; sy++) {
        for (let sx = 0; sx < samples; sx++) {
          const px = x + (sx + 0.5) * invS;
          const py = y + (sy + 0.5) * invS;
          const [sr, sg, sb, sa] = sampleFn(px, py);
          r += sr * sa * weight;
          g += sg * sa * weight;
          b += sb * sa * weight;
          a += sa * weight;
        }
      }
      const idx = (y * width + x) * 4;
      if (a > 1e-6) {
        buf[idx] = Math.round(clamp(r / a, 0, 255));
        buf[idx + 1] = Math.round(clamp(g / a, 0, 255));
        buf[idx + 2] = Math.round(clamp(b / a, 0, 255));
        buf[idx + 3] = Math.round(clamp(a * 255, 0, 255));
      }
    }
  }
  return encodePng(width, height, buf);
}

// ---------------------------------------------------------------- 1. App Icon (1024x1024)
function makeAppIcon() {
  const size = 1024;
  return render(size, size, 2, (px, py) => {
    let col = [0, 0, 0, 0];

    // macOS rounded squircle background (824x824 centered, rx=185)
    const dBg = sdRoundedBox(px, py, 512, 512, 412, 412, 185);
    if (dBg < 2) {
      const cov = 1 - smoothstep(-1.2, 1.2, dBg);
      const tY = clamp((py - 100) / 824, 0, 1);
      // Deep obsidian slate vertical gradient with subtle warm forge glow near top center
      let r = lerp(30, 11, tY);
      let g = lerp(41, 17, tY);
      let b = lerp(64, 32, tY);

      const glowDist = Math.hypot(px - 512, py - 355) / 380;
      const glow = Math.max(0, 1 - glowDist) ** 2.2 * 0.42;
      r = lerp(r, 249, glow);
      g = lerp(g, 115, glow);
      b = lerp(b, 22, glow);

      col = blendOver(col, r, g, b, cov);

      // Subtle glass rim highlight
      const rim = Math.abs(dBg + 2.5) - 2.2;
      if (rim < 1.5) {
        const rimCov = (1 - smoothstep(-1, 1, rim)) * cov * 0.14;
        col = blendOver(col, 255, 255, 255, rimCov);
      }
    }

    // Normalized mark coordinates centered inside the squircle
    const nx = (px - 512) / 315;
    const ny = (py - 565) / 315;

    // GPU pins under the anvil base (cool cyan-silver accent)
    const dPins = sdPins(nx, ny);
    if (dPins < 0.02) {
      const cov = 1 - smoothstep(-0.005, 0.005, dPins);
      col = blendOver(col, 56, 189, 248, cov);
    }

    // Forged GPU-anvil body (bright forged steel/white-silver gradient)
    const dAnvil = sdAnvil(nx, ny);
    if (dAnvil < 0.02) {
      const cov = 1 - smoothstep(-0.005, 0.005, dAnvil);
      const t = clamp((ny + 0.25) / 0.75, 0, 1);
      const r = lerp(248, 186, t);
      const g = lerp(250, 202, t);
      const b = lerp(252, 224, t);
      col = blendOver(col, r, g, b, cov);
    }

    // Glowing forge spark hovering above the anvil deck (warm amber -> orange)
    const dSpark = sdSpark(px, py, 512, 336, 128);
    if (dSpark < 3) {
      const cov = 1 - smoothstep(-1.5, 1.5, dSpark);
      const t = clamp((py - 210) / 252, 0, 1);
      const r = lerp(254, 249, t);
      const g = lerp(240, 115, t);
      const b = lerp(138, 22, t);
      col = blendOver(col, r, g, b, cov);
    }

    // Secondary mini spark to top-right
    const dMini = sdSpark(px, py, 668, 282, 42);
    if (dMini < 2) {
      const cov = 1 - smoothstep(-1.2, 1.2, dMini);
      col = blendOver(col, 251, 191, 36, cov);
    }

    return col;
  });
}

// ---------------------------------------------------------------- 2. macOS Template Tray Icons (44x44)
function makeTemplateTrayIcon(variant) {
  const size = 44;
  return render(size, size, 4, (px, py) => {
    let alpha = 0;

    // Outer frame (rounded square at x=5..39, y=5..39, stroke=3.2)
    const dOuter = sdRoundedBox(px, py, 22, 22, 17, 17, 7.5);
    let dFrame = Math.abs(dOuter + 1.6) - 1.6;

    // Dashed frame when starting
    if (variant === "starting") {
      const angle = Math.atan2(py - 22, px - 22);
      const dash = Math.sin(angle * 8);
      if (dash < -0.15) {
        dFrame = 10;
      }
    }

    // Cut out top-right corner when showing a badge dot (active / attention)
    const hasBadge = variant === "active" || variant === "attention";
    const dCut = sdCircle(px, py, 35.5, 8.5, 8.2);
    if (hasBadge && dCut < 0) {
      dFrame = 10;
    }

    alpha = Math.max(alpha, 1 - smoothstep(-0.7, 0.7, dFrame));

    // Inner forge anvil + spark mark (pure black monochrome template)
    const nx = (px - 22) / 13.5;
    const ny = (py - 26) / 13.5;
    const dAnvil = sdAnvil(nx, ny);
    alpha = Math.max(alpha, 1 - smoothstep(-0.06, 0.06, dAnvil));

    const dSpark = sdSpark(px, py, 22, 14.5, 5.8);
    alpha = Math.max(alpha, 1 - smoothstep(-0.6, 0.6, dSpark));

    // Top-right badge dot
    if (variant === "active") {
      const dDot = sdCircle(px, py, 35.5, 8.5, 5.2);
      alpha = Math.max(alpha, 1 - smoothstep(-0.6, 0.6, dDot));
    } else if (variant === "attention") {
      // Ringed badge to distinguish attention from active in monochrome
      const dRing = Math.abs(sdCircle(px, py, 35.5, 8.5, 4.8)) - 1.5;
      const dCenter = sdCircle(px, py, 35.5, 8.5, 1.5);
      alpha = Math.max(alpha, 1 - smoothstep(-0.5, 0.5, Math.min(dRing, dCenter)));
    }

    return [0, 0, 0, clamp(alpha, 0, 1)];
  });
}

// ---------------------------------------------------------------- 3. Color Tray Icons (64x64, Linux/Windows)
function makeColorTrayIcon(dotColor) {
  const size = 64;
  return render(size, size, 3, (px, py) => {
    let col = [0, 0, 0, 0];

    const dBg = sdRoundedBox(px, py, 32, 32, 29, 29, 13);
    if (dBg < 1.5) {
      const cov = 1 - smoothstep(-0.8, 0.8, dBg);
      const t = clamp(py / 64, 0, 1);
      col = blendOver(col, lerp(30, 11, t), lerp(41, 17, t), lerp(64, 32, t), cov);
    }

    const nx = (px - 32) / 21;
    const ny = (py - 37.5) / 21;
    const dAnvil = sdAnvil(nx, ny);
    if (dAnvil < 0.08) {
      const cov = 1 - smoothstep(-0.04, 0.04, dAnvil);
      col = blendOver(col, 241, 245, 249, cov);
    }

    const dSpark = sdSpark(px, py, 32, 20, 9.5);
    if (dSpark < 1.5) {
      const cov = 1 - smoothstep(-0.7, 0.7, dSpark);
      col = blendOver(col, 251, 146, 60, cov);
    }

    if (dotColor) {
      const dBorder = sdCircle(px, py, 51, 13, 10.5);
      if (dBorder < 1.2) {
        const cov = 1 - smoothstep(-0.6, 0.6, dBorder);
        col = blendOver(col, 11, 17, 32, cov);
      }
      const dDot = sdCircle(px, py, 51, 13, 7.6);
      if (dDot < 1.2) {
        const cov = 1 - smoothstep(-0.6, 0.6, dDot);
        col = blendOver(col, dotColor[0], dotColor[1], dotColor[2], cov);
      }
    }

    return col;
  });
}

// ---------------------------------------------------------------- Write PNGs
const outputs = [
  ["source.png", makeAppIcon()],
  ["tray.png", makeTemplateTrayIcon("idle")],
  ["tray-active.png", makeTemplateTrayIcon("active")],
  ["tray-starting.png", makeTemplateTrayIcon("starting")],
  ["tray-attention.png", makeTemplateTrayIcon("attention")],
  ["tray-color.png", makeColorTrayIcon(null)],
  ["tray-color-active.png", makeColorTrayIcon([34, 197, 94])],
  ["tray-color-starting.png", makeColorTrayIcon([245, 158, 11])],
  ["tray-color-attention.png", makeColorTrayIcon([239, 68, 68])],
];

for (const [name, data] of outputs) {
  writeFileSync(join(outDir, name), data);
}
console.log(`Generated ${outputs.length} base icons in ${outDir}`);

// ---------------------------------------------------------------- Run `tauri icon`
if (!process.argv.includes("--no-tauri-icon")) {
  const binDir = join(appDir, "node_modules", ".bin");
  const tauriBin = join(binDir, process.platform === "win32" ? "tauri.cmd" : "tauri");
  if (!existsSync(tauriBin)) {
    throw new Error(
      `Local @tauri-apps/cli not found at ${tauriBin}. Run \`npm install\` in app/ first.`,
    );
  }
  const pathKey = Object.keys(process.env).find((k) => k.toUpperCase() === "PATH") ?? "PATH";
  const env = {
    ...process.env,
    [pathKey]: [binDir, process.env[pathKey]].filter(Boolean).join(delimiter),
  };
  const res = spawnSync("tauri", ["icon", join(outDir, "source.png"), "-o", outDir], {
    cwd: appDir,
    stdio: "inherit",
    env,
    shell: process.platform === "win32",
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`tauri icon failed (exit ${res.status})`);
  }
  // Keep desktop icons only (macOS, Linux, Windows); prune mobile/Appx outputs.
  for (const name of readdirSync(outDir)) {
    if (
      name === "android" ||
      name === "ios" ||
      /^Square\d+x\d+Logo\.png$/.test(name) ||
      name === "StoreLogo.png"
    ) {
      rmSync(join(outDir, name), { recursive: true, force: true });
    }
  }
  console.log(`Generated full Tauri icon bundle in ${outDir}`);
}
