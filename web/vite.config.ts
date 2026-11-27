import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const daemon = process.env.COLAB_FORGE_URL ?? "http://127.0.0.1:7860";

export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
    sourcemap: false,
    target: "es2022",
  },
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      "/api": { target: daemon, changeOrigin: false },
      "/v1": { target: daemon, changeOrigin: false },
      "/mcp": { target: daemon, changeOrigin: false },
    },
  },
  test: {
    environment: "happy-dom",
    include: ["test/**/*.test.{ts,tsx}"],
    testTimeout: 15000,
  },
});
