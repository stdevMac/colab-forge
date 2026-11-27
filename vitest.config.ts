import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    // Recipes import the public API by its published name; tests run against source.
    alias: [
      {
        find: /^colab-forge\/recipe$/,
        replacement: fileURLToPath(new URL("./src/core/recipe-api.ts", import.meta.url)),
      },
    ],
  },
  test: {
    environment: "node",
    globals: false,
    include: ["tests/**/*.test.ts"],
    testTimeout: 20_000,
    hookTimeout: 30_000,
  },
});
