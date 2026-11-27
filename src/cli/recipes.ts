import { parseArgs } from "node:util";
import { createDefaultRecipeRegistry } from "../core/recipes/registry.js";

const RECIPES_HELP = `Usage: colab-forge recipes [--json]

Lists all built-in and user YAML recipes (~/.config/colab-forge/recipes/) with
workload kind, capability, GPU fallback chain, and estimated CU/hr range.
`;

function pad(text: string, width: number): string {
  return text.length >= width ? `${text} ` : text.padEnd(width, " ");
}

export async function runRecipesCommand(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      json: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
    strict: true,
    allowPositionals: false,
  });

  if (values.help) {
    console.log(RECIPES_HELP);
    return 0;
  }

  const registry = await createDefaultRecipeRegistry();
  const recipes = registry.listSerialized();

  if (values.json) {
    console.log(JSON.stringify({ recipes }, null, 2));
    return 0;
  }

  if (recipes.length === 0) {
    console.log("No recipes registered.");
    return 0;
  }

  console.log(
    `${pad("ID", 18)}${pad("KIND", 10)}${pad("CAPABILITY", 12)}${pad("GPU CHAIN", 22)}${pad("EST. CU/HR", 16)}DESCRIPTION`,
  );
  console.log("-".repeat(104));

  for (const r of recipes) {
    const cuRange =
      r.estCuPerHrRange.min === r.estCuPerHrRange.max
        ? `${r.estCuPerHrRange.min.toFixed(2)}`
        : `${r.estCuPerHrRange.min.toFixed(2)}-${r.estCuPerHrRange.max.toFixed(2)}`;
    console.log(
      `${pad(r.id, 18)}${pad(r.kind, 10)}${pad(r.capability, 12)}${pad(r.gpuPreferences.join(" > "), 22)}${pad(cuRange, 16)}${r.description}`,
    );
  }

  return 0;
}
