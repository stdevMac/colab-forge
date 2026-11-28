import { parseArgs } from "node:util";
import { ColabCliProvider } from "../providers/colab-cli.js";

const DOCTOR_HELP = `Usage: colab-forge doctor [--json]

Checks your local environment for colab-forge readiness:
  - Node.js >= 22
  - google-colab-cli (\`colab\`) installation & version
  - Google Colab OAuth sign-in
  - Live Compute Unit (CU) balance & burn rate
  - Dedicated Ed25519 SSH key readiness
`;

function parseNodeMajor(version: string): number {
  const match = /^v?(\d+)/.exec(version);
  return match?.[1] ? Number.parseInt(match[1], 10) : 0;
}

export async function runDoctorCommand(argv: string[]): Promise<number> {
  let values: { json: boolean; help: boolean };
  try {
    const parsed = parseArgs({
      args: argv,
      options: {
        json: { type: "boolean", default: false },
        help: { type: "boolean", short: "h", default: false },
      },
      strict: true,
      allowPositionals: false,
    });
    values = parsed.values;
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`Invalid arguments: ${msg}`);
    return 2;
  }

  if (values.help) {
    console.log(DOCTOR_HELP);
    return 0;
  }

  const jsonOutput = values.json;
  const nodeVersion = process.version;
  const nodeOk = parseNodeMajor(nodeVersion) >= 22;

  const provider = new ColabCliProvider();
  const auth = await provider.checkAuth();

  let usage: {
    balanceCu: number;
    burnRateCuHr: number;
    activeAssignments: number;
    checkedAt: string;
  } | null = null;
  let usageError: string | null = null;

  if (auth.colabInstalled && auth.authenticated) {
    try {
      usage = await provider.getUsage();
    } catch (err: unknown) {
      usageError = err instanceof Error ? err.message : String(err);
    }
  }

  const allOk = nodeOk && auth.colabInstalled && auth.authenticated && auth.sshKeyReady;

  if (jsonOutput) {
    console.log(
      JSON.stringify(
        {
          ok: allOk,
          nodeVersion,
          nodeOk,
          platform: process.platform,
          auth,
          usage,
          usageError,
        },
        null,
        2,
      ),
    );
    return allOk ? 0 : 1;
  }

  const mark = (ok: boolean) => (ok ? "[OK]" : "[!!]");

  console.log("colab-forge doctor\n");
  console.log(`${mark(nodeOk)} Node.js:        ${nodeVersion} (requires >=22)`);
  console.log(
    `${mark(auth.colabInstalled)} colab CLI:      ${
      auth.colabInstalled ? (auth.colabVersion ?? "installed") : "not found"
    }`,
  );
  console.log(
    `${mark(auth.authenticated)} Colab OAuth:    ${
      auth.authenticated ? `signed in${auth.email ? ` (${auth.email})` : ""}` : "not authenticated"
    }`,
  );
  console.log(
    `${mark(auth.sshKeyReady)} Ed25519 key:    ${
      auth.sshKeyReady ? auth.sshKeyPath : `missing (${auth.sshKeyPath})`
    }`,
  );

  if (usage) {
    console.log(
      `[OK] Compute Units:  ${usage.balanceCu.toFixed(2)} CU remaining | ${usage.burnRateCuHr.toFixed(2)} CU/hr | ${usage.activeAssignments} active`,
    );
  } else if (usageError) {
    console.log(`[!!] Compute Units:  unable to fetch (${usageError})`);
  }

  if (auth.issues.length > 0) {
    console.log("\nIssues detected:");
    for (const issue of auth.issues) {
      console.log(`  - ${issue}`);
    }
  }

  if (!allOk) {
    console.log("\nSetup guide:");
    if (!nodeOk) {
      console.log("  1. Install Node.js 22+: https://nodejs.org/");
    }
    if (!auth.colabInstalled) {
      console.log("  1. Install google-colab-cli:");
      console.log("       uv tool install google-colab-cli");
      console.log("     (or: pipx install google-colab-cli)");
    }
    if (!auth.authenticated) {
      console.log("  2. Authenticate with your Google Colab account:");
      console.log("       colab login");
    }
    if (!auth.sshKeyReady) {
      console.log(
        "  3. An Ed25519 key will be generated automatically on first GPU launch, or ensure `ssh-keygen` is on PATH.",
      );
    }
    return 1;
  }

  console.log("\nAll checks passed. Start the local studio with: colab-forge start");
  return 0;
}
