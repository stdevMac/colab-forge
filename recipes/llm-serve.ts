// recipes/llm-serve.ts
//
// Built-in service recipe for OpenAI-compatible vLLM serving on G4 / A100 / L4
// Colab GPUs with a companion remote fail-safe idle watchdog process.

import { DEFAULT_REMOTE_PORT, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
  shellQuote,
} from "./shared/remote-watchdog.js";

export const LlmServeParamsSchema = z.object({
  model: z.string().min(1).default("Qwen/Qwen2.5-7B-Instruct"),
  maxModelLen: z.number().int().positive().default(8192),
  gpuMemoryUtilization: z.number().min(0.1).max(0.99).default(0.9),
  hfToken: z.string().min(1).optional(),
  extraArgs: z.array(z.string()).default([]),
});

export type LlmServeParams = z.infer<typeof LlmServeParamsSchema>;

function buildCompanionWatchdogPython(idleTimeoutSec: number): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import os
import signal
import sys
import time

${watchdogCode}

def _terminate_target(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        return
    time.sleep(2)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass

def main() -> None:
    if len(sys.argv) < 2:
        return
    target_pid = int(sys.argv[1])
    start_watchdog_thread(
        on_timeout=lambda: _terminate_target(target_pid),
        extra_activity_files=[${JSON.stringify(REMOTE_WORKER_LOG_FILE)}],
    )
    while True:
        try:
            os.kill(target_pid, 0)
        except ProcessLookupError:
            os._exit(0)
        except OSError:
            pass
        time.sleep(5)

if __name__ == "__main__":
    main()
`;
}

export const llmServeRecipe = defineRecipe({
  spec: {
    id: "llm-serve",
    name: "OpenAI-Compatible LLM Server (vLLM)",
    description:
      "Launches an OpenAI-compatible vLLM inference server bound to 127.0.0.1 with a companion remote idle watchdog.",
    kind: "service",
    capability: "llm",
    gpuPreferences: ["G4", "A100", "L4"],
    minVramGb: 20,
    packages: ["vllm", "hf_transfer"],
    remotePort: DEFAULT_REMOTE_PORT,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 90,
    endpoints: ["/v1/chat/completions", "/v1/models"],
    paramsSchema: LlmServeParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "vllm", importName: "vllm" },
      { spec: "hf_transfer", importName: "hf_transfer" },
    ]);

    return [buildColabPreamble(env), installSnippet].filter(Boolean).join("\n");
  },

  buildRunScript(params, ctx): string {
    const port = assertSafeRemotePort(ctx.remotePort);

    const env: Record<string, string> = {
      ...(ctx.env ?? {}),
      PYTHONUNBUFFERED: "1",
    };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const vllmArgs = [
      "vllm",
      "serve",
      shellQuote(params.model),
      "--host",
      "127.0.0.1",
      "--port",
      String(port),
      "--max-model-len",
      String(params.maxModelLen),
      "--gpu-memory-utilization",
      String(params.gpuMemoryUtilization),
      ...params.extraArgs.map(shellQuote),
    ].join(" ");

    const watchdogPy = buildCompanionWatchdogPython(ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "vllm serve" 2>/dev/null || true',
      'pkill -f "/tmp/colab_forge_vllm_watchdog.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_VLLM_WD_EOF__' > /tmp/colab_forge_vllm_watchdog.py",
      watchdogPy,
      "__COLAB_FORGE_VLLM_WD_EOF__",
      `nohup ${vllmArgs} > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      'nohup python3 -u /tmp/colab_forge_vllm_watchdog.py "$WORKER_PID" > /tmp/colab_forge_watchdog.log 2>&1 < /dev/null &',
      `echo "colab-forge llm-serve worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
