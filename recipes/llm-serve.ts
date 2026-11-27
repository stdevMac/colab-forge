// recipes/llm-serve.ts
//
// Built-in service recipe for OpenAI-compatible LLM serving on G4 / A100 / L4
// Colab GPUs: launches vLLM OpenAI API server when available, and automatically
// falls back to a built-in FastAPI + transformers OpenAI-compatible server
// (non-streaming + SSE streaming) when vLLM is unavailable on Python 3.13 / CUDA 13.0.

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

function buildTransformersFallbackServerPython(
  params: LlmServeParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import inspect
import json
import os
import threading
import time
import uuid
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
MAX_MODEL_LEN = ${params.maxModelLen}
REMOTE_PORT = ${port}

app = FastAPI(title="colab-forge llm-serve transformers fallback")
_tokenizer: Any = None
_model: Any = None
_gen_lock = threading.Lock()


def _load_model():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if hf_token:
        tok_kwargs["token"] = hf_token
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto" if has_cuda else None,
    }
    if hf_token:
        model_kwargs["token"] = hf_token

    try:
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        if "dtype" in sig:
            model_kwargs["dtype"] = dtype
        else:
            model_kwargs["torch_dtype"] = dtype
    except Exception:
        model_kwargs["torch_dtype"] = dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)
    except TypeError:
        model_kwargs.pop("dtype", None)
        model_kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)

    model.eval()
    _tokenizer = tokenizer
    _model = model
    return _tokenizer, _model


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: Optional[int] = 512
    stream: bool = False


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\\n".join(parts)
    return str(content)


def _format_prompt(tokenizer, messages: list[ChatMessage]) -> str:
    normalized = [
        {"role": m.role, "content": _normalize_content(m.content)} for m in messages
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            normalized, tokenize=False, add_generation_prompt=True
        )
    lines = [f"{m['role']}: {m['content']}" for m in normalized]
    lines.append("assistant:")
    return "\\n".join(lines)


@app.on_event("startup")
def _on_startup() -> None:
    start_watchdog_thread()
    _load_model()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "llm-serve",
        "backend": "transformers",
        "model": MODEL_ID,
        "ready": _model is not None,
    }


@app.get("/v1/models")
def list_models():
    touch_activity()
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "colab-forge",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    touch_activity()
    tokenizer, model = _load_model()
    prompt = _format_prompt(tokenizer, req.messages)
    max_new_tokens = max(1, min(4096, int(req.max_tokens or 512)))

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max(128, MAX_MODEL_LEN - max_new_tokens),
    )
    device = next(model.parameters()).device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    prompt_tokens = int(encoded["input_ids"].shape[-1])

    do_sample = req.temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = max(1e-4, float(req.temperature))
        gen_kwargs["top_p"] = max(0.01, min(1.0, float(req.top_p)))

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model_name = req.model or MODEL_ID

    if req.stream:
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs["streamer"] = streamer

        def _run_generate():
            with _gen_lock, torch.inference_mode():
                model.generate(**gen_kwargs)

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        def _event_stream():
            first_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(first_chunk)}\\n\\n"
            for piece in streamer:
                if piece:
                    touch_activity()
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\\n\\n"
            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\\n\\n"
            yield "data: [DONE]\\n\\n"
            touch_activity()

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    try:
        with _gen_lock, torch.inference_mode():
            output_ids = model.generate(**gen_kwargs)
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Generation failed: {err}") from err

    new_tokens = output_ids[0][prompt_tokens:]
    completion_tokens = int(new_tokens.shape[-1])
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    touch_activity()

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const llmServeRecipe = defineRecipe({
  spec: {
    id: "llm-serve",
    name: "OpenAI-Compatible LLM Server (vLLM / Transformers)",
    description:
      "Launches an OpenAI-compatible vLLM inference server bound to 127.0.0.1 with automatic fallback to a built-in FastAPI + transformers server (streaming & non-streaming) and idle watchdog.",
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

    const coreSnippet = buildUvInstallMissingSnippet([
      { spec: "hf_transfer", importName: "hf_transfer" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
    ]);

    return [
      buildColabPreamble(env),
      coreSnippet,
      "if python3 -c 'import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)' 2>/dev/null; then",
      "  if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"vllm\") else 1)' 2>/dev/null; then",
      "    uv pip install --system --quiet 'vllm' || echo '[colab-forge] WARNING: vllm install failed; will fall back to transformers FastAPI OpenAI server' >&2",
      "  fi",
      "else",
      "  echo '[colab-forge] Python 3.13+ detected; skipping vllm install to preserve PyTorch/CUDA and using transformers OpenAI server' >&2",
      "fi",
    ]
      .filter(Boolean)
      .join("\n");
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

    const vllmCmd = [
      "python3",
      "-m",
      "vllm.entrypoints.openai.api_server",
      "--model",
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
    const fallbackPy = buildTransformersFallbackServerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true',
      'pkill -f "vllm serve" 2>/dev/null || true',
      'pkill -f "/tmp/colab_forge_vllm_watchdog.py" 2>/dev/null || true',
      'pkill -f "/tmp/colab_forge_llm_fallback.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_VLLM_WD_EOF__' > /tmp/colab_forge_vllm_watchdog.py",
      watchdogPy,
      "__COLAB_FORGE_VLLM_WD_EOF__",
      "cat <<'__COLAB_FORGE_LLM_FALLBACK_EOF__' > /tmp/colab_forge_llm_fallback.py",
      fallbackPy,
      "__COLAB_FORGE_LLM_FALLBACK_EOF__",
      'if python3 -c "import vllm" >/dev/null 2>&1; then',
      `  nohup ${vllmCmd} > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "  WORKER_PID=$!",
      '  echo "$WORKER_PID" > /tmp/colab_forge_worker.pid',
      '  nohup python3 -u /tmp/colab_forge_vllm_watchdog.py "$WORKER_PID" > /tmp/colab_forge_watchdog.log 2>&1 < /dev/null &',
      `  echo "colab-forge llm-serve worker started (backend=vllm, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
      "else",
      "  echo '[colab-forge] vllm unavailable; starting built-in FastAPI + transformers fallback server' >&2",
      `  nohup python3 -u /tmp/colab_forge_llm_fallback.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "  WORKER_PID=$!",
      '  echo "$WORKER_PID" > /tmp/colab_forge_worker.pid',
      `  echo "colab-forge llm-serve worker started (backend=transformers, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
      "fi",
    ].join("\n");
  },
});
