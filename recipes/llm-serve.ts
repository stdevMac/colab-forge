// recipes/llm-serve.ts
//
// Built-in service recipe for OpenAI-compatible LLM serving on G4 / A100 / L4 / T4
// Colab GPUs: launches vLLM OpenAI API server when available, and automatically
// falls back to a built-in FastAPI + transformers OpenAI-compatible server
// (non-streaming + SSE streaming) when vLLM is unavailable on Python 3.13 / CUDA 13.0.

import { DEFAULT_REMOTE_PORT, type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
  shellQuote,
} from "./shared/remote-watchdog.js";

export interface CuratedLlmModel {
  id: string;
  label: string;
  category: "standard" | "abliterated";
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_LLM_MODELS: readonly CuratedLlmModel[] = [
  {
    id: "LiquidAI/LFM2.5-1.2B-Instruct",
    label: "Liquid AI LFM2.5 1.2B Instruct",
    category: "standard",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Ultra-fast Liquid AI hybrid conv+attention 1.2B instruct model (ungated).",
  },
  {
    id: "LiquidAI/LFM2.5-2.6B",
    label: "Liquid AI LFM2.5 2.6B",
    category: "standard",
    minVramGb: 6,
    recommendedGpu: "T4",
    note: "Liquid AI LFM2.5 2.6B hybrid architecture model for T4/L4 GPUs (ungated).",
  },
  {
    id: "LiquidAI/LFM2.5-24B-A2B",
    label: "Liquid AI LFM2.5 24B-A2B MoE",
    category: "standard",
    minVramGb: 48,
    recommendedGpu: "A100",
    note: "Liquid AI 24B MoE (2B active params; 48 GB bf16 / 24 GB quantized, ungated).",
  },
  {
    id: "thinkingmachines/Inkling-2-Mini",
    label: "Thinking Machines Inkling 2 Mini",
    category: "standard",
    minVramGb: 32,
    recommendedGpu: "A100",
    note: "Thinking Machines 26.4B (3.4B active) multimodal looped MoE in NVFP4/MXFP8 (ungated).",
  },
  {
    id: "Qwen/Qwen3-4B",
    label: "Qwen 3 4B",
    category: "standard",
    minVramGb: 10,
    recommendedGpu: "T4",
    note: "Strong compact Qwen3 4B model with thinking/non-thinking modes for T4/L4 (ungated).",
  },
  {
    id: "Qwen/Qwen3-8B",
    label: "Qwen 3 8B",
    category: "standard",
    minVramGb: 18,
    recommendedGpu: "L4",
    note: "High-capability Qwen3 8B model with native reasoning support for L4/A100 (ungated).",
  },
  {
    id: "Qwen/Qwen2.5-7B-Instruct",
    label: "Qwen 2.5 7B Instruct",
    category: "standard",
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Balanced general-purpose 7B instruction model (default, ungated).",
  },
  {
    id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    label: "DeepSeek-R1 Distill Qwen 7B",
    category: "standard",
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Chain-of-thought reasoning 7B distilled from DeepSeek-R1 for L4/A100 (ungated).",
  },
  {
    id: "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
    label: "Qwen 3 8B Abliterated v2",
    category: "abliterated",
    minVramGb: 18,
    recommendedGpu: "L4",
    note: "Verified ungated uncensored Qwen3 8B v2 model with native thinking support.",
  },
  {
    id: "huihui-ai/Huihui-Qwen3.5-4B-abliterated",
    label: "Qwen 3.5 4B Abliterated",
    category: "abliterated",
    minVramGb: 10,
    recommendedGpu: "T4",
    note: "Verified ungated uncensored Qwen3.5 4B model for T4/L4 GPUs.",
  },
  {
    id: "PhillyLabs/LFM2.5-2.6B-UNCENSORED-ABLITERATED-PHILADELPHIA-CLASS",
    label: "LFM2.5 2.6B Abliterated",
    category: "abliterated",
    minVramGb: 6,
    recommendedGpu: "T4",
    note: "Verified ungated abliterated Liquid AI LFM2.5 2.6B model for T4/L4.",
  },
  {
    id: "mlabonne/gemma-3-4b-it-abliterated",
    label: "Gemma 3 4B IT Abliterated",
    category: "abliterated",
    minVramGb: 10,
    recommendedGpu: "T4",
    note: "Verified ungated abliterated Gemma 3 4B instruct model for T4/L4.",
  },
  {
    id: "OehmJoa/Llama-3.2-3B-Instruct-abliterated",
    label: "Llama 3.2 3B Abliterated",
    category: "abliterated",
    minVramGb: 8,
    recommendedGpu: "T4",
    note: "Verified ungated uncensored Llama 3.2 3B instruct model for T4/L4.",
  },
  {
    id: "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3",
    label: "Qwen 2.5 0.5B Abliterated v3",
    category: "abliterated",
    minVramGb: 2,
    recommendedGpu: "T4",
    note: "Ultra-fast ungated 0.5B abliterated edge/test model for CPU/T4.",
  },
];

const BLOCKED_VLLM_FLAGS: readonly string[] = [
  "--host",
  "--port",
  "--model",
  "--trust-remote-code",
  "--worker-cls",
  "--hf-overrides",
  "--chat-template",
  "--served-model-name",
  "--api-key",
  "--ssl-",
  "--middleware",
  "--tokenizer",
  "--hf-config-path",
];

const BLOCKED_VLLM_FLAG_SET = new Set(BLOCKED_VLLM_FLAGS);

export function findBlockedVllmArg(extraArgs: readonly string[]): string | null {
  for (const rawArg of extraArgs) {
    if (typeof rawArg !== "string" || /[\0\r\n]/.test(rawArg)) {
      return rawArg;
    }
    const trimmed = rawArg.trim();
    const normalizedFlag = (trimmed.split("=", 1)[0] ?? "").toLowerCase().replace(/_/g, "-");
    if (!normalizedFlag.startsWith("--")) {
      continue;
    }
    if (BLOCKED_VLLM_FLAG_SET.has(normalizedFlag) || normalizedFlag.startsWith("--ssl-")) {
      return rawArg;
    }
    if (
      normalizedFlag.length >= 4 &&
      BLOCKED_VLLM_FLAGS.some((blocked) => blocked.startsWith(normalizedFlag))
    ) {
      return rawArg;
    }
  }
  return null;
}

export function assertSafeVllmExtraArgs(extraArgs: readonly string[]): void {
  const blocked = findBlockedVllmArg(extraArgs);
  if (blocked !== null) {
    throw new Error(
      `Disallowed vLLM extraArg "${blocked}". Flags (or prefix abbreviations) controlling host/port, model, trust-remote-code, worker-cls, hf-overrides, hf-config-path, chat-template, served-model-name, api-key, middleware, tokenizer, or ssl-* are blocked (use explicit recipe parameters instead).`,
    );
  }
}

export const LlmServeParamsSchema = z.object({
  model: z.string().min(1).default("Qwen/Qwen2.5-7B-Instruct"),
  maxModelLen: z.number().int().positive().default(8192),
  gpuMemoryUtilization: z.number().min(0.1).max(0.99).default(0.9),
  trustRemoteCode: z.boolean().default(false),
  hfToken: z.string().min(1).optional(),
  extraArgs: z
    .array(z.string())
    .default([])
    .superRefine((args, ctx) => {
      const blocked = findBlockedVllmArg(args);
      if (blocked !== null) {
        ctx.addIssue({
          code: "custom",
          message: `Disallowed vLLM extraArg "${blocked}"`,
        });
      }
    }),
});

export type LlmServeParams = z.infer<typeof LlmServeParamsSchema>;

function buildCompanionWatchdogPython(idleTimeoutSec: number): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import os
import sys
import time

${watchdogCode}

def main() -> None:
    if len(sys.argv) < 2:
        return
    # Detach watchdog into its own process group so _terminate_target() can
    # safely signal the worker's entire process group without killing itself.
    try:
        os.setpgrp()
    except OSError:
        pass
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

  return `import asyncio
import inspect
import json
import os
import re
import threading
import time
import uuid
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
MAX_MODEL_LEN = ${params.maxModelLen}
TRUST_REMOTE_CODE = ${params.trustRemoteCode ? "True" : "False"}
REMOTE_PORT = ${port}

app = FastAPI(title="colab-forge llm-serve transformers fallback")
_tokenizer: Any = None
_model: Any = None
_gen_lock = threading.Lock()
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _is_cuda_oom(exc: BaseException) -> bool:
    if torch.cuda.is_available() and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event):
        self._cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self._cancel_event.is_set()


def _from_pretrained_with_dtype(model_cls, model_id: str, dtype, base_kwargs: dict[str, Any]):
    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(model_cls.from_pretrained).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"
    try:
        return model_cls.from_pretrained(model_id, **{**base_kwargs, primary_key: dtype})
    except TypeError:
        return model_cls.from_pretrained(model_id, **{**base_kwargs, alt_key: dtype})


def _load_model():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype: Any = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    tok_kwargs: dict[str, Any] = {"trust_remote_code": TRUST_REMOTE_CODE}
    if hf_token:
        tok_kwargs["token"] = hf_token

    try:
        cfg = AutoConfig.from_pretrained(MODEL_ID, **tok_kwargs)
        if getattr(cfg, "quantization_config", None) is not None:
            dtype = "auto"
    except Exception:
        pass

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)
    except Exception:
        processor = AutoProcessor.from_pretrained(MODEL_ID, **tok_kwargs)
        tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": TRUST_REMOTE_CODE,
        "device_map": "auto" if has_cuda else None,
    }
    if hf_token:
        model_kwargs["token"] = hf_token

    try:
        model = _from_pretrained_with_dtype(AutoModelForCausalLM, MODEL_ID, dtype, model_kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        model = _from_pretrained_with_dtype(
            AutoModelForImageTextToText, MODEL_ID, dtype, model_kwargs
        )

    model.eval()
    _tokenizer = tokenizer
    _model = model
    touch_heartbeat()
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
    enable_thinking: Optional[bool] = None
    strip_thinking: bool = False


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


def _format_prompt(
    tokenizer,
    messages: list[ChatMessage],
    enable_thinking: Optional[bool] = None,
) -> str:
    normalized = [
        {"role": m.role, "content": _normalize_content(m.content)} for m in messages
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        tmpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if enable_thinking is not None:
            tmpl_kwargs["enable_thinking"] = enable_thinking
        try:
            return tokenizer.apply_chat_template(normalized, **tmpl_kwargs)
        except TypeError:
            tmpl_kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(normalized, **tmpl_kwargs)
    lines = [f"{m['role']}: {m['content']}" for m in normalized]
    lines.append("assistant:")
    return "\\n".join(lines)


def _extract_thinking(text: str, strip_thinking: bool) -> tuple[str, Optional[str]]:
    matches = _THINK_BLOCK_RE.findall(text)
    if not matches:
        return text, None
    reasoning = "\\n".join(m.strip() for m in matches if m.strip()) or None
    if strip_thinking:
        cleaned = _THINK_BLOCK_RE.sub("", text).strip()
        return cleaned, reasoning
    return text, reasoning


@app.on_event("startup")
def _on_startup() -> None:
    _load_model()
    touch_heartbeat()
    start_watchdog_thread()


@app.post("/_watchdog/touch")
def watchdog_touch():
    touch_heartbeat()
    return {"ok": True}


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
async def chat_completions(req: ChatCompletionRequest, request: Request):
    touch_activity()
    tokenizer, model = _load_model()
    prompt = _format_prompt(tokenizer, req.messages, enable_thinking=req.enable_thinking)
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
        cancel_event = threading.Event()
        gen_error: list[BaseException] = []
        gen_kwargs["streamer"] = streamer
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [_CancelStoppingCriteria(cancel_event)]
        )

        def _run_generate() -> None:
            completed = False
            try:
                with busy_heartbeat(), _gen_lock, torch.inference_mode():
                    model.generate(**gen_kwargs)
                completed = True
            except Exception as exc:
                gen_error.append(exc)
                if _is_cuda_oom(exc):
                    _clear_cuda_cache()
            finally:
                if not completed:
                    try:
                        streamer.end()
                    except Exception:
                        pass

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        _SENTINEL = object()
        streamer_iter = iter(streamer)

        async def _event_stream():
            in_think = False
            pending = ""
            try:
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

                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break

                    piece = await asyncio.to_thread(next, streamer_iter, _SENTINEL)
                    if piece is _SENTINEL:
                        break
                    if not piece:
                        continue

                    touch_activity()
                    if not req.strip_thinking:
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
                        continue

                    pending += piece
                    while pending:
                        if not in_think:
                            open_idx = pending.find("<think>")
                            if open_idx == -1:
                                safe_len = max(0, len(pending) - 6)
                                emit = pending[:safe_len]
                                pending = pending[safe_len:]
                                if emit:
                                    chunk = {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [
                                            {"index": 0, "delta": {"content": emit}, "finish_reason": None}
                                        ],
                                    }
                                    yield f"data: {json.dumps(chunk)}\\n\\n"
                                break
                            before = pending[:open_idx]
                            if before:
                                chunk = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {"index": 0, "delta": {"content": before}, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(chunk)}\\n\\n"
                            pending = pending[open_idx + len("<think>"):]
                            in_think = True
                        else:
                            close_idx = pending.find("</think>")
                            if close_idx == -1:
                                safe_len = max(0, len(pending) - 7)
                                emit = pending[:safe_len]
                                pending = pending[safe_len:]
                                if emit:
                                    chunk = {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [
                                            {"index": 0, "delta": {"reasoning_content": emit}, "finish_reason": None}
                                        ],
                                    }
                                    yield f"data: {json.dumps(chunk)}\\n\\n"
                                break
                            thought = pending[:close_idx]
                            if thought:
                                chunk = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {"index": 0, "delta": {"reasoning_content": thought}, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(chunk)}\\n\\n"
                            pending = pending[close_idx + len("</think>"):]
                            in_think = False

                if req.strip_thinking and pending and not cancel_event.is_set():
                    field_key = "reasoning_content" if in_think else "content"
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {"index": 0, "delta": {field_key: pending}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\\n\\n"

                if gen_error:
                    err = gen_error[0]
                    err_payload = {
                        "error": {
                            "message": f"Generation failed: {err}",
                            "type": "cuda_oom" if _is_cuda_oom(err) else "server_error",
                        }
                    }
                    yield f"data: {json.dumps(err_payload)}\\n\\n"
                    yield "data: [DONE]\\n\\n"
                    return

                if not cancel_event.is_set():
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
            finally:
                cancel_event.set()

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    def _run_sync_generate():
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            return model.generate(**gen_kwargs)

    try:
        output_ids = await asyncio.to_thread(_run_sync_generate)
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(status_code=503, detail=f"GPU out of memory during generation: {err}") from err
        raise HTTPException(status_code=500, detail=f"Generation failed: {err}") from err

    new_tokens = output_ids[0][prompt_tokens:]
    completion_tokens = int(new_tokens.shape[-1])
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    content_text, reasoning_text = _extract_thinking(raw_text, req.strip_thinking)
    message_obj: dict[str, Any] = {"role": "assistant", "content": content_text}
    if reasoning_text is not None:
        message_obj["reasoning_content"] = reasoning_text
    touch_activity()

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": message_obj,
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
    gpuPreferences: ["G4", "A100", "L4", "T4"],
    minVramGb: 12,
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
      { spec: "accelerate", importName: "accelerate" },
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
    assertSafeVllmExtraArgs(params.extraArgs);

    const env: Record<string, string> = {
      ...(ctx.env ?? {}),
      PYTHONUNBUFFERED: "1",
    };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const vllmArgs = [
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
    ];
    if (params.trustRemoteCode) {
      vllmArgs.push("--trust-remote-code");
    }
    for (const arg of params.extraArgs) {
      vllmArgs.push(shellQuote(arg));
    }
    const vllmCmd = vllmArgs.join(" ");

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
      `  echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      '  nohup python3 -u /tmp/colab_forge_vllm_watchdog.py "$WORKER_PID" > /tmp/colab_forge_watchdog.log 2>&1 < /dev/null &',
      `  echo "colab-forge llm-serve worker started (backend=vllm, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
      "else",
      "  echo '[colab-forge] vllm unavailable; starting built-in FastAPI + transformers fallback server' >&2",
      `  nohup python3 -u /tmp/colab_forge_llm_fallback.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "  WORKER_PID=$!",
      `  echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `  echo "colab-forge llm-serve worker started (backend=transformers, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
      "fi",
    ].join("\n");
  },
});
