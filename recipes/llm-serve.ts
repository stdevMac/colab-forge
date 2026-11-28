// recipes/llm-serve.ts
//
// Built-in service recipe for OpenAI-compatible LLM serving on G4 / A100 / L4 / T4
// Colab GPUs: supports optional TensorFold native Blackwell fast path, vLLM OpenAI API
// server when available, and an upgraded FastAPI + transformers OpenAI-compatible server
// (auto 4-bit NF4 bitsandbytes quantization, SDPA, reasoning_effort, repetition-loop
// streaming watchdog, and rich /health VRAM telemetry).

import { access } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { assertSafeLocalPath } from "../src/core/path-safety.js";
import {
  DEFAULT_REMOTE_PORT,
  type GpuTier,
  PreflightValidationError,
  type RecipeUploadSpec,
  defineRecipe,
  z,
} from "../src/core/recipe-api.js";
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
  tier: "fast" | "balanced" | "flagship" | "abliterated";
  license: string;
  gated: boolean;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_LLM_MODELS: readonly CuratedLlmModel[] = [
  {
    id: "Qwen/Qwen2.5-7B-Instruct",
    label: "Qwen 2.5 7B Instruct (Default)",
    category: "standard",
    tier: "balanced",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Live-verified balanced 7B instruction model (L4+ vLLM default, Apache-2.0).",
  },
  {
    id: "Qwen/Qwen3-4B",
    label: "Qwen 3 4B (Reasoning)",
    category: "standard",
    tier: "fast",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 10,
    recommendedGpu: "T4",
    note: "Live-verified T4/L4 all-rounder with native reasoning_effort & thinking mode (Apache-2.0).",
  },
  {
    id: "Qwen/Qwen3-8B",
    label: "Qwen 3 8B (T4 Auto-NF4 / L4)",
    category: "standard",
    tier: "balanced",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 10,
    recommendedGpu: "T4",
    note: "Live-verified 8B dense reasoning model (auto 4-bit NF4 on T4 / bf16 on L4, Apache-2.0).",
  },
];

const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$/;
const TENSORFOLD_LINUX_X64_URL =
  "https://github.com/ashhart/TensorFold/releases/download/v1.3.2/tensorfold-1.3.2-linux-x86_64.tar.gz";

function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 32 || code === 127) {
      return true;
    }
  }
  return false;
}

export function isSafeModelId(model: string): boolean {
  if (typeof model !== "string") return false;
  const trimmed = model.trim();
  if (!trimmed || trimmed !== model) return false;
  if (trimmed.startsWith("-") || trimmed.includes("..")) return false;
  if (hasControlChars(trimmed) || /[\s;&|`$<>()\\'"*?{}[\]!#~]/.test(trimmed)) return false;
  return MODEL_ID_RE.test(trimmed);
}

/**
 * Strict allowlist of safe vLLM inference flags (boolean flags take no value;
 * value flags take a single non-flag argument via `--flag value` or `--flag=value`).
 */
export const ALLOWED_VLLM_BOOLEAN_FLAGS: ReadonlySet<string> = new Set([
  "--enforce-eager",
  "--enable-prefix-caching",
  "--enable-auto-tool-choice",
  "--enable-chunked-prefill",
  "--enable-reasoning",
  "--disable-log-requests",
  "--disable-log-stats",
  "--disable-custom-all-reduce",
  "--enable-lora",
]);

export const ALLOWED_VLLM_VALUE_FLAGS: ReadonlySet<string> = new Set([
  "--dtype",
  "--quantization",
  "--tensor-parallel-size",
  "--pipeline-parallel-size",
  "--max-num-seqs",
  "--max-num-batched-tokens",
  "--max-model-len",
  "--gpu-memory-utilization",
  "--kv-cache-dtype",
  "--swap-space",
  "--cpu-offload-gb",
  "--block-size",
  "--seed",
  "--tool-call-parser",
  "--reasoning-parser",
  "--guided-decoding-backend",
  "--max-lora-rank",
  "--max-loras",
]);

export function findBlockedVllmArg(extraArgs: readonly string[]): string | null {
  for (let i = 0; i < extraArgs.length; i += 1) {
    const rawArg = extraArgs[i];
    if (typeof rawArg !== "string" || rawArg.length === 0 || hasControlChars(rawArg)) {
      return rawArg ?? "";
    }
    const trimmed = rawArg.trim();
    if (!trimmed || trimmed !== rawArg || !trimmed.startsWith("--")) {
      return rawArg;
    }

    const eqIdx = trimmed.indexOf("=");
    const rawFlag = eqIdx === -1 ? trimmed : trimmed.slice(0, eqIdx);
    const normalizedFlag = rawFlag.toLowerCase().replace(/_/g, "-");

    if (ALLOWED_VLLM_BOOLEAN_FLAGS.has(normalizedFlag)) {
      if (eqIdx !== -1) {
        return rawArg;
      }
      continue;
    }

    if (ALLOWED_VLLM_VALUE_FLAGS.has(normalizedFlag)) {
      if (eqIdx !== -1) {
        const inlineVal = trimmed.slice(eqIdx + 1);
        if (!inlineVal || inlineVal.startsWith("-") || hasControlChars(inlineVal)) {
          return rawArg;
        }
        continue;
      }
      const nextVal = extraArgs[i + 1];
      if (
        typeof nextVal !== "string" ||
        nextVal.trim().length === 0 ||
        nextVal.trim().startsWith("-") ||
        hasControlChars(nextVal)
      ) {
        return rawArg;
      }
      i += 1;
      continue;
    }

    return rawArg;
  }
  return null;
}

export function assertSafeVllmExtraArgs(extraArgs: readonly string[]): void {
  const blocked = findBlockedVllmArg(extraArgs);
  if (blocked !== null) {
    throw new Error(
      `Disallowed vLLM extraArg "${blocked}". Only allowlisted safe inference flags (${[
        ...ALLOWED_VLLM_BOOLEAN_FLAGS,
        ...ALLOWED_VLLM_VALUE_FLAGS,
      ].join(", ")}) are permitted.`,
    );
  }
}

export const LORA_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const resolvedLoraPaths = new WeakMap<object, string>();

export function isSafeLoraName(name: string): boolean {
  return typeof name === "string" && LORA_NAME_RE.test(name) && !name.includes("..");
}

function expandHomePath(filePath: string): string {
  const trimmed = filePath.trim();
  if (trimmed === "~") return os.homedir();
  if (trimmed.startsWith("~/")) return path.join(os.homedir(), trimmed.slice(2));
  return trimmed;
}

export function resolveEffectiveLoraName(params: { loraName?: string }): string {
  const trimmed = params.loraName?.trim();
  if (!trimmed) {
    return "lora-adapter";
  }
  if (!isSafeLoraName(trimmed)) {
    throw new PreflightValidationError(
      `Invalid LoRA adapter name "${trimmed}". Must match ${LORA_NAME_RE.source} and not contain "..".`,
    );
  }
  return trimmed;
}

export function resolveRemoteLoraDir(loraName: string): string {
  if (!isSafeLoraName(loraName)) {
    throw new PreflightValidationError(`Invalid LoRA adapter name "${loraName}".`);
  }
  return `/content/colab-forge/lora/${loraName}`;
}

export const LlmServeParamsSchema = z.object({
  model: z
    .string()
    .min(1)
    .refine(
      isSafeModelId,
      'Invalid model ID: must not start with "-", contain whitespace, control chars, "..", or shell metacharacters.',
    )
    .default("Qwen/Qwen2.5-7B-Instruct"),
  backend: z.enum(["auto", "vllm", "tensorfold", "transformers"]).default("auto"),
  maxModelLen: z.number().int().positive().default(8192),
  gpuMemoryUtilization: z.number().min(0.1).max(0.99).default(0.9),
  trustRemoteCode: z.boolean().default(false),
  hfToken: z.string().min(1).optional(),
  loraPath: z.string().min(1).optional(),
  loraName: z
    .string()
    .regex(LORA_NAME_RE, "loraName must match /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/")
    .refine((v) => !v.includes(".."), 'loraName must not contain ".."')
    .optional(),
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
import sys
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
LORA_ADAPTER_PATH = ${params.loraPath ? JSON.stringify(resolveRemoteLoraDir(resolveEffectiveLoraName(params))) : "None"}
LORA_ADAPTER_NAME = ${params.loraPath ? JSON.stringify(resolveEffectiveLoraName(params)) : "None"}

app = FastAPI(title="colab-forge llm-serve transformers fallback")
_tokenizer: Any = None
_model: Any = None
_active_quantization: str = "uninitialized"
_gen_lock = threading.Lock()
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PARAM_SIZE_RE = re.compile(r"(?:^|[^0-9a-zA-Z])(\\d+(?:\\.\\d+)?)[bB](?:$|[^0-9a-zA-Z])")
_REPETITION_MIN_NGRAM = 64
_REPETITION_REPEATS = 3
_REPETITION_WINDOW = 2048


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


def _detect_gpu_telemetry() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"gpu_name": "cpu", "vram_used_gb": 0.0, "vram_total_gb": 0.0}
    try:
        props = torch.cuda.get_device_properties(0)
        total_gb = round(float(props.total_memory) / float(1024 ** 3), 2)
        used_gb = round(float(torch.cuda.memory_allocated(0)) / float(1024 ** 3), 2)
        return {
            "gpu_name": str(getattr(props, "name", "cuda")),
            "vram_used_gb": used_gb,
            "vram_total_gb": total_gb,
        }
    except Exception:
        return {"gpu_name": "cuda", "vram_used_gb": 0.0, "vram_total_gb": 0.0}


def _estimate_bf16_gb(cfg: Any, model_id: str) -> float:
    m = _PARAM_SIZE_RE.search(model_id or "")
    if m:
        try:
            billions = float(m.group(1))
            if 0.1 <= billions <= 1000.0:
                return billions * 2.0
        except ValueError:
            pass
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        hidden = getattr(text_cfg, "hidden_size", None)
        layers = getattr(text_cfg, "num_hidden_layers", None)
        if isinstance(hidden, int) and isinstance(layers, int) and hidden > 0 and layers > 0:
            est_params = float(layers) * 12.0 * float(hidden) * float(hidden)
            return (est_params * 2.0) / float(1024 ** 3)
    return 0.0


def _detect_repetition_loop(text: str) -> bool:
    """Detect degenerate runaway repeating n-grams (>=64 chars repeated >=3x) at the tail."""
    if len(text) < _REPETITION_MIN_NGRAM * _REPETITION_REPEATS:
        return False
    tail = text[-_REPETITION_WINDOW:]
    max_period = min(len(tail) // _REPETITION_REPEATS, 512)
    for period in range(_REPETITION_MIN_NGRAM, max_period + 1):
        segment = tail[-period:]
        if not segment.strip():
            continue
        if tail.endswith(segment * _REPETITION_REPEATS):
            return True
    return False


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

    def _attempt(kw: dict[str, Any]):
        if dtype is None:
            return model_cls.from_pretrained(model_id, **kw)
        try:
            return model_cls.from_pretrained(model_id, **{**kw, primary_key: dtype})
        except TypeError:
            return model_cls.from_pretrained(model_id, **{**kw, alt_key: dtype})

    try:
        return _attempt(base_kwargs)
    except (TypeError, ValueError) as exc:
        if "attn_implementation" in base_kwargs and "attn" in str(exc).lower():
            fallback_kw = {k: v for k, v in base_kwargs.items() if k != "attn_implementation"}
            return _attempt(fallback_kw)
        raise


def _load_model():
    global _tokenizer, _model, _active_quantization
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    has_cuda = torch.cuda.is_available()
    cc_major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and cc_major >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype: Any = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)
    dtype: Any = compute_dtype
    quant_label = "bf16" if use_bf16 else ("fp16" if has_cuda else "fp32")

    tok_kwargs: dict[str, Any] = {"trust_remote_code": TRUST_REMOTE_CODE}
    if hf_token:
        tok_kwargs["token"] = hf_token

    cfg: Any = None
    is_prequantized = False
    try:
        cfg = AutoConfig.from_pretrained(MODEL_ID, **tok_kwargs)
        if getattr(cfg, "quantization_config", None) is not None:
            dtype = "auto"
            is_prequantized = True
            quant_label = "prequantized"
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
    if has_cuda and cc_major >= 8:
        model_kwargs["attn_implementation"] = "sdpa"
    if hf_token:
        model_kwargs["token"] = hf_token

    # Pre-flight VRAM check: auto-enable 4-bit NF4 bitsandbytes quantization when
    # bf16 weight estimate exceeds 75% of detected GPU VRAM (e.g. 12-14B on T4, 24-32B on L4/A100).
    vram_total_gb = _detect_gpu_telemetry()["vram_total_gb"]
    est_bf16_gb = _estimate_bf16_gb(cfg, MODEL_ID)
    if has_cuda and not is_prequantized and vram_total_gb > 0 and est_bf16_gb > 0.75 * vram_total_gb:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            dtype = None
            quant_label = "nf4-4bit"
            print(
                f"[colab-forge] Auto-enabled 4-bit NF4 quantization for {MODEL_ID} "
                f"(est {est_bf16_gb:.1f} GB bf16 > 75% of {vram_total_gb:.1f} GB VRAM)",
                file=sys.stderr,
                flush=True,
            )
        except Exception as bnb_err:
            print(
                f"[colab-forge] WARNING: 4-bit NF4 unavailable ({bnb_err}); loading in {quant_label}",
                file=sys.stderr,
                flush=True,
            )

    try:
        model = _from_pretrained_with_dtype(AutoModelForCausalLM, MODEL_ID, dtype, model_kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        model = _from_pretrained_with_dtype(
            AutoModelForImageTextToText, MODEL_ID, dtype, model_kwargs
        )

    if LORA_ADAPTER_PATH and os.path.isdir(LORA_ADAPTER_PATH):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, LORA_ADAPTER_PATH)

    model.eval()
    _tokenizer = tokenizer
    _model = model
    _active_quantization = quant_label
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
    reasoning_effort: Optional[str] = None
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


def _resolve_enable_thinking(req: ChatCompletionRequest) -> Optional[bool]:
    if req.enable_thinking is not None:
        return req.enable_thinking
    effort = (req.reasoning_effort or "").strip().lower()
    if effort == "none":
        return False
    if effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
        return True
    return None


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


register_watchdog_routes(app)


@app.get("/health")
def health():
    telemetry = _detect_gpu_telemetry()
    return {
        "status": "ok",
        "recipe": "llm-serve",
        "backend": "transformers",
        "model": MODEL_ID,
        "quantization": _active_quantization,
        "gpu_name": telemetry["gpu_name"],
        "vram_used_gb": telemetry["vram_used_gb"],
        "vram_total_gb": telemetry["vram_total_gb"],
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
    effective_thinking = _resolve_enable_thinking(req)
    separate_reasoning = bool(req.strip_thinking or req.reasoning_effort is not None)
    prompt = _format_prompt(tokenizer, req.messages, enable_thinking=effective_thinking)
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
            rolling_text = ""
            loop_aborted = False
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
                    rolling_text = (rolling_text + piece)[-_REPETITION_WINDOW:]
                    if _detect_repetition_loop(rolling_text):
                        loop_aborted = True
                        cancel_event.set()
                        break

                    if not separate_reasoning:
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

                if separate_reasoning and pending and not cancel_event.is_set():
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

                if loop_aborted or not cancel_event.is_set():
                    final_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "length" if loop_aborted else "stop",
                            }
                        ],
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
    content_text, reasoning_text = _extract_thinking(raw_text, separate_reasoning)
    message_obj: dict[str, Any] = {"role": "assistant", "content": content_text}
    reasoning_tokens = 0
    if reasoning_text is not None:
        message_obj["reasoning_content"] = reasoning_text
        try:
            reasoning_tokens = len(tokenizer.encode(reasoning_text, add_special_tokens=False))
        except Exception:
            reasoning_tokens = 0
    touch_activity()

    usage_obj: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if reasoning_tokens > 0:
        usage_obj["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}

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
        "usage": usage_obj,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const llmServeRecipe = defineRecipe({
  spec: {
    id: "llm-serve",
    name: "OpenAI-Compatible LLM Server (vLLM / TensorFold / Transformers)",
    description:
      "Launches an OpenAI-compatible LLM inference server bound to 127.0.0.1 supporting TensorFold (Blackwell G4 fast path), vLLM, and a built-in FastAPI + transformers server with auto 4-bit NF4 quantization, reasoning_effort, repetition-loop watchdog, and idle auto-stop.",
    kind: "service",
    capability: "llm",
    gpuPreferences: ["G4", "A100", "L4", "T4"],
    minVramGb: 12,
    packages: ["vllm", "hf_transfer", "bitsandbytes"],
    remotePort: DEFAULT_REMOTE_PORT,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 90,
    endpoints: ["/v1/chat/completions", "/v1/models"],
    paramsSchema: LlmServeParamsSchema,
  },

  async preflight(params): Promise<void> {
    if (params.trustRemoteCode && process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE !== "1") {
      throw new PreflightValidationError(
        "trustRemoteCode=true is disabled by default for security. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the server to explicitly opt in.",
      );
    }

    if (params.loraPath !== undefined) {
      const trimmed = params.loraPath.trim();
      if (!trimmed) {
        throw new PreflightValidationError("LoRA adapter directory path must not be blank.");
      }
      const safeDir = await assertSafeLocalPath(expandHomePath(trimmed), {
        kind: "dir",
        label: "LoRA adapter directory",
      });

      const candidates = [
        safeDir.realPath,
        path.join(safeDir.realPath, "adapter"),
        path.join(safeDir.realPath, "output", "adapter"),
      ];
      let resolvedAdapterDir: string | null = null;
      for (const candidateDir of candidates) {
        try {
          await access(path.join(candidateDir, "adapter_config.json"));
          const safeCandidate =
            candidateDir === safeDir.realPath
              ? safeDir
              : await assertSafeLocalPath(candidateDir, {
                  kind: "dir",
                  label: "LoRA adapter directory",
                });
          resolvedAdapterDir = safeCandidate.realPath;
          break;
        } catch {
          // Try next candidate layout.
        }
      }

      if (!resolvedAdapterDir) {
        throw new PreflightValidationError(
          `LoRA adapter directory "${params.loraPath}" does not contain adapter_config.json.`,
        );
      }
      resolvedLoraPaths.set(params, resolvedAdapterDir);
    }
  },

  getUploadSpecs(params, _ctx): RecipeUploadSpec[] {
    if (!params.loraPath) {
      return [];
    }
    const loraName = resolveEffectiveLoraName(params);
    const localPath = resolvedLoraPaths.get(params) ?? expandHomePath(params.loraPath);
    return [
      {
        localPath,
        remotePath: resolveRemoteLoraDir(loraName),
      },
    ];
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
      "if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"bitsandbytes\") else 1)' 2>/dev/null; then",
      "  uv pip install --system --quiet 'bitsandbytes' || echo '[colab-forge] WARNING: bitsandbytes install failed; auto 4-bit NF4 fallback disabled' >&2",
      "fi",
      "if python3 -c 'import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)' 2>/dev/null; then",
      "  if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"vllm\") else 1)' 2>/dev/null; then",
      "    uv pip install --system --quiet 'vllm' || echo '[colab-forge] WARNING: vllm install failed; will fall back to transformers FastAPI OpenAI server' >&2",
      "  fi",
      "else",
      "  echo '[colab-forge] Python 3.13+ detected; skipping vllm install to preserve PyTorch/CUDA and using transformers/tensorfold OpenAI server' >&2",
      "fi",
    ]
      .filter(Boolean)
      .join("\n");
  },

  buildRunScript(params, ctx): string {
    const port = assertSafeRemotePort(ctx.remotePort);
    assertSafeVllmExtraArgs(params.extraArgs);
    if (params.trustRemoteCode && process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE !== "1") {
      throw new PreflightValidationError(
        "trustRemoteCode=true is disabled by default for security. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the server to explicitly opt in.",
      );
    }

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
    if (params.loraPath) {
      const loraName = resolveEffectiveLoraName(params);
      const remoteLoraDir = resolveRemoteLoraDir(loraName);
      vllmArgs.push("--enable-lora", "--lora-modules", shellQuote(`${loraName}=${remoteLoraDir}`));
    }
    for (const arg of params.extraArgs) {
      vllmArgs.push(shellQuote(arg));
    }
    const vllmCmd = vllmArgs.join(" ");

    const lowerModel = params.model.toLowerCase();
    const isTensorFoldAutoModel =
      !params.loraPath &&
      (lowerModel === "thinkingmachines/inkling-2-mini" ||
        lowerModel === "openuncensored/inkling-2-mini-uncensored" ||
        lowerModel.startsWith("tensorfold/"));
    const shouldTryTensorFold =
      !params.loraPath &&
      (params.backend === "tensorfold" || (params.backend === "auto" && isTensorFoldAutoModel));

    const watchdogPy = buildCompanionWatchdogPython(ctx.idleTimeoutSec);
    const fallbackPy = buildTransformersFallbackServerPython(params, port, ctx.idleTimeoutSec);

    const lines: string[] = [
      buildColabPreamble(env),
      'pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true',
      'pkill -f "vllm serve" 2>/dev/null || true',
      'pkill -f "tensorfold-native" 2>/dev/null || true',
      'pkill -f "/tmp/colab_forge_vllm_watchdog.py" 2>/dev/null || true',
      'pkill -f "/tmp/colab_forge_llm_fallback.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_VLLM_WD_EOF__' > /tmp/colab_forge_vllm_watchdog.py",
      watchdogPy,
      "__COLAB_FORGE_VLLM_WD_EOF__",
      "cat <<'__COLAB_FORGE_LLM_FALLBACK_EOF__' > /tmp/colab_forge_llm_fallback.py",
      fallbackPy,
      "__COLAB_FORGE_LLM_FALLBACK_EOF__",
      "STARTED_BACKEND=''",
    ];

    if (shouldTryTensorFold) {
      const tfCond =
        params.backend === "tensorfold"
          ? "true"
          : `python3 -c 'import torch, sys; sys.exit(0 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12) else 1)' 2>/dev/null`;
      lines.push(
        `if ${tfCond}; then`,
        "  TF_DIR='/tmp/colab_forge_tensorfold'",
        '  TF_BIN="$TF_DIR/tensorfold-native"',
        '  if [ ! -x "$TF_BIN" ]; then',
        '    mkdir -p "$TF_DIR"',
        `    if curl -fsSL --max-time 60 ${shellQuote(TENSORFOLD_LINUX_X64_URL)} | tar -xz -C "$TF_DIR" 2>/dev/null; then`,
        '      FOUND_TF=$(find "$TF_DIR" -maxdepth 3 -type f -name "tensorfold-native" | head -n 1 || true)',
        '      if [ -n "$FOUND_TF" ]; then chmod +x "$FOUND_TF"; TF_BIN="$FOUND_TF"; fi',
        "    fi",
        "  fi",
        '  if [ -x "$TF_BIN" ]; then',
        `    nohup "$TF_BIN" --model ${shellQuote(params.model)} --host 127.0.0.1 --port ${port} --kv-cache fp8 > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
        "    WORKER_PID=$!",
        `    echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
        '    nohup python3 -u /tmp/colab_forge_vllm_watchdog.py "$WORKER_PID" > /tmp/colab_forge_watchdog.log 2>&1 < /dev/null &',
        "    STARTED_BACKEND='tensorfold'",
        `    echo "colab-forge llm-serve worker started (backend=tensorfold, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
        "  else",
        "    echo '[colab-forge] tensorfold-native unavailable; falling back cleanly' >&2",
        "  fi",
        "fi",
      );
    }

    if (params.backend !== "transformers") {
      lines.push(
        'if [ -z "$STARTED_BACKEND" ] && if python3 -c "import vllm" >/dev/null 2>&1; then true; else false; fi; then',
        `  nohup ${vllmCmd} > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
        "  WORKER_PID=$!",
        `  echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
        '  nohup python3 -u /tmp/colab_forge_vllm_watchdog.py "$WORKER_PID" > /tmp/colab_forge_watchdog.log 2>&1 < /dev/null &',
        "  STARTED_BACKEND='vllm'",
        `  echo "colab-forge llm-serve worker started (backend=vllm, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
        "fi",
      );
    }

    lines.push(
      'if [ -z "$STARTED_BACKEND" ]; then',
      "  echo '[colab-forge] starting built-in FastAPI + transformers OpenAI server' >&2",
      `  nohup python3 -u /tmp/colab_forge_llm_fallback.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "  WORKER_PID=$!",
      `  echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `  echo "colab-forge llm-serve worker started (backend=transformers, pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
      "fi",
    );

    return lines.join("\n");
  },
});
