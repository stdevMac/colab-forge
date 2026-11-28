// recipes/vision-vlm.ts
//
// Built-in service recipe for Vision-Language Model (VLM) image analysis supporting
// Qwen3-VL, Qwen2.5-VL, Gemma-4, SmolVLM2, Liquid AI LFM2.5-VL, and Inkling-2-Mini
// with automatic 4-bit NF4 bitsandbytes fallback on tight-VRAM GPUs.

import { type GpuTier, PreflightValidationError, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedVisionModel {
  id: string;
  label: string;
  category: "standard" | "abliterated";
  license: string;
  gated: boolean;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_VISION_MODELS: readonly CuratedVisionModel[] = [
  {
    id: "Qwen/Qwen2.5-VL-3B-Instruct",
    label: "Qwen 2.5 VL 3B Instruct (Default)",
    category: "standard",
    license: "Qwen",
    gated: false,
    minVramGb: 8,
    recommendedGpu: "T4",
    note: "Live-verified 3.75B OCR & UI analysis model fitting comfortably on T4/L4 (ungated).",
  },
  {
    id: "Qwen/Qwen3-VL-4B-Instruct",
    label: "Qwen 3 VL 4B Instruct",
    category: "standard",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Live-verified Qwen3-VL 4B multimodal model for UI audits, charts, and OCR on L4+ (Apache-2.0).",
  },
];

export const VisionVlmParamsSchema = z.object({
  model: z.string().min(1).default("Qwen/Qwen2.5-VL-3B-Instruct"),
  trustRemoteCode: z.boolean().default(false),
  hfToken: z.string().min(1).optional(),
});

export type VisionVlmParams = z.infer<typeof VisionVlmParamsSchema>;

function buildVisionWorkerPython(
  params: VisionVlmParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import base64
import inspect
import io
import os
import re
import sys
import threading
import time
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
TRUST_REMOTE_CODE = ${params.trustRemoteCode ? "True" : "False"}
REMOTE_PORT = ${port}
MAX_IMAGE_EDGE = 1280
_PARAM_SIZE_RE = re.compile(r"(?:^|[^0-9a-zA-Z])(\\d+(?:\\.\\d+)?)[bB](?:$|[^0-9a-zA-Z])")

app = FastAPI(title="colab-forge vision-vlm worker")
register_watchdog_routes(app)

_processor: Any = None
_model: Any = None
_active_quantization: str = "uninitialized"
_gen_lock = threading.Lock()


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


def _detect_vram_gb() -> float:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
        except Exception:
            pass
    return 0.0


def _estimate_bf16_gb(model_id: str) -> float:
    m = _PARAM_SIZE_RE.search(model_id or "")
    if m:
        try:
            billions = float(m.group(1))
            if 0.1 <= billions <= 500.0:
                return billions * 2.0
        except ValueError:
            pass
    return 0.0


def _load_model_with_class(model_cls, dtype, base_kwargs: dict[str, Any]):
    if dtype is None:
        return model_cls.from_pretrained(MODEL_ID, **base_kwargs)

    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(model_cls.from_pretrained).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"
    try:
        return model_cls.from_pretrained(MODEL_ID, **{**base_kwargs, primary_key: dtype})
    except TypeError:
        return model_cls.from_pretrained(MODEL_ID, **{**base_kwargs, alt_key: dtype})


def _load_model():
    global _processor, _model, _active_quantization
    if _processor is not None and _model is not None:
        return _processor, _model

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    has_cuda = torch.cuda.is_available()
    use_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype: Any = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)
    dtype: Any = compute_dtype
    quant_label = "bf16" if use_bf16 else ("fp16" if has_cuda else "fp32")

    proc_kwargs: dict[str, Any] = {"trust_remote_code": TRUST_REMOTE_CODE}
    if hf_token:
        proc_kwargs["token"] = hf_token

    is_prequantized = False
    try:
        cfg = AutoConfig.from_pretrained(MODEL_ID, **proc_kwargs)
        if getattr(cfg, "quantization_config", None) is not None:
            dtype = "auto"
            is_prequantized = True
            quant_label = "prequantized"
    except Exception:
        pass

    processor = AutoProcessor.from_pretrained(MODEL_ID, **proc_kwargs)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": TRUST_REMOTE_CODE,
        "device_map": "auto" if has_cuda else None,
    }
    if hf_token:
        model_kwargs["token"] = hf_token

    # Auto 4-bit NF4 bitsandbytes quantization when VRAM is tight (unlocks 8B-12B VLMs on T4/L4).
    vram_total_gb = _detect_vram_gb()
    est_bf16_gb = _estimate_bf16_gb(MODEL_ID)
    if has_cuda and not is_prequantized and vram_total_gb > 0 and est_bf16_gb > 0.72 * vram_total_gb:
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
                f"[colab-forge] Auto-enabled 4-bit NF4 quantization for VLM {MODEL_ID} "
                f"(est {est_bf16_gb:.1f} GB bf16 vs {vram_total_gb:.1f} GB VRAM)",
                file=sys.stderr,
                flush=True,
            )
        except Exception as bnb_err:
            print(
                f"[colab-forge] WARNING: 4-bit NF4 unavailable for VLM ({bnb_err}); using {quant_label}",
                file=sys.stderr,
                flush=True,
            )

    try:
        model = _load_model_with_class(AutoModelForImageTextToText, dtype, model_kwargs)
    except (ValueError, KeyError, ImportError, AttributeError):
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = _load_model_with_class(
            Qwen2_5_VLForConditionalGeneration, dtype, model_kwargs
        )

    model.eval()
    _processor = processor
    _model = model
    _active_quantization = quant_label
    touch_heartbeat()
    return _processor, _model


def _decode_and_resize_image(raw_b64: str) -> Image.Image:
    cleaned = raw_b64.strip()
    if cleaned.lower().startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1].strip()
    try:
        img_bytes = base64.b64decode(cleaned, validate=False)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64 payload: {err}") from err

    longest = max(pil_img.width, pil_img.height)
    if longest > MAX_IMAGE_EDGE:
        scale = float(MAX_IMAGE_EDGE) / float(longest)
        new_w = max(1, int(round(pil_img.width * scale)))
        new_h = max(1, int(round(pil_img.height * scale)))
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
        pil_img = pil_img.resize((new_w, new_h), resample)
    return pil_img


class VisionAnalyzeRequest(BaseModel):
    image_base64: str
    prompt: str = "Describe this image in detail."
    max_tokens: int = 512
    temperature: float = 0.2


@app.on_event("startup")
def _on_startup() -> None:
    _load_model()
    touch_heartbeat()
    start_watchdog_thread()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "vision-vlm",
        "model": MODEL_ID,
        "quantization": _active_quantization,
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


@app.post("/analyze")
def analyze_image(req: VisionAnalyzeRequest):
    touch_activity()
    if not req.image_base64.strip():
        raise HTTPException(status_code=400, detail="image_base64 must not be empty")

    prompt = req.prompt.strip() or "Describe this image in detail."
    max_new_tokens = max(16, min(2048, int(req.max_tokens)))
    pil_img = _decode_and_resize_image(req.image_base64)

    processor, model = _load_model()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs: Any = None
    try:
        text_prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        candidate = processor(
            text=[text_prompt],
            images=[pil_img],
            padding=True,
            return_tensors="pt",
        )
        if hasattr(candidate, "keys") and "input_ids" in candidate:
            inputs = candidate
    except Exception:
        inputs = None

    if inputs is None:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    device = next(model.parameters()).device
    if hasattr(inputs, "to"):
        inputs = inputs.to(device)
    else:
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    do_sample = float(req.temperature) > 0.0
    gen_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = max(1e-4, min(2.0, float(req.temperature)))

    t0 = time.perf_counter()
    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            output_ids = model.generate(**gen_kwargs)
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during vision analysis: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Vision analysis failed: {err}") from err
    elapsed = time.perf_counter() - t0

    input_len = int(inputs["input_ids"].shape[-1])
    generated_ids = output_ids[:, input_len:]
    decoder = processor if hasattr(processor, "batch_decode") else getattr(processor, "tokenizer", processor)
    decoded = decoder.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    answer = (decoded[0] if decoded else "").strip()

    touch_activity()
    return {
        "text": answer,
        "model": MODEL_ID,
        "width": pil_img.width,
        "height": pil_img.height,
        "elapsed_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const visionVlmRecipe = defineRecipe({
  spec: {
    id: "vision-vlm",
    name: "Vision-Language Model (Qwen3-VL / Gemma-4 / SmolVLM2 / LFM2.5-VL)",
    description:
      "Serves a FastAPI vision-language worker (gateway /api/generate/vision) supporting Qwen3-VL, Qwen2.5-VL, Gemma-4, SmolVLM2, Liquid AI LFM2.5-VL, and Inkling-2-Mini with automatic 4-bit NF4 fallback on L4/T4/A100/G4 GPUs.",
    kind: "service",
    capability: "vision",
    gpuPreferences: ["L4", "T4", "A100", "G4"],
    minVramGb: 12,
    packages: ["qwen-vl-utils", "accelerate", "bitsandbytes"],
    remotePort: 8096,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 50,
    endpoints: ["/api/generate/vision"],
    paramsSchema: VisionVlmParamsSchema,
  },

  preflight(params): void {
    if (params.trustRemoteCode && process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE !== "1") {
      throw new PreflightValidationError(
        "trustRemoteCode=true is disabled by default for security. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the server to explicitly opt in.",
      );
    }
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "qwen-vl-utils", importName: "qwen_vl_utils" },
      { spec: "accelerate", importName: "accelerate" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
      { spec: "pillow", importName: "PIL" },
    ]);

    return [
      buildColabPreamble(env),
      installSnippet,
      "if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"bitsandbytes\") else 1)' 2>/dev/null; then",
      "  uv pip install --system --quiet 'bitsandbytes' || echo '[colab-forge] WARNING: bitsandbytes install failed; VLM auto 4-bit NF4 disabled' >&2",
      "fi",
    ]
      .filter(Boolean)
      .join("\n");
  },

  buildRunScript(params, ctx): string {
    const port = assertSafeRemotePort(ctx.remotePort);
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

    const workerPy = buildVisionWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_vision_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_VISION_EOF__' > /tmp/colab_forge_vision_worker.py",
      workerPy,
      "__COLAB_FORGE_VISION_EOF__",
      `nohup python3 -u /tmp/colab_forge_vision_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge vision-vlm worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
