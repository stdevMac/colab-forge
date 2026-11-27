// recipes/vision-vlm.ts
//
// Built-in service recipe for Qwen Vision-Language Model (VLM) image analysis
// serving POST /analyze on L4/T4/A100 Colab GPUs.

import { type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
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
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_VISION_MODELS: readonly CuratedVisionModel[] = [
  {
    id: "Qwen/Qwen2.5-VL-3B-Instruct",
    label: "Qwen 2.5 VL 3B Instruct",
    category: "standard",
    minVramGb: 12,
    recommendedGpu: "T4",
    note: "Compact, accurate 3B vision-language model fitting comfortably on T4/L4 (default, ungated).",
  },
  {
    id: "Qwen/Qwen3-VL-4B-Instruct",
    label: "Qwen 3 VL 4B Instruct",
    category: "standard",
    minVramGb: 12,
    recommendedGpu: "T4",
    note: "Next-gen Qwen3-VL 4B multimodal model with strong OCR and reasoning on T4/L4 (ungated).",
  },
  {
    id: "Qwen/Qwen3-VL-8B-Instruct",
    label: "Qwen 3 VL 8B Instruct",
    category: "standard",
    minVramGb: 20,
    recommendedGpu: "L4",
    note: "High-accuracy Qwen3-VL 8B multimodal model for diagrams, OCR, and visual reasoning (ungated).",
  },
  {
    id: "LiquidAI/LFM2-VL-1.6B",
    label: "Liquid AI LFM2-VL 1.6B",
    category: "standard",
    minVramGb: 6,
    recommendedGpu: "T4",
    note: "Ultra-fast Liquid AI 1.6B hybrid vision-language model for T4/edge GPUs (ungated).",
  },
  {
    id: "LiquidAI/LFM2-VL-3B",
    label: "Liquid AI LFM2-VL 3B",
    category: "standard",
    minVramGb: 8,
    recommendedGpu: "T4",
    note: "Fast Liquid AI 3B multimodal VLM with strong visual QA on T4/L4 (ungated).",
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
    id: "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
    label: "Qwen 3 VL 8B Abliterated",
    category: "abliterated",
    minVramGb: 20,
    recommendedGpu: "L4",
    note: "Uncensored Qwen3-VL 8B multimodal instruct model for L4/A100 GPUs (ungated).",
  },
  {
    id: "huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated",
    label: "Qwen 2.5 VL 7B Abliterated",
    category: "abliterated",
    minVramGb: 18,
    recommendedGpu: "L4",
    note: "Uncensored Qwen2.5-VL 7B multimodal instruct model for L4/A100 GPUs (ungated).",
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

app = FastAPI(title="colab-forge vision-vlm worker")
register_watchdog_routes(app)

_processor: Any = None
_model: Any = None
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


def _load_model_with_class(model_cls, dtype, has_cuda: bool, hf_token: Optional[str]):
    base_kwargs: dict[str, Any] = {
        "trust_remote_code": TRUST_REMOTE_CODE,
        "device_map": "auto" if has_cuda else None,
    }
    if hf_token:
        base_kwargs["token"] = hf_token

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
    global _processor, _model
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
    dtype: Any = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    proc_kwargs: dict[str, Any] = {"trust_remote_code": TRUST_REMOTE_CODE}
    if hf_token:
        proc_kwargs["token"] = hf_token

    try:
        cfg = AutoConfig.from_pretrained(MODEL_ID, **proc_kwargs)
        if getattr(cfg, "quantization_config", None) is not None:
            dtype = "auto"
    except Exception:
        pass

    processor = AutoProcessor.from_pretrained(MODEL_ID, **proc_kwargs)

    try:
        model = _load_model_with_class(AutoModelForImageTextToText, dtype, has_cuda, hf_token)
    except (ValueError, KeyError, ImportError, AttributeError):
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = _load_model_with_class(
            Qwen2_5_VLForConditionalGeneration, dtype, has_cuda, hf_token
        )

    model.eval()
    _processor = processor
    _model = model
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
    name: "Vision-Language Model (Qwen-VL / LFM2-VL / Inkling)",
    description:
      "Serves a FastAPI vision-language worker supporting Qwen2.5-VL, Qwen3-VL, Liquid AI LFM2-VL, and Inkling-2-Mini (transformers) for multimodal image analysis on L4/T4/A100/G4 GPUs.",
    kind: "service",
    capability: "vision",
    gpuPreferences: ["L4", "T4", "A100", "G4"],
    minVramGb: 12,
    packages: ["qwen-vl-utils", "accelerate"],
    remotePort: 8096,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 50,
    endpoints: ["/api/generate/vision"],
    paramsSchema: VisionVlmParamsSchema,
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
