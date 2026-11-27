// recipes/image-flux.ts
//
// Built-in service recipe for OpenAI-compatible image generation
// (FLUX.1-schnell on >=20 GB VRAM GPUs with HF_TOKEN, automatic SDXL-Turbo
// fallback when no HF_TOKEN, VRAM < 20 GB, or gated/OOM load error).

import {
  DEFAULT_REMOTE_PORT,
  type RecipeBuildContext,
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
} from "./shared/remote-watchdog.js";

export const DEFAULT_FLUX_MODEL = "black-forest-labs/FLUX.1-schnell";
export const DEFAULT_SDXL_TURBO_MODEL = "stabilityai/sdxl-turbo";

export const ImageFluxParamsSchema = z.object({
  model: z.string().min(1).optional(),
  hfToken: z.string().min(1).optional(),
});

export type ImageFluxParams = z.infer<typeof ImageFluxParamsSchema>;

export function resolveImageModel(
  params: ImageFluxParams,
  ctx: Pick<RecipeBuildContext, "vramGb">,
): string {
  if (params.model) {
    return params.model;
  }
  return ctx.vramGb >= 20 ? DEFAULT_FLUX_MODEL : DEFAULT_SDXL_TURBO_MODEL;
}

function buildImageWorkerPython(
  modelId: string,
  port: number,
  idleTimeoutSec: number,
  vramGb: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import base64
import inspect
import io
import os
import sys
import threading
import time
from typing import Any, Optional

import torch
import uvicorn
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

${watchdogCode}

REQUESTED_MODEL_ID = ${JSON.stringify(modelId)}
FALLBACK_MODEL_ID = ${JSON.stringify(DEFAULT_SDXL_TURBO_MODEL)}
REMOTE_PORT = ${port}
CONFIGURED_VRAM_GB = ${Number.isFinite(vramGb) ? vramGb : 16}

app = FastAPI(title="colab-forge image-flux worker")
_pipeline: Any = None
_active_model_id: str = REQUESTED_MODEL_ID
_active_is_flux: bool = "flux" in REQUESTED_MODEL_ID.lower()
_fallback_reason: Optional[str] = None
_gen_lock = threading.Lock()


def _is_gated_model(model_name: str) -> bool:
    lower = model_name.lower()
    return "black-forest-labs/" in lower or "flux" in lower


def _detect_vram_gb() -> float:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
        except Exception:
            pass
    return float(CONFIGURED_VRAM_GB)


def _from_pretrained_compat(model_name: str, dtype, token: Optional[str]):
    base_kwargs: dict[str, Any] = {}
    if token:
        base_kwargs["token"] = token

    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(AutoPipelineForText2Image.from_pretrained).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"

    def _try_load(extra: dict[str, Any]):
        merged = {**base_kwargs, **extra}
        try:
            return AutoPipelineForText2Image.from_pretrained(model_name, **{**merged, primary_key: dtype})
        except TypeError:
            return AutoPipelineForText2Image.from_pretrained(model_name, **{**merged, alt_key: dtype})

    if dtype == torch.float16:
        try:
            return _try_load({"variant": "fp16"})
        except Exception as fp16_err:
            print(
                f"[colab-forge] fp16 variant unavailable for {model_name} ({fp16_err}); loading default weights",
                file=sys.stderr,
                flush=True,
            )

    return _try_load({})


def _load_single_pipeline(model_name: str, vram_gb: float, token: Optional[str]):
    has_cuda = torch.cuda.is_available()
    is_flux = "flux" in model_name.lower()
    use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if (is_flux and use_bf16) else (torch.float16 if has_cuda else torch.float32)

    pipe = _from_pretrained_compat(model_name, dtype=dtype, token=token)
    if has_cuda:
        if is_flux and vram_gb <= 26.0:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
    return pipe


def _load_pipeline():
    global _pipeline, _active_model_id, _active_is_flux, _fallback_reason
    if _pipeline is not None:
        return _pipeline

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    actual_vram_gb = _detect_vram_gb()
    target_model = REQUESTED_MODEL_ID

    if target_model != FALLBACK_MODEL_ID:
        if _is_gated_model(target_model) and not hf_token:
            _fallback_reason = (
                f"No HF_TOKEN set for gated model {target_model}; "
                f"auto-falling back to {FALLBACK_MODEL_ID}"
            )
            print(f"[colab-forge] {_fallback_reason}", file=sys.stderr, flush=True)
            target_model = FALLBACK_MODEL_ID
        elif "flux" in target_model.lower() and actual_vram_gb < 20.0:
            _fallback_reason = (
                f"Detected GPU VRAM {actual_vram_gb:.1f} GB < 20 GB for {target_model}; "
                f"auto-falling back to {FALLBACK_MODEL_ID}"
            )
            print(f"[colab-forge] {_fallback_reason}", file=sys.stderr, flush=True)
            target_model = FALLBACK_MODEL_ID

    try:
        pipe = _load_single_pipeline(target_model, actual_vram_gb, hf_token)
        _pipeline = pipe
        _active_model_id = target_model
        _active_is_flux = "flux" in target_model.lower()
        touch_heartbeat()
        return _pipeline
    except Exception as err:
        if target_model == FALLBACK_MODEL_ID:
            raise
        err_str = str(err)
        _fallback_reason = (
            f"Failed to load {target_model} ({err_str}); "
            f"falling back to {FALLBACK_MODEL_ID}"
        )
        print(f"[colab-forge] WARNING: {_fallback_reason}", file=sys.stderr, flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pipe = _load_single_pipeline(FALLBACK_MODEL_ID, actual_vram_gb, None)
        _pipeline = pipe
        _active_model_id = FALLBACK_MODEL_ID
        _active_is_flux = False
        touch_heartbeat()
        return _pipeline


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    n: int = 1
    size: Optional[str] = None
    steps: Optional[int] = None
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None


def _parse_size(size: Optional[str]) -> tuple[int, int]:
    default_dim = 1024 if _active_is_flux else 512
    if not size or "x" not in size:
        return default_dim, default_dim
    try:
        w_str, h_str = size.lower().split("x", 1)
        w = max(256, min(2048, (int(w_str) // 8) * 8))
        h = max(256, min(2048, (int(h_str) // 8) * 8))
        return w, h
    except ValueError:
        return default_dim, default_dim


@app.on_event("startup")
def _on_startup() -> None:
    _load_pipeline()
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
        "recipe": "image-flux",
        "model": _active_model_id,
        "requested_model": REQUESTED_MODEL_ID,
        "ready": _pipeline is not None,
        "fallback_reason": _fallback_reason,
    }


@app.get("/v1/models")
def list_models():
    touch_activity()
    return {
        "object": "list",
        "data": [
            {
                "id": _active_model_id,
                "object": "model",
                "owned_by": "colab-forge",
            }
        ],
    }


@app.post("/v1/images/generations")
def generate_images(req: ImageGenerationRequest):
    touch_activity()
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    pipe = _load_pipeline()
    width, height = _parse_size(req.size)
    raw_steps = (
        req.num_inference_steps
        if req.num_inference_steps is not None
        else (req.steps if req.steps is not None else 4)
    )
    steps = max(1, min(100, int(raw_steps)))
    guidance = req.guidance_scale if req.guidance_scale is not None else 0.0
    count = max(1, min(4, req.n))

    generator = None
    if req.seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(req.seed)

    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            result = pipe(
                prompt=req.prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                num_images_per_prompt=count,
                generator=generator,
            )
    except Exception as err:
        if torch.cuda.is_available() and (
            isinstance(err, torch.cuda.OutOfMemoryError)
            or "out of memory" in str(err).lower()
        ):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during image generation: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Image generation failed: {err}") from err

    data = []
    for image in result.images:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        if b64:
            data.append({"b64_json": b64})

    if not data:
        raise HTTPException(status_code=500, detail="Image pipeline produced empty output")

    touch_activity()
    return {
        "created": int(time.time()),
        "data": data,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const imageFluxRecipe = defineRecipe({
  spec: {
    id: "image-flux",
    name: "Image Generation (FLUX.1 / SDXL Turbo)",
    description:
      "Serves an OpenAI-compatible /v1/images/generations FastAPI worker on Colab using FLUX.1-schnell (>=20 GB VRAM + HF_TOKEN) with automatic SDXL-Turbo fallback.",
    kind: "service",
    capability: "image",
    gpuPreferences: ["L4", "A100", "G4", "T4"],
    minVramGb: 15,
    packages: ["hf_transfer", "sentencepiece", "protobuf"],
    remotePort: DEFAULT_REMOTE_PORT,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 65,
    endpoints: ["/v1/images/generations"],
    paramsSchema: ImageFluxParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "hf_transfer", importName: "hf_transfer" },
      { spec: "sentencepiece", importName: "sentencepiece" },
      { spec: "protobuf", importName: "google.protobuf" },
      { spec: "diffusers", importName: "diffusers" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
      { spec: "pillow", importName: "PIL" },
    ]);

    return [buildColabPreamble(env), installSnippet].filter(Boolean).join("\n");
  },

  buildRunScript(params, ctx): string {
    const port = assertSafeRemotePort(ctx.remotePort);
    const modelId = resolveImageModel(params, ctx);

    const env: Record<string, string> = {
      ...(ctx.env ?? {}),
      PYTHONUNBUFFERED: "1",
    };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const workerPy = buildImageWorkerPython(modelId, port, ctx.idleTimeoutSec, ctx.vramGb);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_image_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_IMAGE_EOF__' > /tmp/colab_forge_image_worker.py",
      workerPy,
      "__COLAB_FORGE_IMAGE_EOF__",
      `nohup python3 -u /tmp/colab_forge_image_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge image-flux worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
