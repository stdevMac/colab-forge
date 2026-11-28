// recipes/image-flux.ts
//
// Built-in service recipe for OpenAI-compatible image generation supporting
// ungated 1024px defaults (Tongyi-MAI/Z-Image-Turbo on >=20 GB GPUs,
// Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers on T4 with SDXL-Turbo
// fallback), ungated FLUX.2-klein-4B, Qwen-Image, HiDream, and gated FLUX.1/2
// with FP8 layerwise casting, VAE tiling/slicing, and smart CPU offload.

import {
  DEFAULT_REMOTE_PORT,
  type GpuTier,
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

export const DEFAULT_Z_IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo";
export const DEFAULT_SANA_SPRINT_MODEL = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers";
export const DEFAULT_FLUX_KLEIN_MODEL = "black-forest-labs/FLUX.2-klein-4B";
export const DEFAULT_FLUX_MODEL = "black-forest-labs/FLUX.1-schnell";
export const DEFAULT_SDXL_TURBO_MODEL = "stabilityai/sdxl-turbo";

export interface CuratedImageModel {
  id: string;
  label: string;
  license: string;
  minVramGb: number;
  recommendedGpu: GpuTier;
  gated: boolean;
  defaultSteps: number;
  defaultGuidance: number;
  note: string;
}

export const CURATED_IMAGE_MODELS: readonly CuratedImageModel[] = [
  {
    id: DEFAULT_Z_IMAGE_MODEL,
    label: "Z-Image Turbo (6B, L4 Default)",
    license: "Apache-2.0",
    minVramGb: 16,
    recommendedGpu: "L4",
    gated: false,
    defaultSteps: 9,
    defaultGuidance: 0.0,
    note: "Live-verified 6B ungated photorealism + typography default on L4+ (8–9 steps, guidance 0.0).",
  },
  {
    id: DEFAULT_SANA_SPRINT_MODEL,
    label: "Sana Sprint 1.6B (1024px, 2 Steps)",
    license: "Apache-2.0",
    minVramGb: 16,
    recommendedGpu: "L4",
    gated: false,
    defaultSteps: 2,
    defaultGuidance: 4.5,
    note: "Live-verified 2-step 1024×1024 linear DiT on L4/A100 (bf16, Apache-2.0, ungated).",
  },
  {
    id: DEFAULT_SDXL_TURBO_MODEL,
    label: "SDXL-Turbo (Fast T4)",
    license: "SDXL Turbo",
    minVramGb: 8,
    recommendedGpu: "T4",
    gated: false,
    defaultSteps: 4,
    defaultGuidance: 0.0,
    note: "Live-verified instant 4-step 512×512 diffusion model for T4 GPUs (ungated).",
  },
];

export const ImageFluxParamsSchema = z.object({
  model: z.string().min(1).optional(),
  hfToken: z.string().min(1).optional(),
});

export type ImageFluxParams = z.infer<typeof ImageFluxParamsSchema>;

export function resolveImageModel(
  params: ImageFluxParams,
  ctx: Pick<RecipeBuildContext, "vramGb">,
): string {
  if (params.model && params.model !== "auto") {
    return params.model;
  }
  return ctx.vramGb >= 20 ? DEFAULT_Z_IMAGE_MODEL : DEFAULT_SDXL_TURBO_MODEL;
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
Z_IMAGE_MODEL_ID = ${JSON.stringify(DEFAULT_Z_IMAGE_MODEL)}
SANA_SPRINT_MODEL_ID = ${JSON.stringify(DEFAULT_SANA_SPRINT_MODEL)}
FALLBACK_MODEL_ID = ${JSON.stringify(DEFAULT_SDXL_TURBO_MODEL)}
REMOTE_PORT = ${port}
CONFIGURED_VRAM_GB = ${Number.isFinite(vramGb) ? vramGb : 16}

_GATED_IMAGE_MODELS = frozenset({
    "black-forest-labs/flux.1-schnell",
    "black-forest-labs/flux.1-dev",
    "black-forest-labs/flux.2-dev",
    "stabilityai/stable-diffusion-3.5-medium",
    "stabilityai/stable-diffusion-3.5-large-turbo",
    "krea/krea-2-turbo",
})

_MODEL_EST_VRAM_GB = {
    "efficient-large-model/sana_sprint_1.6b_1024px_diffusers": 10.0,
    "stabilityai/sdxl-turbo": 8.0,
    "black-forest-labs/flux.2-klein-4b": 16.0,
    "tongyi-mai/z-image-turbo": 16.0,
    "qwen/qwen-image-2.1-turbo": 16.0,
    "black-forest-labs/flux.1-schnell": 20.0,
    "black-forest-labs/flux.1-dev": 24.0,
    "hidream-ai/hidream-i1-fast": 24.0,
    "qwen/qwen-image-2512": 28.0,
    "black-forest-labs/flux.2-dev": 40.0,
}

app = FastAPI(title="colab-forge image-flux worker")
_pipeline: Any = None
_active_model_id: str = REQUESTED_MODEL_ID
_fallback_reason: Optional[str] = None
_gen_lock = threading.Lock()


def _is_gated_model(model_name: str) -> bool:
    return (model_name or "").strip().lower() in _GATED_IMAGE_MODELS


def _is_z_image(model_name: str) -> bool:
    return "z-image" in model_name.lower()


def _is_sana_sprint(model_name: str) -> bool:
    lower = model_name.lower()
    return "sana_sprint" in lower or "sana-sprint" in lower


def _is_flux2_klein(model_name: str) -> bool:
    return "flux.2-klein" in model_name.lower()


def _is_flux2_dev(model_name: str) -> bool:
    return "flux.2-dev" in model_name.lower()


def _is_qwen_image_21(model_name: str) -> bool:
    return "qwen-image-2.1" in model_name.lower()


def _is_qwen_image(model_name: str) -> bool:
    return "qwen-image" in model_name.lower()


def _is_hidream(model_name: str) -> bool:
    return "hidream" in model_name.lower()


def _is_large_dit(model_name: str) -> bool:
    est = _MODEL_EST_VRAM_GB.get(model_name.strip().lower(), 0.0)
    if est > 10.0:
        return True
    lower = model_name.lower()
    return any(k in lower for k in ("flux", "hidream", "qwen-image", "z-image"))


def _default_steps_and_guidance(model_name: str) -> tuple[int, float]:
    lower = model_name.strip().lower()
    if _is_sana_sprint(lower):
        return 2, 4.5
    if _is_flux2_klein(lower):
        return 4, 1.0
    if _is_z_image(lower):
        return 9, 0.0
    if _is_qwen_image_21(lower):
        return 8, 0.0
    if _is_qwen_image(lower):
        return 20, 4.0
    if _is_hidream(lower):
        return 16, 0.0
    if "flux.1-dev" in lower:
        return 28, 3.5
    if _is_flux2_dev(lower):
        return 28, 4.0
    return 4, 0.0


def _detect_vram_gb() -> float:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
        except Exception:
            pass
    return float(CONFIGURED_VRAM_GB)


def _detect_system_ram_gb() -> float:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return float(page_size * phys_pages) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def _requires_high_system_ram(model_name: str) -> bool:
    lower = (model_name or "").strip().lower()
    return any(k in lower for k in ("flux.2", "flux.1", "hidream", "qwen-image"))


def _from_pretrained_compat(pipeline_cls, model_name: str, dtype, token: Optional[str]):
    base_kwargs: dict[str, Any] = {}
    if token:
        base_kwargs["token"] = token

    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(pipeline_cls.from_pretrained).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"

    def _try_load(extra: dict[str, Any]):
        merged = {**base_kwargs, **extra}
        try:
            return pipeline_cls.from_pretrained(model_name, **{**merged, primary_key: dtype})
        except TypeError:
            return pipeline_cls.from_pretrained(model_name, **{**merged, alt_key: dtype})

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


def _try_import_pipeline(class_name: str):
    import diffusers

    return getattr(diffusers, class_name, None)


def _apply_dit_memory_optimizations(pipe: Any, model_name: str, vram_gb: float, has_cuda: bool, use_bf16: bool) -> Any:
    est_vram = _MODEL_EST_VRAM_GB.get(model_name.strip().lower(), 12.0 if _is_large_dit(model_name) else 8.0)

    # FP8 layerwise casting on large DiTs (>10 GB) for L4/A100 GPUs
    if has_cuda and use_bf16 and _is_large_dit(model_name) and vram_gb < 48.0:
        transformer = getattr(pipe, "transformer", None)
        if (
            transformer is not None
            and hasattr(transformer, "enable_layerwise_casting")
            and hasattr(torch, "float8_e4m3fn")
        ):
            try:
                transformer.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=torch.bfloat16,
                )
            except Exception:
                pass

    vae = getattr(pipe, "vae", None)
    if vae is not None:
        if hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling()
            except Exception:
                pass
        if hasattr(vae, "enable_slicing"):
            try:
                vae.enable_slicing()
            except Exception:
                pass

    if has_cuda:
        if (
            (_is_large_dit(model_name) and vram_gb <= max(26.0, est_vram * 1.15))
            or _is_z_image(model_name)
            or (_is_sana_sprint(model_name) and not use_bf16)
        ):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
    return pipe


def _load_single_pipeline(model_name: str, vram_gb: float, token: Optional[str]):
    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    # Sana Sprint uses bfloat16 on Ampere+ (L4/A100/G4). On non-bf16 GPUs (T4, 12.7 GB RAM),
    # load in float16 (keeping CPU RAM <10 GB) and upcast only pipe.vae to float32 to prevent NaN overflow.
    if _is_sana_sprint(model_name):
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)
    else:
        prefer_bf16 = use_bf16 and _is_large_dit(model_name)
        dtype = torch.bfloat16 if prefer_bf16 else (torch.float16 if has_cuda else torch.float32)

    preferred_classes: list[str] = []
    if _is_sana_sprint(model_name):
        preferred_classes = ["SanaSprintPipeline", "DiffusionPipeline"]
    elif _is_flux2_klein(model_name):
        preferred_classes = ["Flux2KleinPipeline", "DiffusionPipeline"]
    elif _is_flux2_dev(model_name):
        preferred_classes = ["Flux2Pipeline", "DiffusionPipeline"]
    elif _is_z_image(model_name):
        preferred_classes = ["ZImagePipeline"]
    elif _is_qwen_image_21(model_name):
        preferred_classes = ["QwenImage21Pipeline", "DiffusionPipeline"]
    elif _is_qwen_image(model_name):
        preferred_classes = ["QwenImagePipeline", "DiffusionPipeline"]
    elif _is_hidream(model_name):
        preferred_classes = ["HiDreamImagePipeline", "DiffusionPipeline"]

    pipe = None
    last_err: Optional[Exception] = None
    for cls_name in preferred_classes:
        cls = _try_import_pipeline(cls_name)
        if cls is None:
            continue
        try:
            pipe = _from_pretrained_compat(cls, model_name, dtype=dtype, token=token)
            break
        except Exception as cls_err:
            last_err = cls_err
            print(
                f"[colab-forge] {cls_name} failed for {model_name} ({cls_err}); trying fallback loader",
                file=sys.stderr,
                flush=True,
            )

    if pipe is None:
        try:
            pipe = _from_pretrained_compat(AutoPipelineForText2Image, model_name, dtype=dtype, token=token)
        except Exception:
            if last_err is not None:
                raise last_err
            raise

    if _is_sana_sprint(model_name) and has_cuda and not use_bf16:
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            try:
                vae.to(dtype=torch.float32)
            except Exception:
                pass

    return _apply_dit_memory_optimizations(pipe, model_name, vram_gb, has_cuda, use_bf16)


def _load_pipeline():
    global _pipeline, _active_model_id, _fallback_reason
    if _pipeline is not None:
        return _pipeline

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    actual_vram_gb = _detect_vram_gb()
    sys_ram_gb = _detect_system_ram_gb()
    target_model = REQUESTED_MODEL_ID

    if _requires_high_system_ram(target_model) and 0.0 < sys_ram_gb < 18.0:
        msg = (
            f"Model {target_model} requires >=20 GB RAM (L4/A100/G4); "
            f"this T4 VM only has {sys_ram_gb:.1f} GB RAM. "
            f"Select stabilityai/sdxl-turbo for T4 or retry L4."
        )
        print(f"[colab-forge] ERROR: {msg}", file=sys.stderr, flush=True)
        raise RuntimeError(msg)

    if target_model != FALLBACK_MODEL_ID:
        if _is_gated_model(target_model) and not hf_token:
            next_model = Z_IMAGE_MODEL_ID if actual_vram_gb >= 20.0 else FALLBACK_MODEL_ID
            _fallback_reason = (
                f"No HF_TOKEN set for gated model {target_model}; "
                f"auto-falling back to {next_model}"
            )
            print(f"[colab-forge] {_fallback_reason}", file=sys.stderr, flush=True)
            target_model = next_model

    try:
        pipe = _load_single_pipeline(target_model, actual_vram_gb, hf_token)
        _pipeline = pipe
        _active_model_id = target_model
        touch_heartbeat()
        return _pipeline
    except Exception as err:
        if target_model == FALLBACK_MODEL_ID:
            raise
        fallbacks: list[str] = []
        if actual_vram_gb >= 20.0 and target_model != Z_IMAGE_MODEL_ID:
            fallbacks.append(Z_IMAGE_MODEL_ID)
        if target_model != SANA_SPRINT_MODEL_ID:
            fallbacks.append(SANA_SPRINT_MODEL_ID)
        fallbacks.append(FALLBACK_MODEL_ID)

        last_err: BaseException = err
        for candidate in fallbacks:
            _fallback_reason = (
                f"Failed to load {target_model} ({last_err}); "
                f"falling back to {candidate}"
            )
            print(f"[colab-forge] WARNING: {_fallback_reason}", file=sys.stderr, flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                pipe = _load_single_pipeline(candidate, actual_vram_gb, None)
                _pipeline = pipe
                _active_model_id = candidate
                touch_heartbeat()
                return _pipeline
            except Exception as fb_err:
                last_err = fb_err
                target_model = candidate
        raise last_err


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
    is_sdxl_turbo = _active_model_id.strip().lower() == FALLBACK_MODEL_ID.lower()
    default_dim = 512 if is_sdxl_turbo else 1024
    snap = 32 if _is_sana_sprint(_active_model_id) else (16 if _is_z_image(_active_model_id) else 8)
    if not size or "x" not in size:
        return default_dim, default_dim
    try:
        w_str, h_str = size.lower().split("x", 1)
        w = max(256, min(2048, (int(w_str) // snap) * snap))
        h = max(256, min(2048, (int(h_str) // snap) * snap))
        return w, h
    except ValueError:
        return default_dim, default_dim


@app.on_event("startup")
def _on_startup() -> None:
    _load_pipeline()
    touch_heartbeat()
    start_watchdog_thread()


register_watchdog_routes(app)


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
    default_steps, default_guidance = _default_steps_and_guidance(_active_model_id)
    raw_steps = (
        req.num_inference_steps
        if req.num_inference_steps is not None
        else (req.steps if req.steps is not None else default_steps)
    )
    steps = max(1, min(100, int(raw_steps)))
    guidance = req.guidance_scale if req.guidance_scale is not None else default_guidance
    count = max(1, min(4, req.n))

    generator = None
    if req.seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(req.seed)

    call_kwargs: dict[str, Any] = {
        "prompt": req.prompt,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "num_images_per_prompt": count,
        "generator": generator,
    }

    try:
        sig = inspect.signature(pipe.__call__).parameters
        if "num_images_per_prompt" not in sig:
            call_kwargs.pop("num_images_per_prompt", None)
    except Exception:
        pass

    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            result = pipe(**call_kwargs)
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
    name: "Image Generation (Z-Image Turbo / Sana Sprint / FLUX.2 / Qwen-Image)",
    description:
      "Serves an OpenAI-compatible /v1/images/generations FastAPI worker on Colab supporting ungated 1024px defaults (Z-Image-Turbo on L4+, Sana Sprint on T4, SDXL-Turbo fallback), ungated FLUX.2-klein-4B, Qwen-Image, HiDream, and gated FLUX.1/2 with FP8 layerwise casting.",
    kind: "service",
    capability: "image",
    gpuPreferences: ["L4", "A100", "G4", "T4"],
    minVramGb: 15,
    packages: ["hf_transfer", "sentencepiece", "protobuf", "accelerate"],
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
      { spec: "accelerate", importName: "accelerate" },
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
