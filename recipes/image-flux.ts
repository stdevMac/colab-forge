// recipes/image-flux.ts
//
// Built-in service recipe for OpenAI-compatible image generation
// (FLUX.1-schnell on >=20 GB VRAM GPUs, SDXL-Turbo fallback on 15 GB T4).

import {
  DEFAULT_REMOTE_PORT,
  type RecipeBuildContext,
  defineRecipe,
  z,
} from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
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
  const isFlux = modelId.toLowerCase().includes("flux");

  return `import base64
import io
import time
from typing import Optional

import torch
import uvicorn
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(modelId)}
REMOTE_PORT = ${port}
IS_FLUX = ${isFlux ? "True" : "False"}
VRAM_GB = ${Number.isFinite(vramGb) ? vramGb : 16}

app = FastAPI(title="colab-forge image-flux worker")
_pipeline = None

def _load_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if (IS_FLUX and use_bf16) else (torch.float16 if has_cuda else torch.float32)

    pipe = AutoPipelineForText2Image.from_pretrained(MODEL_ID, torch_dtype=dtype)
    if has_cuda:
        if IS_FLUX and VRAM_GB <= 26:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
    _pipeline = pipe
    return _pipeline

class ImageGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    n: int = 1
    size: Optional[str] = None
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None

def _parse_size(size: Optional[str]) -> tuple[int, int]:
    default_dim = 1024 if IS_FLUX else 512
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
    start_watchdog_thread()
    _load_pipeline()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "image-flux",
        "model": MODEL_ID,
        "ready": _pipeline is not None,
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

@app.post("/v1/images/generations")
def generate_images(req: ImageGenerationRequest):
    touch_activity()
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    pipe = _load_pipeline()
    width, height = _parse_size(req.size)
    steps = req.num_inference_steps if req.num_inference_steps is not None else (4 if IS_FLUX else 2)
    guidance = req.guidance_scale if req.guidance_scale is not None else 0.0
    count = max(1, min(4, req.n))

    generator = None
    if req.seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(req.seed)

    result = pipe(
        prompt=req.prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        num_images_per_prompt=count,
        generator=generator,
    )

    data = []
    for image in result.images:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data.append({"b64_json": base64.b64encode(buf.getvalue()).decode("ascii")})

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
      "Serves an OpenAI-compatible /v1/images/generations FastAPI worker on Colab using FLUX.1-schnell (>=20 GB VRAM) or SDXL-Turbo on 15 GB T4.",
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
      `echo "colab-forge image-flux worker started (pid=$!, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
