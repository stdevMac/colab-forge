// recipes/video-gen.ts
//
// Built-in service recipe for Lightricks LTX-Video text-to-video generation
// serving POST /generate (H.264 MP4) on L4/A100/G4/T4 Colab GPUs.

import { type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedVideoModel {
  id: string;
  label: string;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_VIDEO_MODELS: readonly CuratedVideoModel[] = [
  {
    id: "Lightricks/LTX-Video",
    label: "LTX-Video (Default)",
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Fast real-time DiT text-to-video model with VAE tiling/slicing (default).",
  },
  {
    id: "Lightricks/LTX-Video-0.9.5",
    label: "LTX-Video 0.9.5",
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Upgraded LTX-Video 0.9.5 checkpoint with improved motion coherence.",
  },
];

export const VideoGenParamsSchema = z.object({
  model: z.string().min(1).default("Lightricks/LTX-Video"),
  defaultSteps: z.number().int().min(4).max(50).default(20),
  hfToken: z.string().min(1).optional(),
});

export type VideoGenParams = z.infer<typeof VideoGenParamsSchema>;

function buildVideoWorkerPython(
  params: VideoGenParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import inspect
import os
import tempfile
import threading
from typing import Any, Optional

import imageio
import numpy as np
import torch
import uvicorn
from diffusers import LTXPipeline
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_STEPS = ${params.defaultSteps}
REMOTE_PORT = ${port}

app = FastAPI(title="colab-forge video-gen worker")
register_watchdog_routes(app)

_pipeline: Any = None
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


def _snap_dim(value: int, low: int = 256, high: int = 768, multiple: int = 32) -> int:
    clamped = max(low, min(high, int(value)))
    snapped = int(round(clamped / float(multiple))) * multiple
    return max(low, min(high, snapped))


def _snap_ltx_frames(value: int, low: int = 9, high: int = 97) -> int:
    clamped = max(low, min(high, int(value)))
    snapped = int(round((clamped - 1) / 8.0)) * 8 + 1
    return max(low, min(high, snapped))


def _from_pretrained_with_dtype(loader, model_id: str, dtype, base_kwargs: dict[str, Any]):
    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(loader).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"
    try:
        return loader(model_id, **{**base_kwargs, primary_key: dtype})
    except TypeError:
        return loader(model_id, **{**base_kwargs, alt_key: dtype})


def _load_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    has_cuda = torch.cuda.is_available()
    use_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    load_kwargs: dict[str, Any] = {}
    if hf_token:
        load_kwargs["token"] = hf_token

    pipe = _from_pretrained_with_dtype(LTXPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs)

    if has_cuda:
        pipe.enable_model_cpu_offload()
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    try:
        pipe.vae.enable_slicing()
    except Exception:
        pass

    _pipeline = pipe
    touch_heartbeat()
    return _pipeline


class VideoGenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = "worst quality, inconsistent motion, blurry, jittery, distorted"
    width: int = 512
    height: int = 320
    num_frames: int = 25
    num_inference_steps: int = DEFAULT_STEPS
    guidance_scale: float = 3.0
    fps: int = 16
    seed: Optional[int] = None


@app.on_event("startup")
def _on_startup() -> None:
    _load_pipeline()
    touch_heartbeat()
    start_watchdog_thread()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "video-gen",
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


@app.post("/generate")
def generate_video(req: VideoGenerateRequest):
    touch_activity()
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    width = _snap_dim(req.width, 256, 768, 32)
    height = _snap_dim(req.height, 256, 768, 32)
    num_frames = _snap_ltx_frames(req.num_frames, 9, 97)
    steps = max(4, min(50, int(req.num_inference_steps)))
    fps = max(8, min(30, int(req.fps)))
    guidance_scale = max(1.0, min(15.0, float(req.guidance_scale)))

    pipe = _load_pipeline()
    generator = None
    if req.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(req.seed))

    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=req.negative_prompt,
                width=width,
                height=height,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during video generation: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Video generation failed: {err}") from err

    frames = list(result.frames[0]) if getattr(result, "frames", None) else []
    if not frames:
        raise HTTPException(status_code=500, detail="Video pipeline produced no frames")

    tmp_mp4: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_mp4 = tmp_file.name

        writer = imageio.get_writer(
            tmp_mp4,
            fps=fps,
            codec="libx264",
            quality=8,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        try:
            for frame in frames:
                if hasattr(frame, "convert"):
                    arr = np.array(frame.convert("RGB"))
                else:
                    arr = np.asarray(frame)
                    if arr.dtype != np.uint8:
                        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                writer.append_data(arr)
        finally:
            writer.close()

        with open(tmp_mp4, "rb") as fh:
            mp4_bytes = fh.read()
    finally:
        if tmp_mp4 and os.path.exists(tmp_mp4):
            try:
                os.unlink(tmp_mp4)
            except OSError:
                pass

    touch_activity()
    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={
            "X-Frames": str(len(frames)),
            "X-Fps": str(fps),
            "X-Width": str(width),
            "X-Height": str(height),
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const videoGenRecipe = defineRecipe({
  spec: {
    id: "video-gen",
    name: "LTX-Video Text-to-Video",
    description:
      "Serves a FastAPI text-to-video worker using Lightricks LTX-Video (diffusers) encoding universal H.264 MP4 output on L4/A100/G4/T4 GPUs.",
    kind: "service",
    capability: "video",
    gpuPreferences: ["L4", "A100", "G4", "T4"],
    minVramGb: 16,
    packages: ["imageio", "imageio-ffmpeg", "sentencepiece", "protobuf", "accelerate"],
    remotePort: 8095,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 90,
    endpoints: ["/api/generate/video"],
    paramsSchema: VideoGenParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "imageio", importName: "imageio" },
      { spec: "imageio-ffmpeg", importName: "imageio_ffmpeg" },
      { spec: "sentencepiece", importName: "sentencepiece" },
      { spec: "protobuf", importName: "google.protobuf" },
      { spec: "diffusers", importName: "diffusers" },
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

    const workerPy = buildVideoWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_video_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_VIDEO_EOF__' > /tmp/colab_forge_video_worker.py",
      workerPy,
      "__COLAB_FORGE_VIDEO_EOF__",
      `nohup python3 -u /tmp/colab_forge_video_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge video-gen worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
