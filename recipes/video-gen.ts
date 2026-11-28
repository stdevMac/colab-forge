// recipes/video-gen.ts
//
// Built-in service recipe for Wan2.1/Wan2.2, CogVideoX, LTX-Video/LTX-2, and
// HunyuanVideo text-to-video generation serving local gateway POST /api/generate/video
// (remote worker POST /generate, H.264 MP4) with FP8 layerwise casting, VAE tiling/slicing,
// and CPU offload on L4/A100/G4 Colab GPUs.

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
  license: string;
  gated: boolean;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_VIDEO_MODELS: readonly CuratedVideoModel[] = [
  {
    id: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    label: "Wan 2.1 T2V 1.3B (Default)",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Live-verified 1.4B DiT (WanPipeline) with smooth natural motion on L4+ (Apache-2.0).",
  },
  {
    id: "Lightricks/LTX-Video-0.9.5",
    label: "LTX-Video 0.9.5 (2B)",
    license: "LTX",
    gated: false,
    minVramGb: 16,
    recommendedGpu: "L4",
    note: "Live-verified fast 2B video DiT (LTXPipeline) on L4+ (ungated).",
  },
];

export const VideoGenParamsSchema = z.object({
  model: z.string().min(1).default("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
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
import sys
import tempfile
import threading
from typing import Any, Optional

import imageio
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_STEPS = ${params.defaultSteps}
REMOTE_PORT = ${port}


def _detect_pipeline_kind(model_id: str) -> str:
    lower = (model_id or "").lower()
    if "wan" in lower:
        return "wan"
    if "cogvideox" in lower:
        return "cogvideox"
    if "hunyuanvideo" in lower or "hunyuan-video" in lower:
        return "hunyuan"
    if "ltx-2" in lower or "ltx2" in lower:
        return "ltx2"
    return "ltx"


PIPELINE_KIND = _detect_pipeline_kind(MODEL_ID)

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


def _detect_vram_gb() -> float:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
        except Exception:
            pass
    return 0.0


def _snap_dim(value: int, low: int = 256, high: int = 832, multiple: int = 16) -> int:
    clamped = max(low, min(high, int(value)))
    snapped = int(round(clamped / float(multiple))) * multiple
    return max(low, min(high, snapped))


def _snap_mod_frames(value: int, low: int, high: int, step: int) -> int:
    clamped = max(low, min(high, int(value)))
    snapped = int(round((clamped - 1) / float(step))) * step + 1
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


def _frame_to_uint8_rgb(frame: Any) -> np.ndarray:
    if hasattr(frame, "convert"):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    if isinstance(frame, torch.Tensor):
        arr = frame.detach().cpu().numpy()
    else:
        arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if arr.size > 0 and float(np.nanmax(arr)) > 1.5:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        else:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    return arr


def _apply_video_memory_opts(pipe: Any, has_cuda: bool, use_bf16: bool) -> Any:
    vram_gb = _detect_vram_gb()
    if has_cuda and use_bf16 and 0.0 < vram_gb < 48.0:
        for attr in ("transformer", "transformer_2"):
            comp = getattr(pipe, attr, None)
            if (
                comp is not None
                and hasattr(comp, "enable_layerwise_casting")
                and hasattr(torch, "float8_e4m3fn")
            ):
                try:
                    comp.enable_layerwise_casting(
                        storage_dtype=torch.float8_e4m3fn,
                        compute_dtype=torch.bfloat16,
                    )
                except Exception:
                    pass

    if has_cuda:
        pipe.enable_model_cpu_offload()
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
    return pipe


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

    if PIPELINE_KIND == "wan":
        from diffusers import WanPipeline

        wan_kwargs = dict(load_kwargs)
        try:
            from diffusers import AutoencoderKLWan

            vae_kwargs = dict(load_kwargs)
            vae_kwargs["subfolder"] = "vae"
            wan_kwargs["vae"] = _from_pretrained_with_dtype(
                AutoencoderKLWan.from_pretrained, MODEL_ID, torch.float32, vae_kwargs
            )
        except Exception:
            pass
        try:
            pipe = _from_pretrained_with_dtype(
                WanPipeline.from_pretrained, MODEL_ID, dtype, wan_kwargs
            )
        except Exception:
            pipe = _from_pretrained_with_dtype(
                WanPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
            )
    elif PIPELINE_KIND == "cogvideox":
        from diffusers import CogVideoXPipeline

        pipe = _from_pretrained_with_dtype(
            CogVideoXPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
        )
    elif PIPELINE_KIND == "hunyuan":
        from diffusers import HunyuanVideoPipeline

        pipe = _from_pretrained_with_dtype(
            HunyuanVideoPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
        )
    elif PIPELINE_KIND == "ltx2":
        import diffusers

        ltx2_cls = getattr(diffusers, "LTX2Pipeline", None)
        if ltx2_cls is not None:
            pipe = _from_pretrained_with_dtype(
                ltx2_cls.from_pretrained, MODEL_ID, dtype, load_kwargs
            )
        else:
            print(
                "[colab-forge] LTX2Pipeline unavailable in installed diffusers; trying DiffusionPipeline",
                file=sys.stderr,
                flush=True,
            )
            from diffusers import DiffusionPipeline

            pipe = _from_pretrained_with_dtype(
                DiffusionPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
            )
    else:
        from diffusers import LTXPipeline

        pipe = _from_pretrained_with_dtype(
            LTXPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
        )

    pipe = _apply_video_memory_opts(pipe, has_cuda, use_bf16)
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
    guidance_scale: Optional[float] = None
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
        "pipeline": PIPELINE_KIND,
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

    if PIPELINE_KIND == "wan":
        width = _snap_dim(req.width, 256, 832, 16)
        height = _snap_dim(req.height, 256, 832, 16)
        num_frames = _snap_mod_frames(req.num_frames, 9, 81, 4)
        default_guidance = 5.0
    elif PIPELINE_KIND == "cogvideox":
        width = _snap_dim(req.width, 256, 768, 16)
        height = _snap_dim(req.height, 256, 768, 16)
        num_frames = _snap_mod_frames(req.num_frames, 9, 81, 4)
        default_guidance = 6.0
    elif PIPELINE_KIND == "hunyuan":
        width = _snap_dim(req.width, 256, 832, 16)
        height = _snap_dim(req.height, 256, 832, 16)
        num_frames = _snap_mod_frames(req.num_frames, 9, 61, 4)
        default_guidance = 6.0
    else:
        width = _snap_dim(req.width, 256, 768, 32)
        height = _snap_dim(req.height, 256, 768, 32)
        num_frames = _snap_mod_frames(req.num_frames, 9, 97, 8)
        default_guidance = 3.0

    steps = max(4, min(50, int(req.num_inference_steps)))
    fps = max(8, min(30, int(req.fps)))
    raw_guidance = req.guidance_scale if req.guidance_scale is not None else default_guidance
    guidance_scale = max(1.0, min(15.0, float(raw_guidance)))

    pipe = _load_pipeline()
    generator = None
    if req.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(req.seed))

    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": req.negative_prompt,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
    }
    try:
        sig = inspect.signature(pipe.__call__).parameters
        if "negative_prompt" not in sig:
            call_kwargs.pop("negative_prompt", None)
    except Exception:
        pass

    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            result = pipe(**call_kwargs)
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during video generation: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Video generation failed: {err}") from err

    raw_frames = getattr(result, "frames", None)
    if raw_frames is None or len(raw_frames) == 0:
        raise HTTPException(status_code=500, detail="Video pipeline produced no frames")

    first_batch = raw_frames[0]
    if isinstance(first_batch, torch.Tensor):
        first_batch = first_batch.detach().cpu().numpy()
    frames = list(first_batch)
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
                writer.append_data(_frame_to_uint8_rgb(frame))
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
    name: "Text-to-Video (Wan2.1 & 2.2 / CogVideoX / LTX-Video / HunyuanVideo)",
    description:
      "Serves a FastAPI text-to-video worker (gateway /api/generate/video) supporting Wan2.1/Wan2.2, CogVideoX, Lightricks LTX-Video/LTX-2, and HunyuanVideo with FP8 layerwise casting, VAE tiling/slicing, and universal H.264 MP4 output on L4/A100/G4 GPUs.",
    kind: "service",
    capability: "video",
    gpuPreferences: ["L4", "A100", "G4"],
    minVramGb: 16,
    packages: ["imageio", "imageio-ffmpeg", "sentencepiece", "protobuf", "accelerate", "ftfy"],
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
      { spec: "ftfy", importName: "ftfy" },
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
