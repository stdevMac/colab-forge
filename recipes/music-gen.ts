// recipes/music-gen.ts
//
// Built-in service recipe for Meta MusicGen (true 32 kHz stereo + mono + melody),
// AudioLDM2, and Stable Audio Open text-to-music generation serving POST /generate
// (16-bit PCM mono/stereo WAV) on T4/L4/A100 Colab GPUs.

import { type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedMusicModel {
  id: string;
  label: string;
  license: string;
  gated: boolean;
  channels: "stereo" | "mono";
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_MUSIC_MODELS: readonly CuratedMusicModel[] = [
  {
    id: "facebook/musicgen-stereo-small",
    label: "MusicGen Stereo Small (300M, 32kHz Stereo)",
    license: "CC-BY-NC-4.0",
    gated: false,
    channels: "stereo",
    minVramGb: 5,
    recommendedGpu: "T4",
    note: "Live-verified true 32 kHz stereo MusicGen for T4 GPUs (default, ungated).",
  },
  {
    id: "facebook/musicgen-small",
    label: "MusicGen Small (300M, Mono)",
    license: "CC-BY-NC-4.0",
    gated: false,
    channels: "mono",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Live-verified ultra-fast 300M mono 32 kHz text-to-music for T4 GPUs (ungated).",
  },
  {
    id: "cvssp/audioldm2-music",
    label: "AudioLDM2 Music (Diffusion)",
    license: "CC-BY-NC-SA-4.0",
    gated: false,
    channels: "mono",
    minVramGb: 6,
    recommendedGpu: "T4",
    note: "Live-verified 350M latent diffusion music & SFX generator (AudioLDM2Pipeline, 16 kHz, ungated).",
  },
];

export const MusicGenParamsSchema = z.object({
  model: z.string().min(1).default("facebook/musicgen-small"),
  defaultDurationSec: z.number().min(2).max(47).default(8),
  hfToken: z.string().min(1).optional(),
});

export type MusicGenParams = z.infer<typeof MusicGenParamsSchema>;

function buildMusicWorkerPython(
  params: MusicGenParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import inspect
import io
import os
import threading
from typing import Any, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_DURATION_SEC = ${params.defaultDurationSec}
REMOTE_PORT = ${port}


def _detect_music_backend(model_id: str) -> str:
    lower = (model_id or "").lower()
    if "audioldm2" in lower:
        return "audioldm2"
    if "stable-audio" in lower:
        return "stable-audio"
    return "musicgen"


BACKEND_KIND = _detect_music_backend(MODEL_ID)

app = FastAPI(title="colab-forge music-gen worker")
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


def _resolve_music_model_cls(model_id: str, proc_kwargs: dict[str, Any]):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, **proc_kwargs)
    model_type = getattr(config, "model_type", "")
    if model_type == "musicgen_melody":
        from transformers import MusicgenMelodyForConditionalGeneration

        return MusicgenMelodyForConditionalGeneration
    if model_type == "musicgen":
        from transformers import MusicgenForConditionalGeneration

        return MusicgenForConditionalGeneration
    try:
        from transformers import AutoModelForTextToWaveform

        return AutoModelForTextToWaveform
    except ImportError:
        from transformers import MusicgenForConditionalGeneration

        return MusicgenForConditionalGeneration


def _load_model():
    global _processor, _model
    if _model is not None and (_processor is not None or BACKEND_KIND != "musicgen"):
        return _processor, _model

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32

    load_kwargs: dict[str, Any] = {}
    if hf_token:
        load_kwargs["token"] = hf_token

    if BACKEND_KIND == "audioldm2":
        from diffusers import AudioLDM2Pipeline
        from transformers import GPT2LMHeadModel

        lm_kwargs = {**load_kwargs, "subfolder": "language_model"}
        language_model = _from_pretrained_with_dtype(
            GPT2LMHeadModel.from_pretrained, MODEL_ID, dtype, lm_kwargs
        )
        pipe = _from_pretrained_with_dtype(
            AudioLDM2Pipeline.from_pretrained,
            MODEL_ID,
            dtype,
            {**load_kwargs, "language_model": language_model},
        )
        if has_cuda:
            pipe = pipe.to("cuda")
        _processor = None
        _model = pipe
        touch_heartbeat()
        return _processor, _model

    if BACKEND_KIND == "stable-audio":
        from diffusers import StableAudioPipeline

        pipe = _from_pretrained_with_dtype(
            StableAudioPipeline.from_pretrained, MODEL_ID, dtype, load_kwargs
        )
        if has_cuda:
            pipe = pipe.to("cuda")
        _processor = None
        _model = pipe
        touch_heartbeat()
        return _processor, _model

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, **load_kwargs)
    model_cls = _resolve_music_model_cls(MODEL_ID, load_kwargs)
    model = _from_pretrained_with_dtype(model_cls.from_pretrained, MODEL_ID, dtype, load_kwargs)

    if has_cuda:
        model = model.to("cuda")
    model.eval()

    _processor = processor
    _model = model
    touch_heartbeat()
    return _processor, _model


def _normalize_audio_layout(raw: Any) -> tuple[np.ndarray, int]:
    """Normalize (channels, samples) or (samples, channels) or 1-D audio into
    (samples,) for mono or (samples, channels) interleaved stereo for WAV encoding."""
    if isinstance(raw, torch.Tensor):
        arr = raw.detach().cpu().float().numpy()
    else:
        arr = np.asarray(raw, dtype=np.float32)

    arr = np.squeeze(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2:
        # Handle channel-first (channels, samples) -> channel-last (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        if arr.shape[1] == 1:
            arr = arr[:, 0]
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    channels = int(arr.shape[1]) if arr.ndim == 2 else 1
    return np.ascontiguousarray(arr, dtype=np.float32), channels


def _encode_wav_pcm16(waveform: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(waveform.astype(np.float32, copy=False), -1.0, 1.0)
    buf = io.BytesIO()
    try:
        import soundfile as sf

        sf.write(buf, clipped, sample_rate, subtype="PCM_16", format="WAV")
    except Exception:
        from scipy.io import wavfile

        pcm16 = (clipped * 32767.0).astype(np.int16)
        wavfile.write(buf, sample_rate, pcm16)
    return buf.getvalue()


class MusicGenerateRequest(BaseModel):
    prompt: str
    duration_sec: float = DEFAULT_DURATION_SEC
    guidance_scale: float = 3.0
    seed: Optional[int] = None


@app.on_event("startup")
def _on_startup() -> None:
    _load_model()
    touch_heartbeat()
    start_watchdog_thread()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "music-gen",
        "backend": BACKEND_KIND,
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


@app.post("/generate")
def generate_music(req: MusicGenerateRequest):
    touch_activity()
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    max_dur = 47.0 if BACKEND_KIND == "stable-audio" else 30.0
    duration_sec = max(2.0, min(max_dur, float(req.duration_sec)))
    guidance_scale = max(1.0, min(15.0, float(req.guidance_scale)))

    processor, model = _load_model()

    try:
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            if BACKEND_KIND == "audioldm2":
                generator = (
                    torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(req.seed))
                    if req.seed is not None
                    else None
                )
                out = model(
                    prompt,
                    num_inference_steps=100,
                    audio_length_in_s=duration_sec,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )
                sr = 16000
                wav, channels = _normalize_audio_layout(out.audios[0])
            elif BACKEND_KIND == "stable-audio":
                generator = (
                    torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(req.seed))
                    if req.seed is not None
                    else None
                )
                out = model(
                    prompt,
                    negative_prompt="Low quality.",
                    num_inference_steps=100,
                    audio_end_in_s=duration_sec,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )
                sr = int(getattr(getattr(model, "vae", None), "sampling_rate", 44100))
                wav, channels = _normalize_audio_layout(out.audios[0])
            else:
                max_new_tokens = max(50, min(1500, int(round(duration_sec * 50.0))))
                device = next(model.parameters()).device
                inputs = processor(text=[prompt], padding=True, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                if req.seed is not None:
                    seed_val = int(req.seed)
                    torch.manual_seed(seed_val)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed_val)
                audio_values = model.generate(
                    **inputs,
                    do_sample=True,
                    guidance_scale=guidance_scale,
                    max_new_tokens=max_new_tokens,
                )
                sr = int(getattr(getattr(model.config, "audio_encoder", None), "sampling_rate", 32000))
                wav, channels = _normalize_audio_layout(audio_values[0])
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during music generation: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Music generation failed: {err}") from err

    num_samples = int(wav.shape[0]) if wav.ndim >= 1 else 0
    actual_dur = float(num_samples) / float(sr) if sr > 0 else 0.0
    wav_bytes = _encode_wav_pcm16(wav, sr)

    touch_activity()
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(sr),
            "X-Channels": str(channels),
            "X-Duration-Sec": f"{actual_dur:.2f}",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const musicGenRecipe = defineRecipe({
  spec: {
    id: "music-gen",
    name: "Music Generation (MusicGen Stereo / AudioLDM2 / Stable Audio)",
    description:
      "Serves a FastAPI text-to-music worker (gateway /api/generate/music) supporting true 32 kHz stereo & mono Meta MusicGen (transformers), AudioLDM2, and Stable Audio Open (diffusers) returning 16-bit PCM WAV audio on T4/L4 GPUs.",
    kind: "service",
    capability: "music",
    gpuPreferences: ["T4", "L4"],
    minVramGb: 10,
    packages: ["soundfile"],
    remotePort: 8094,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 40,
    endpoints: ["/api/generate/music"],
    paramsSchema: MusicGenParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const pkgs = [
      { spec: "soundfile", importName: "soundfile" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
    ];
    const lowerModel = params.model.toLowerCase();
    if (lowerModel.includes("audioldm2") || lowerModel.includes("stable-audio")) {
      pkgs.push(
        { spec: "diffusers", importName: "diffusers" },
        { spec: "accelerate", importName: "accelerate" },
      );
    }
    if (lowerModel.includes("stable-audio")) {
      pkgs.push({ spec: "torchsde", importName: "torchsde" });
    }

    const installSnippet = buildUvInstallMissingSnippet(pkgs);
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

    const workerPy = buildMusicWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_music_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_MUSIC_EOF__' > /tmp/colab_forge_music_worker.py",
      workerPy,
      "__COLAB_FORGE_MUSIC_EOF__",
      `nohup python3 -u /tmp/colab_forge_music_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge music-gen worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
