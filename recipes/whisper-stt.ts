// recipes/whisper-stt.ts
//
// Built-in service recipe for OpenAI-compatible speech-to-text transcription
// (POST /v1/audio/transcriptions) supporting Whisper large-v3-turbo (default),
// Distil-Whisper v3.5/v3, NVIDIA Parakeet-TDT-0.6B-v3, and Qwen3-ASR-1.7B via
// faster-whisper and Hugging Face transformers ASR pipeline.

import { DEFAULT_REMOTE_PORT, type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedSttModel {
  id: string;
  label: string;
  hfRepo: string;
  license: string;
  gated: boolean;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_STT_MODELS: readonly CuratedSttModel[] = [
  {
    id: "large-v3-turbo",
    label: "Whisper Large-v3 Turbo (Default)",
    hfRepo: "openai/whisper-large-v3-turbo",
    license: "MIT",
    gated: false,
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Live-verified 809M SOTA default — 6× faster than large-v3 across 99 languages (MIT).",
  },
  {
    id: "nvidia/parakeet-tdt-0.6b-v3",
    label: "NVIDIA Parakeet-TDT 0.6B v3",
    hfRepo: "nvidia/parakeet-tdt-0.6b-v3",
    license: "CC-BY-4.0",
    gated: false,
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Live-verified 630M native transformers ASR across 25 European languages.",
  },
  {
    id: "small",
    label: "Whisper Small (244M)",
    hfRepo: "openai/whisper-small",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 2,
    recommendedGpu: "T4",
    note: "Live-verified ultra-light 244M multilingual Whisper for CPU/T4.",
  },
];

export const WhisperSttParamsSchema = z.object({
  model: z.string().min(1).default("large-v3-turbo"),
  computeType: z.enum(["float16", "int8", "int8_float16", "float32"]).default("float16"),
  hfToken: z.string().min(1).optional(),
});

export type WhisperSttParams = z.infer<typeof WhisperSttParamsSchema>;

function buildWhisperWorkerPython(
  params: WhisperSttParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import asyncio
import base64
import functools
import inspect
import os
import subprocess
import sys
import tempfile
import threading
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse

${watchdogCode}

REQUESTED_MODEL = ${JSON.stringify(params.model)}
COMPUTE_TYPE = ${JSON.stringify(params.computeType)}
REMOTE_PORT = ${port}

app = FastAPI(title="colab-forge whisper-stt worker")

_engine: Any = None
_backend: str = "uninitialized"
_loaded_model: str = REQUESTED_MODEL
_fallback_reason: Optional[str] = None
_transcribe_lock = threading.Lock()


def _is_english_only_model(model_id: str) -> bool:
    lower = (model_id or "").strip().lower()
    return lower.endswith(".en") or ".en" in lower or "distil-large-v3" in lower


def _is_non_whisper_asr(model_name: str) -> bool:
    lower = (model_name or "").strip().lower()
    if "parakeet" in lower or "qwen3-asr" in lower:
        return True
    return "/" in lower and "whisper" not in lower


def _resolve_hf_whisper_model(model_name: str) -> str:
    if "/" in model_name:
        return model_name
    cleaned = model_name.strip().lower()
    distil_map = {
        "distil-large-v3.5": "distil-whisper/distil-large-v3.5",
        "distil-large-v3": "distil-whisper/distil-large-v3",
        "distil-large-v2": "distil-whisper/distil-large-v2",
        "distil-medium.en": "distil-whisper/distil-medium.en",
        "distil-small.en": "distil-whisper/distil-small.en",
    }
    if cleaned in distil_map:
        return distil_map[cleaned]
    known = {
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "turbo",
    }
    if cleaned == "turbo":
        return "openai/whisper-large-v3-turbo"
    if cleaned in known:
        return f"openai/whisper-{cleaned}"
    return "openai/whisper-small"


def _resolve_faster_whisper_model(model_name: str) -> str:
    cleaned = model_name.strip().lower()
    if cleaned in ("large-v3-turbo", "turbo", "openai/whisper-large-v3-turbo"):
        return "turbo"
    if cleaned in ("distil-large-v3", "distil-whisper/distil-large-v3"):
        return "Systran/faster-distil-whisper-large-v3"
    return model_name


def _has_cuda12_cublas() -> bool:
    import ctypes

    for lib_name in ("libcublas.so.12", "libcublasLt.so.12"):
        try:
            ctypes.CDLL(lib_name)
        except OSError:
            return False
    return True


def _load_transformers_backend(reason: Optional[str] = None):
    global _engine, _backend, _loaded_model, _fallback_reason
    if reason:
        _fallback_reason = reason
        print(
            f"[colab-forge] {reason}; using transformers ASR pipeline",
            file=sys.stderr,
            flush=True,
        )

    has_cuda = torch.cuda.is_available()
    from transformers import pipeline as hf_pipeline

    hf_model = _resolve_hf_whisper_model(REQUESTED_MODEL)
    pipe_kwargs: dict[str, Any] = {
        "task": "automatic-speech-recognition",
        "model": hf_model,
        "device": 0 if has_cuda else -1,
    }
    dtype = torch.float16 if has_cuda else torch.float32
    try:
        pipe_sig = inspect.signature(hf_pipeline).parameters
        if "dtype" in pipe_sig:
            pipe_kwargs["dtype"] = dtype
        else:
            pipe_kwargs["torch_dtype"] = dtype
    except Exception:
        pipe_kwargs["torch_dtype"] = dtype

    try:
        _engine = hf_pipeline(**pipe_kwargs)
    except TypeError:
        pipe_kwargs.pop("dtype", None)
        pipe_kwargs.pop("torch_dtype", None)
        _engine = hf_pipeline(**pipe_kwargs)

    _backend = "transformers"
    _loaded_model = hf_model
    touch_heartbeat()
    return _engine


def _load_backend():
    global _engine, _backend, _loaded_model, _fallback_reason
    if _engine is not None:
        return _engine

    # Native transformers ASR models (Parakeet-TDT, Qwen3-ASR, distil-large-v3.5) bypass faster-whisper.
    if _is_non_whisper_asr(REQUESTED_MODEL) or "distil-large-v3.5" in REQUESTED_MODEL.lower():
        return _load_transformers_backend(None)

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"

    # Primary backend: faster-whisper (requires libcublas.so.12 on CUDA)
    if has_cuda and not _has_cuda12_cublas():
        return _load_transformers_backend(
            "CUDA 12 libcublas.so.12 not available (CUDA 13+ runtime detected)"
        )

    try:
        from faster_whisper import WhisperModel

        fw_model = _resolve_faster_whisper_model(REQUESTED_MODEL)
        candidates = [COMPUTE_TYPE] if has_cuda else ["int8", "float32"]
        if has_cuda and "int8" not in candidates:
            candidates.append("int8")

        last_err: Optional[Exception] = None
        for ctype in candidates:
            try:
                _engine = WhisperModel(fw_model, device=device, compute_type=ctype)
                _backend = "faster-whisper"
                _loaded_model = REQUESTED_MODEL
                _fallback_reason = None
                touch_heartbeat()
                return _engine
            except Exception as err:
                last_err = err
                print(
                    f"[colab-forge] faster-whisper init failed with compute_type={ctype}: {err}",
                    file=sys.stderr,
                    flush=True,
                )
        if last_err is not None:
            raise last_err
    except Exception as fw_err:
        return _load_transformers_backend(f"faster-whisper unavailable: {fw_err}")

    return _load_transformers_backend("faster-whisper did not initialize")


def _resample_audio(arr, sr: int, target_sr: int = 16000):
    import numpy as np

    if sr == target_sr or len(arr) == 0:
        return arr.astype(np.float32, copy=False), int(sr)
    try:
        import torchaudio

        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
        resampled = torchaudio.functional.resample(t, int(sr), int(target_sr)).squeeze(0).numpy()
        return resampled.astype(np.float32, copy=False), int(target_sr)
    except Exception:
        pass
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(sr), int(target_sr))
        resampled = resample_poly(arr, int(target_sr) // g, int(sr) // g)
        return resampled.astype(np.float32, copy=False), int(target_sr)
    except Exception:
        new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        resampled = np.interp(x_new, x_old, arr)
        return resampled.astype(np.float32, copy=False), int(target_sr)


def _read_audio_waveform(file_path: str, target_sr: int = 16000) -> tuple[Any, int, float]:
    """Decode audio file to mono target_sr float32 numpy array + sample rate + duration."""
    import numpy as np

    converted_path: Optional[str] = None
    target_path = file_path
    try:
        try:
            import soundfile as sf

            data, sr = sf.read(target_path, dtype="float32", always_2d=False)
        except Exception:
            try:
                import torchaudio

                waveform, sr = torchaudio.load(target_path)
                data = waveform.mean(dim=0).cpu().numpy().astype(np.float32)
            except Exception:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                    converted_path = tmp_wav.name
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        file_path,
                        "-ar",
                        str(target_sr),
                        "-ac",
                        "1",
                        converted_path,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                import soundfile as sf

                data, sr = sf.read(converted_path, dtype="float32", always_2d=False)

        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr, sr = _resample_audio(arr, int(sr), target_sr=target_sr)
        duration = round(float(len(arr)) / float(sr), 3) if sr > 0 else 0.0
        return arr, int(sr), duration
    finally:
        if converted_path and os.path.exists(converted_path):
            try:
                os.unlink(converted_path)
            except OSError:
                pass


def _transcribe_file(
    file_path: str,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
) -> dict[str, Any]:
    waveform, sr, duration = _read_audio_waveform(file_path, target_sr=16000)

    with busy_heartbeat(), _transcribe_lock:
        engine = _load_backend()
        english_only = _is_english_only_model(_loaded_model) or _is_english_only_model(
            REQUESTED_MODEL
        )
        non_whisper = _is_non_whisper_asr(_loaded_model) or _is_non_whisper_asr(REQUESTED_MODEL)

        if _backend == "faster-whisper":
            kwargs: dict[str, Any] = {}
            if language and not english_only:
                kwargs["language"] = language
            if prompt:
                kwargs["initial_prompt"] = prompt
            try:
                segments, info = engine.transcribe(waveform, **kwargs)
                text = " ".join(
                    seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
                ).strip()
                detected_lang = (
                    "en" if english_only else (getattr(info, "language", None) or language or "en")
                )
                fw_duration = round(float(getattr(info, "duration", 0.0) or 0.0), 3)
                return {
                    "text": text,
                    "language": detected_lang,
                    "duration": fw_duration or duration,
                }
            except Exception as fw_rt_err:
                engine = _load_transformers_backend(f"faster-whisper runtime error: {fw_rt_err}")
                english_only = _is_english_only_model(_loaded_model) or _is_english_only_model(
                    REQUESTED_MODEL
                )

        # transformers ASR pipeline (Whisper, Distil-Whisper, Parakeet-TDT, Qwen3-ASR)
        generate_kwargs: dict[str, Any] = {}
        if language and not english_only and not non_whisper:
            generate_kwargs["language"] = language
        call_kwargs: dict[str, Any] = {}
        if generate_kwargs:
            call_kwargs["generate_kwargs"] = generate_kwargs
        if duration > 30.0 and not non_whisper:
            call_kwargs["return_timestamps"] = True

        try:
            result = engine({"array": waveform, "sampling_rate": sr}, **call_kwargs)
        except Exception:
            try:
                result = engine({"array": waveform, "sampling_rate": sr})
            except Exception:
                result = engine(file_path)

        text = str(result.get("text", "") if isinstance(result, dict) else result).strip()
        return {
            "text": text,
            "language": "en" if english_only else (language or "en"),
            "duration": duration,
        }


@app.on_event("startup")
def _on_startup() -> None:
    _load_backend()
    touch_heartbeat()
    start_watchdog_thread()


register_watchdog_routes(app)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "whisper-stt",
        "backend": _backend,
        "model": _loaded_model,
        "ready": _engine is not None,
        "fallback_reason": _fallback_reason,
    }


@app.get("/v1/models")
def list_models():
    touch_activity()
    return {
        "object": "list",
        "data": [
            {
                "id": _loaded_model,
                "object": "model",
                "owned_by": "colab-forge",
            },
            {
                "id": "whisper-1",
                "object": "model",
                "owned_by": "colab-forge",
            },
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe_audio(request: Request):
    touch_activity()
    content_type = (request.headers.get("content-type") or "").lower()

    audio_bytes: bytes = b""
    filename = "audio.wav"
    language: Optional[str] = None
    prompt: Optional[str] = None
    response_format = "json"

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {err}") from err
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        raw_b64 = body.get("audio_base64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise HTTPException(status_code=400, detail="audio_base64 must be a non-empty string")
        cleaned_b64 = raw_b64.strip()
        if "," in cleaned_b64 and cleaned_b64.lower().startswith("data:"):
            cleaned_b64 = cleaned_b64.split(",", 1)[1]
        try:
            audio_bytes = base64.b64decode(cleaned_b64, validate=False)
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio payload: {err}") from err
        if isinstance(body.get("filename"), str) and body["filename"].strip():
            filename = body["filename"].strip()
        if isinstance(body.get("language"), str) and body["language"].strip():
            language = body["language"].strip()
        if isinstance(body.get("prompt"), str) and body["prompt"].strip():
            prompt = body["prompt"].strip()
        if isinstance(body.get("response_format"), str) and body["response_format"].strip():
            response_format = body["response_format"].strip().lower()
    else:
        try:
            form = await request.form()
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid multipart form data: {err}") from err
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Multipart field 'file' is required")
        audio_bytes = await upload.read()
        if getattr(upload, "filename", None):
            filename = str(upload.filename)
        raw_lang = form.get("language")
        if isinstance(raw_lang, str) and raw_lang.strip():
            language = raw_lang.strip()
        raw_prompt = form.get("prompt")
        if isinstance(raw_prompt, str) and raw_prompt.strip():
            prompt = raw_prompt.strip()
        raw_fmt = form.get("response_format")
        if isinstance(raw_fmt, str) and raw_fmt.strip():
            response_format = raw_fmt.strip().lower()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio payload must not be empty")

    _, ext = os.path.splitext(filename)
    suffix = ext if ext and len(ext) <= 10 else ".wav"

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            functools.partial(_transcribe_file, tmp_path, language=language, prompt=prompt),
        )
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {err}") from err
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    touch_activity()
    if response_format == "text":
        return PlainTextResponse(content=result["text"])
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const whisperSttRecipe = defineRecipe({
  spec: {
    id: "whisper-stt",
    name: "Speech-to-Text (Whisper Turbo / Distil-v3.5 / Parakeet / Qwen3-ASR)",
    description:
      "Serves an OpenAI-compatible /v1/audio/transcriptions FastAPI worker supporting Whisper large-v3-turbo, Distil-Whisper v3.5/v3, NVIDIA Parakeet-TDT-0.6B-v3, and Qwen3-ASR-1.7B via faster-whisper and transformers ASR on T4/L4 GPUs.",
    kind: "service",
    capability: "stt",
    gpuPreferences: ["T4", "L4"],
    minVramGb: 4,
    packages: ["faster-whisper", "python-multipart", "hf_transfer"],
    remotePort: DEFAULT_REMOTE_PORT,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 40,
    endpoints: ["/v1/audio/transcriptions", "/v1/models"],
    paramsSchema: WhisperSttParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const requiredSnippet = buildUvInstallMissingSnippet([
      { spec: "python-multipart", importName: "multipart" },
      { spec: "hf_transfer", importName: "hf_transfer" },
      { spec: "soundfile", importName: "soundfile" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
    ]);

    return [
      buildColabPreamble(env),
      "if ! command -v ffmpeg >/dev/null 2>&1; then",
      "  apt-get update -qq && apt-get install -y -qq ffmpeg || true",
      "fi",
      requiredSnippet,
      "if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"faster_whisper\") else 1)' 2>/dev/null; then",
      "  uv pip install --system --quiet 'faster-whisper' || echo '[colab-forge] WARNING: faster-whisper install failed; will fall back to transformers ASR pipeline' >&2",
      "fi",
    ]
      .filter(Boolean)
      .join("\n");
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

    const workerPy = buildWhisperWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_whisper_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_WHISPER_EOF__' > /tmp/colab_forge_whisper_worker.py",
      workerPy,
      "__COLAB_FORGE_WHISPER_EOF__",
      `nohup python3 -u /tmp/colab_forge_whisper_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge whisper-stt worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
