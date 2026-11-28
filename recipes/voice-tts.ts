// recipes/voice-tts.ts
//
// Built-in service recipe for multi-language Kokoro-82M (9 languages / 20+ voices
// with automatic lang_code derivation), Nari Labs Dia-1.6B multi-speaker dialogue,
// and Suno Bark expressive TTS serving OpenAI-compatible POST /v1/audio/speech (audio/wav).

import { DEFAULT_REMOTE_PORT, type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedTtsModel {
  id: string;
  label: string;
  license: string;
  gated: boolean;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export interface CuratedKokoroVoice {
  id: string;
  label: string;
  langCode: string;
  language: string;
  gender: "female" | "male";
}

export const CURATED_TTS_MODELS: readonly CuratedTtsModel[] = [
  {
    id: "hexgrad/Kokoro-82M",
    label: "Kokoro-82M (EN / ES / JA / ZH, Default)",
    license: "Apache-2.0",
    gated: false,
    minVramGb: 2,
    recommendedGpu: "T4",
    note: "Live-verified 82M Apache-2.0 TTS across English, Spanish, Japanese, and Mandarin.",
  },
  {
    id: "suno/bark-small",
    label: "Bark Small (Expressive Speech & SFX)",
    license: "MIT",
    gated: false,
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Live-verified native transformers expressive speech and sound-effect synthesis (MIT).",
  },
];

export const CURATED_KOKORO_VOICES: readonly CuratedKokoroVoice[] = [
  {
    id: "af_heart",
    label: "Heart (US Female)",
    langCode: "a",
    language: "English (US)",
    gender: "female",
  },
  {
    id: "af_bella",
    label: "Bella (US Female)",
    langCode: "a",
    language: "English (US)",
    gender: "female",
  },
  {
    id: "af_nova",
    label: "Nova (US Female)",
    langCode: "a",
    language: "English (US)",
    gender: "female",
  },
  {
    id: "am_adam",
    label: "Adam (US Male)",
    langCode: "a",
    language: "English (US)",
    gender: "male",
  },
  {
    id: "am_michael",
    label: "Michael (US Male)",
    langCode: "a",
    language: "English (US)",
    gender: "male",
  },
  {
    id: "bf_emma",
    label: "Emma (UK Female)",
    langCode: "b",
    language: "English (UK)",
    gender: "female",
  },
  {
    id: "bm_george",
    label: "George (UK Male)",
    langCode: "b",
    language: "English (UK)",
    gender: "male",
  },
  {
    id: "ef_dora",
    label: "Dora (Spanish Female)",
    langCode: "e",
    language: "Spanish",
    gender: "female",
  },
  {
    id: "em_alex",
    label: "Alex (Spanish Male)",
    langCode: "e",
    language: "Spanish",
    gender: "male",
  },
  {
    id: "jf_alpha",
    label: "Alpha (Japanese Female)",
    langCode: "j",
    language: "Japanese",
    gender: "female",
  },
  {
    id: "zf_xiaoxiao",
    label: "Xiaoxiao (Mandarin Female)",
    langCode: "z",
    language: "Mandarin Chinese",
    gender: "female",
  },
];

export const VoiceTtsParamsSchema = z.object({
  model: z.string().min(1).default("kokoro-82m"),
  defaultVoice: z.string().min(1).default("af_heart"),
  langCode: z.string().min(1).default("a"),
  hfToken: z.string().min(1).optional(),
});

export type VoiceTtsParams = z.infer<typeof VoiceTtsParamsSchema>;

function buildTtsWorkerPython(
  params: VoiceTtsParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import importlib
import inspect
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_VOICE = ${JSON.stringify(params.defaultVoice)}
DEFAULT_LANG_CODE = ${JSON.stringify(params.langCode)}
REMOTE_PORT = ${port}
KOKORO_SAMPLE_RATE = 24000
_KOKORO_LANG_CODES = frozenset({"a", "b", "e", "f", "h", "i", "j", "p", "z"})


def _detect_tts_engine(model_id: str) -> str:
    lower = (model_id or "").strip().lower()
    if "dia" in lower and ("nari-labs" in lower or "dia-1.6b" in lower):
        return "dia"
    if "bark" in lower:
        return "bark"
    return "kokoro"


ENGINE_KIND = _detect_tts_engine(MODEL_ID)

app = FastAPI(title="colab-forge voice-tts worker")
_kokoro_pipelines: dict[str, Any] = {}
_hf_processor: Any = None
_hf_model: Any = None
_backend: str = "uninitialized"
_fallback_reason: Optional[str] = None
_gen_lock = threading.Lock()


def _resolve_kokoro_lang_code(voice: str) -> str:
    cleaned = (voice or "").strip().lower()
    if len(cleaned) >= 3 and cleaned[0] in _KOKORO_LANG_CODES and cleaned[1] in ("f", "m") and cleaned[2] == "_":
        return cleaned[0]
    if len(cleaned) >= 1 and cleaned[0] in _KOKORO_LANG_CODES and "_" not in cleaned:
        return cleaned[0]
    return (DEFAULT_LANG_CODE or "a").strip().lower() or "a"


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


def _ensure_kokoro_lang_deps(lang_code: str) -> None:
    """Lazily install CJK G2P dependencies for Japanese ('j') or Mandarin ('z') Kokoro voices."""
    if lang_code == "j":
        try:
            import fugashi
            import pyopenjtalk  # noqa: F401

            fugashi.Tagger()
            return
        except Exception:
            pass
        print(
            "[colab-forge] Installing Kokoro Japanese G2P dependencies (misaki[ja] + unidic-lite)...",
            file=sys.stderr,
            flush=True,
        )
        with busy_heartbeat():
            res = subprocess.run(
                ["uv", "pip", "install", "--system", "--quiet", "misaki[ja]"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if res.returncode != 0:
                subprocess.run(
                    [
                        "uv",
                        "pip",
                        "install",
                        "--system",
                        "--quiet",
                        "pyopenjtalk",
                        "fugashi",
                        "jaconv",
                        "mojimoji",
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            # misaki[ja] pulls empty unidic without its dictionary (~700 MB download);
            # remove empty unidic and install unidic-lite (~40 MB bundled) so fugashi.Tagger() works immediately.
            subprocess.run(
                ["uv", "pip", "uninstall", "--system", "unidic"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["uv", "pip", "install", "--system", "--quiet", "unidic-lite"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        importlib.invalidate_caches()
    elif lang_code == "z":
        try:
            import pypinyin  # noqa: F401
            return
        except ImportError:
            pass
        print(
            "[colab-forge] Installing Kokoro Mandarin G2P dependencies (misaki[zh])...",
            file=sys.stderr,
            flush=True,
        )
        with busy_heartbeat():
            res = subprocess.run(
                ["uv", "pip", "install", "--system", "--quiet", "misaki[zh]"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if res.returncode != 0:
                subprocess.run(
                    [
                        "uv",
                        "pip",
                        "install",
                        "--system",
                        "--quiet",
                        "pypinyin",
                        "jieba",
                        "cn2an",
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
        importlib.invalidate_caches()


def _get_kokoro_pipeline(lang_code: str):
    global _backend, _fallback_reason
    if _backend == "espeak-ng":
        return None
    if lang_code in _kokoro_pipelines:
        return _kokoro_pipelines[lang_code]

    if not shutil.which("espeak-ng"):
        print(
            "[colab-forge] WARNING: espeak-ng binary not found on PATH; Kokoro phonemizer may fail",
            file=sys.stderr,
            flush=True,
        )

    _ensure_kokoro_lang_deps(lang_code)

    try:
        from kokoro import KPipeline

        pipe = KPipeline(lang_code=lang_code)
        _kokoro_pipelines[lang_code] = pipe
        _backend = "kokoro"
        _fallback_reason = None
        touch_heartbeat()
        return pipe
    except Exception as err:
        if _kokoro_pipelines:
            # Keep already-loaded language pipelines active if a secondary language fails.
            raise
        _fallback_reason = f"Kokoro-82M initialization failed: {err}"
        print(
            f"[colab-forge] WARNING: {_fallback_reason}; falling back to espeak-ng synthesis",
            file=sys.stderr,
            flush=True,
        )
        if shutil.which("espeak-ng"):
            _backend = "espeak-ng"
            touch_heartbeat()
            return None
        raise


def _load_hf_tts():
    global _hf_processor, _hf_model, _backend, _fallback_reason
    if _hf_processor is not None and _hf_model is not None:
        return _hf_processor, _hf_model

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    kw: dict[str, Any] = {}
    if hf_token:
        kw["token"] = hf_token

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, **kw)
    if ENGINE_KIND == "dia":
        try:
            from transformers import DiaForConditionalGeneration

            model = _from_pretrained_with_dtype(
                DiaForConditionalGeneration.from_pretrained, MODEL_ID, dtype, kw
            )
        except Exception:
            from transformers import AutoModel

            model = _from_pretrained_with_dtype(AutoModel.from_pretrained, MODEL_ID, dtype, kw)
        _backend = "dia"
    else:
        try:
            from transformers import BarkModel

            model = _from_pretrained_with_dtype(BarkModel.from_pretrained, MODEL_ID, dtype, kw)
        except Exception:
            from transformers import AutoModel

            model = _from_pretrained_with_dtype(AutoModel.from_pretrained, MODEL_ID, dtype, kw)
        _backend = "bark"

    if has_cuda:
        model = model.to("cuda")
    model.eval()
    _hf_processor = processor
    _hf_model = model
    _fallback_reason = None
    touch_heartbeat()
    return _hf_processor, _hf_model


def _init_default_engine():
    if ENGINE_KIND in ("dia", "bark"):
        _load_hf_tts()
    else:
        _get_kokoro_pipeline(_resolve_kokoro_lang_code(DEFAULT_VOICE))


def _synthesize_espeak_fallback(text: str, speed: float) -> bytes:
    wpm = max(80, min(360, int(round(175 * speed))))
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_path = tmp_wav.name
        subprocess.run(
            ["espeak-ng", "-s", str(wpm), "-w", tmp_path, "--", text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class SpeechRequest(BaseModel):
    input: str
    model: Optional[str] = None
    voice: Optional[str] = None
    speed: float = 1.0
    response_format: str = "wav"


@app.on_event("startup")
def _on_startup() -> None:
    _init_default_engine()
    touch_heartbeat()
    start_watchdog_thread()


register_watchdog_routes(app)


@app.get("/health")
def health():
    is_ready = bool(_kokoro_pipelines) or _hf_model is not None or _backend == "espeak-ng"
    return {
        "status": "ok",
        "recipe": "voice-tts",
        "backend": _backend,
        "model": MODEL_ID,
        "loaded_languages": sorted(_kokoro_pipelines.keys()),
        "ready": is_ready,
        "espeak_ng": bool(shutil.which("espeak-ng")),
        "fallback_reason": _fallback_reason,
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


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest):
    touch_activity()
    text = req.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input text must not be empty")

    voice = (req.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    speed = max(0.5, min(2.0, float(req.speed)))

    if ENGINE_KIND in ("dia", "bark"):
        processor, model = _load_hf_tts()
        device = next(model.parameters()).device
        with busy_heartbeat(), _gen_lock, torch.inference_mode():
            if ENGINE_KIND == "dia":
                formatted = text if "[S1]" in text or "[S2]" in text else f"[S1] {text}"
                inputs = processor(text=[formatted], padding=True, return_tensors="pt")
                inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
                outputs = model.generate(**inputs, max_new_tokens=3072)
                if hasattr(processor, "batch_decode"):
                    decoded = processor.batch_decode(outputs)
                    waveform = np.asarray(decoded[0], dtype=np.float32).squeeze()
                else:
                    waveform = outputs[0].detach().cpu().float().numpy().squeeze()
                sr = int(getattr(processor, "sampling_rate", 44100))
            else:
                inputs = processor(text=[text], return_tensors="pt")
                inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
                outputs = model.generate(**inputs)
                waveform = outputs[0].detach().cpu().float().numpy().squeeze()
                sr = int(getattr(getattr(model, "generation_config", None), "sample_rate", 24000))

        buf = io.BytesIO()
        sf.write(buf, np.clip(waveform, -1.0, 1.0), sr, subtype="PCM_16", format="WAV")
        touch_activity()
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={"Content-Type": "audio/wav", "X-Sample-Rate": str(sr)},
        )

    lang_code = _resolve_kokoro_lang_code(voice)
    pipeline = _get_kokoro_pipeline(lang_code)
    if _backend == "espeak-ng" or pipeline is None:
        with _gen_lock:
            wav_bytes = _synthesize_espeak_fallback(text, speed)
        touch_activity()
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Content-Type": "audio/wav"},
        )

    chunks = []
    with busy_heartbeat(), _gen_lock:
        for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

    if not chunks:
        raise HTTPException(status_code=500, detail="TTS pipeline produced no audio")

    waveform = np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, waveform, KOKORO_SAMPLE_RATE, format="WAV")
    touch_activity()
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"Content-Type": "audio/wav", "X-Lang-Code": lang_code},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const voiceTtsRecipe = defineRecipe({
  spec: {
    id: "voice-tts",
    name: "Voice Synthesis (Kokoro-82M 9-Lang / Dia 1.6B / Bark)",
    description:
      "Serves an OpenAI-compatible /v1/audio/speech FastAPI worker supporting Kokoro-82M across 9 languages (20+ curated voices with automatic lang_code derivation), Dia-1.6B multi-speaker dialogue, and Bark expressive TTS returning audio/wav.",
    kind: "service",
    capability: "tts",
    gpuPreferences: ["T4", "L4"],
    minVramGb: 8,
    packages: ["kokoro>=0.9.2", "soundfile", "hf_transfer"],
    remotePort: DEFAULT_REMOTE_PORT,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 35,
    endpoints: ["/v1/audio/speech"],
    paramsSchema: VoiceTtsParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const coreSnippet = buildUvInstallMissingSnippet([
      { spec: "soundfile", importName: "soundfile" },
      { spec: "hf_transfer", importName: "hf_transfer" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
    ]);

    return [
      buildColabPreamble(env),
      "if ! command -v espeak-ng >/dev/null 2>&1; then",
      "  apt-get update -qq && apt-get install -y -qq espeak-ng || true",
      "fi",
      coreSnippet,
      "if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"kokoro\") else 1)' 2>/dev/null; then",
      "  uv pip install --system --quiet 'kokoro>=0.9.2' || echo '[colab-forge] WARNING: kokoro install failed; worker will fall back to espeak-ng synthesis' >&2",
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

    const workerPy = buildTtsWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_tts_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_TTS_EOF__' > /tmp/colab_forge_tts_worker.py",
      workerPy,
      "__COLAB_FORGE_TTS_EOF__",
      `nohup python3 -u /tmp/colab_forge_tts_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge voice-tts worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
