// recipes/voice-tts.ts
//
// Built-in service recipe for Kokoro-82M text-to-speech serving OpenAI-compatible
// POST /v1/audio/speech (audio/wav) on T4/L4 Colab GPUs.

import { DEFAULT_REMOTE_PORT, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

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

  return `import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_VOICE = ${JSON.stringify(params.defaultVoice)}
LANG_CODE = ${JSON.stringify(params.langCode)}
REMOTE_PORT = ${port}
SAMPLE_RATE = 24000

app = FastAPI(title="colab-forge voice-tts worker")
_pipeline: Any = None
_backend: str = "uninitialized"
_fallback_reason: Optional[str] = None
_gen_lock = threading.Lock()


def _get_pipeline():
    global _pipeline, _backend, _fallback_reason
    if _pipeline is not None or _backend == "espeak-ng":
        return _pipeline

    if not shutil.which("espeak-ng"):
        print(
            "[colab-forge] WARNING: espeak-ng binary not found on PATH; Kokoro phonemizer may fail",
            file=sys.stderr,
            flush=True,
        )

    try:
        from kokoro import KPipeline

        _pipeline = KPipeline(lang_code=LANG_CODE)
        _backend = "kokoro"
        _fallback_reason = None
        touch_heartbeat()
        return _pipeline
    except Exception as err:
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
    _get_pipeline()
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
        "recipe": "voice-tts",
        "backend": _backend,
        "model": MODEL_ID,
        "ready": _pipeline is not None or _backend == "espeak-ng",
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

    pipeline = _get_pipeline()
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
    with _gen_lock:
        for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

    if not chunks:
        raise HTTPException(status_code=500, detail="TTS pipeline produced no audio")

    waveform = np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, waveform, SAMPLE_RATE, format="WAV")
    touch_activity()
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"Content-Type": "audio/wav"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const voiceTtsRecipe = defineRecipe({
  spec: {
    id: "voice-tts",
    name: "Voice Synthesis (Kokoro-82M TTS)",
    description:
      "Serves an OpenAI-compatible /v1/audio/speech FastAPI worker using Kokoro-82M and soundfile returning audio/wav.",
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
