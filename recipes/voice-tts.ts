// recipes/voice-tts.ts
//
// Built-in service recipe for Kokoro-82M text-to-speech serving OpenAI-compatible
// POST /v1/audio/speech (audio/wav) on T4/L4 Colab GPUs.

import { DEFAULT_REMOTE_PORT, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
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
from typing import Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from kokoro import KPipeline
from pydantic import BaseModel

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
DEFAULT_VOICE = ${JSON.stringify(params.defaultVoice)}
LANG_CODE = ${JSON.stringify(params.langCode)}
REMOTE_PORT = ${port}
SAMPLE_RATE = 24000

app = FastAPI(title="colab-forge voice-tts worker")
_pipeline: Optional[KPipeline] = None

def _get_pipeline() -> KPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = KPipeline(lang_code=LANG_CODE)
    return _pipeline

class SpeechRequest(BaseModel):
    input: str
    model: Optional[str] = None
    voice: Optional[str] = None
    speed: float = 1.0
    response_format: str = "wav"

@app.on_event("startup")
def _on_startup() -> None:
    start_watchdog_thread()
    _get_pipeline()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "voice-tts",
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

@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest):
    touch_activity()
    text = req.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input text must not be empty")

    voice = (req.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    speed = max(0.5, min(2.0, float(req.speed)))

    pipeline = _get_pipeline()
    chunks = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
        if audio is not None and len(audio) > 0:
            chunks.append(np.asarray(audio, dtype=np.float32))

    if not chunks:
        raise HTTPException(status_code=500, detail="TTS pipeline produced no audio")

    waveform = np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, waveform, SAMPLE_RATE, format="WAV")
    touch_activity()
    return Response(content=buf.getvalue(), media_type="audio/wav")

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

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "kokoro>=0.9.2", importName: "kokoro" },
      { spec: "soundfile", importName: "soundfile" },
      { spec: "hf_transfer", importName: "hf_transfer" },
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
    ]);

    return [
      buildColabPreamble(env),
      "if ! command -v espeak-ng >/dev/null 2>&1; then",
      "  apt-get -qq update && apt-get -qq install -y espeak-ng",
      "fi",
      installSnippet,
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
      `echo "colab-forge voice-tts worker started (pid=$!, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
