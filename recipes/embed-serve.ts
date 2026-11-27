// recipes/embed-serve.ts
//
// Built-in service recipe for OpenAI-compatible text embeddings serving
// POST /v1/embeddings directly via pre-installed transformers + torch on T4/L4 GPUs.

import { type GpuTier, defineRecipe, z } from "../src/core/recipe-api.js";
import {
  REMOTE_WORKER_LOG_FILE,
  REMOTE_WORKER_PID_FILE,
  assertSafeRemotePort,
  buildColabPreamble,
  buildRemoteWatchdogPython,
  buildUvInstallMissingSnippet,
} from "./shared/remote-watchdog.js";

export interface CuratedEmbedModel {
  id: string;
  label: string;
  minVramGb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_EMBED_MODELS: readonly CuratedEmbedModel[] = [
  {
    id: "BAAI/bge-small-en-v1.5",
    label: "BGE Small EN v1.5 (384d)",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Ultra-fast 384-dim English retrieval embeddings (default).",
  },
  {
    id: "Qwen/Qwen3-Embedding-0.6B",
    label: "Qwen3 Embedding 0.6B (1024d)",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Top-ranked 2026 0.6B multilingual 32K-context embeddings with last-token pooling (ungated).",
  },
  {
    id: "BAAI/bge-base-en-v1.5",
    label: "BGE Base EN v1.5 (768d)",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Balanced 768-dim English embeddings with strong MTEB performance.",
  },
  {
    id: "BAAI/bge-m3",
    label: "BGE-M3 Multilingual (1024d)",
    minVramGb: 6,
    recommendedGpu: "T4",
    note: "Multilingual, multi-granularity 8192-token embeddings model.",
  },
  {
    id: "intfloat/multilingual-e5-small",
    label: "Multilingual E5 Small (384d)",
    minVramGb: 4,
    recommendedGpu: "T4",
    note: "Compact 384-dim embeddings supporting 100+ languages.",
  },
];

export const EmbedServeParamsSchema = z.object({
  model: z.string().min(1).default("BAAI/bge-small-en-v1.5"),
  normalize: z.boolean().default(true),
  maxLength: z.number().int().min(32).max(8192).default(512),
  hfToken: z.string().min(1).optional(),
});

export type EmbedServeParams = z.infer<typeof EmbedServeParamsSchema>;

function buildEmbedWorkerPython(
  params: EmbedServeParams,
  port: number,
  idleTimeoutSec: number,
): string {
  const watchdogCode = buildRemoteWatchdogPython(idleTimeoutSec);

  return `import base64
import inspect
import os
import struct
import threading
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

${watchdogCode}

MODEL_ID = ${JSON.stringify(params.model)}
NORMALIZE = ${params.normalize ? "True" : "False"}
MAX_LENGTH = ${params.maxLength}
REMOTE_PORT = ${port}
MAX_BATCH_SIZE = 256

app = FastAPI(title="colab-forge embed-serve worker")
register_watchdog_routes(app)

_tokenizer: Any = None
_model: Any = None
_use_last_token_pooling: bool = False
_embed_lock = threading.Lock()
_CAUSAL_EMBED_MODEL_TYPES = frozenset({"qwen3", "qwen2", "llama", "mistral"})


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


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = torch.clamp(attention_mask.sum(dim=1) - 1, min=0)
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def _load_model():
    global _tokenizer, _model, _use_last_token_pooling
    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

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

    tok_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = {}
    if hf_token:
        tok_kwargs["token"] = hf_token
        model_kwargs["token"] = hf_token

    primary_key = "torch_dtype"
    try:
        sig = inspect.signature(AutoModel.from_pretrained).parameters
        if "dtype" in sig:
            primary_key = "dtype"
    except Exception:
        primary_key = "torch_dtype"

    alt_key = "torch_dtype" if primary_key == "dtype" else "dtype"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)
    try:
        model = AutoModel.from_pretrained(MODEL_ID, **{**model_kwargs, primary_key: dtype})
    except TypeError:
        model = AutoModel.from_pretrained(MODEL_ID, **{**model_kwargs, alt_key: dtype})

    model_type = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    _use_last_token_pooling = (
        model_type in _CAUSAL_EMBED_MODEL_TYPES and "embedding" in MODEL_ID.lower()
    )
    if _use_last_token_pooling:
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

    if has_cuda:
        model = model.to("cuda")
    model.eval()

    _tokenizer = tokenizer
    _model = model
    touch_heartbeat()
    return _tokenizer, _model


class EmbeddingsRequest(BaseModel):
    input: Union[str, list[str]]
    model: Optional[str] = None
    encoding_format: str = "float"


@app.on_event("startup")
def _on_startup() -> None:
    _load_model()
    touch_heartbeat()
    start_watchdog_thread()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "recipe": "embed-serve",
        "model": MODEL_ID,
        "pooling": "last_token" if _use_last_token_pooling else "mean",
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


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingsRequest):
    touch_activity()
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")
    if len(texts) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"input batch size {len(texts)} exceeds maximum of {MAX_BATCH_SIZE}",
        )

    tokenizer, model = _load_model()
    device = next(model.parameters()).device
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    total_tokens = int(encoded["attention_mask"].sum().item())
    encoded = {k: v.to(device) for k, v in encoded.items()}

    try:
        with busy_heartbeat(), _embed_lock, torch.inference_mode():
            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state.float()
            if _use_last_token_pooling:
                pooled = _last_token_pool(token_embeddings, encoded["attention_mask"])
            else:
                attention_mask = (
                    encoded["attention_mask"]
                    .unsqueeze(-1)
                    .expand(token_embeddings.size())
                    .float()
                )
                sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
                sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
            if NORMALIZE:
                pooled = F.normalize(pooled, p=2, dim=1)
            vectors = pooled.cpu().tolist()
    except Exception as err:
        if _is_cuda_oom(err):
            _clear_cuda_cache()
            raise HTTPException(
                status_code=503,
                detail=f"GPU out of memory during embedding computation: {err}",
            ) from err
        raise HTTPException(status_code=500, detail=f"Embedding computation failed: {err}") from err

    use_b64 = (req.encoding_format or "float").strip().lower() == "base64"
    data = []
    for i, vec in enumerate(vectors):
        if use_b64:
            packed = struct.pack(f"<{len(vec)}f", *vec)
            emb_val: Any = base64.b64encode(packed).decode("ascii")
        else:
            emb_val = vec
        data.append(
            {
                "object": "embedding",
                "index": i,
                "embedding": emb_val,
            }
        )

    touch_activity()
    return {
        "object": "list",
        "data": data,
        "model": MODEL_ID,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=REMOTE_PORT, log_level="info")
`;
}

export const embedServeRecipe = defineRecipe({
  spec: {
    id: "embed-serve",
    name: "OpenAI-Compatible Embeddings Server",
    description:
      "Serves OpenAI-compatible /v1/embeddings using pre-installed transformers + torch with attention-masked mean pooling (BERT/XLM-R) or last-token pooling (Qwen3-Embedding) and L2 normalization on T4/L4 GPUs.",
    kind: "service",
    capability: "embeddings",
    gpuPreferences: ["T4", "L4"],
    minVramGb: 4,
    packages: [],
    remotePort: 8097,
    healthPath: "/health",
    defaultIdleTimeoutSec: 600,
    estColdStartSec: 25,
    endpoints: ["/v1/embeddings"],
    paramsSchema: EmbedServeParamsSchema,
  },

  buildBootstrapScript(params, ctx): string {
    assertSafeRemotePort(ctx.remotePort);
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "fastapi", importName: "fastapi" },
      { spec: "uvicorn", importName: "uvicorn" },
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

    const workerPy = buildEmbedWorkerPython(params, port, ctx.idleTimeoutSec);

    return [
      buildColabPreamble(env),
      'pkill -f "/tmp/colab_forge_embed_worker.py" 2>/dev/null || true',
      "cat <<'__COLAB_FORGE_EMBED_EOF__' > /tmp/colab_forge_embed_worker.py",
      workerPy,
      "__COLAB_FORGE_EMBED_EOF__",
      `nohup python3 -u /tmp/colab_forge_embed_worker.py > ${REMOTE_WORKER_LOG_FILE} 2>&1 < /dev/null &`,
      "WORKER_PID=$!",
      `echo "$WORKER_PID" > ${REMOTE_WORKER_PID_FILE}`,
      `echo "colab-forge embed-serve worker started (pid=$WORKER_PID, bind=127.0.0.1:${port})"`,
    ].join("\n");
  },
});
