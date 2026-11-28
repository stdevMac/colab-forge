// recipes/train-sft-lora.ts
//
// Built-in job recipe for QLoRA / LoRA supervised fine-tuning of Hugging Face
// causal language models with TRL SFTTrainer + PEFT, pre-flight JSONL validation,
// and Python 3.13 / PyTorch 2.14 / CUDA 13.0 / transformers 5.x resilience.

import { createReadStream, existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { assertSafeLocalPath } from "../src/core/path-safety.js";
import {
  type GpuTier,
  type JobMetricPoint,
  PreflightValidationError,
  type RecipeBuildContext,
  type RecipeUploadSpec,
  defineRecipe,
  z,
} from "../src/core/recipe-api.js";
import {
  buildColabPreamble,
  buildUvInstallMissingSnippet,
  shellQuote,
} from "./shared/remote-watchdog.js";

export interface CuratedSftModel {
  id: string;
  label: string;
  license: string;
  gated: boolean;
  minVram4bitGb: number;
  minVramBf16Gb: number;
  recommendedGpu: GpuTier;
  note: string;
}

export const CURATED_SFT_MODELS: readonly CuratedSftModel[] = [
  {
    id: "Qwen/Qwen2.5-3B-Instruct",
    label: "Qwen 2.5 3B Instruct (Default)",
    license: "Qwen",
    gated: false,
    minVram4bitGb: 6,
    minVramBf16Gb: 10,
    recommendedGpu: "T4",
    note: "Live-verified default 3B QLoRA base fitting cleanly on T4/L4 (ungated).",
  },
  {
    id: "Qwen/Qwen3-1.7B",
    label: "Qwen 3 1.7B",
    license: "Apache-2.0",
    gated: false,
    minVram4bitGb: 4,
    minVramBf16Gb: 6,
    recommendedGpu: "T4",
    note: "Live-verified modern Qwen3 1.7B base for rapid T4 QLoRA/rsLoRA fine-tuning (Apache-2.0).",
  },
  {
    id: "Qwen/Qwen2.5-0.5B-Instruct",
    label: "Qwen 2.5 0.5B Instruct",
    license: "Apache-2.0",
    gated: false,
    minVram4bitGb: 3,
    minVramBf16Gb: 4,
    recommendedGpu: "T4",
    note: "Live-verified instant smoke-test & edge LoRA baseline for T4 (Apache-2.0, ungated).",
  },
];

export const TrainSftLoraParamsSchema = z.object({
  model: z.string().min(1).default("Qwen/Qwen2.5-3B-Instruct"),
  dataset: z.string().min(1),
  textField: z.string().min(1).optional(),
  maxSteps: z.number().int().positive().default(50),
  epochs: z.number().positive().optional(),
  batchSize: z.number().int().positive().default(2),
  gradAccum: z.number().int().positive().default(4),
  learningRate: z.number().positive().default(2e-4),
  loraR: z.number().int().positive().default(16),
  loraAlpha: z.number().int().positive().default(32),
  useRslora: z.boolean().default(false),
  neftuneNoiseAlpha: z.number().min(0).max(20).optional(),
  use4bit: z.boolean().default(true),
  maxSeqLen: z.number().int().positive().default(1024),
  trustRemoteCode: z.boolean().default(false),
  hfToken: z.string().min(1).optional(),
  resumeFromCheckpoint: z.union([z.boolean(), z.string().min(1)]).optional(),
  saveCheckpoints: z.boolean().optional(),
  pushToHub: z.union([z.boolean(), z.string().min(1)]).default(false),
  hubModelId: z.string().min(1).optional(),
});

export type TrainSftLoraParams = z.infer<typeof TrainSftLoraParamsSchema>;

export type JsonlDatasetFormat =
  | "text"
  | "messages"
  | "instruction"
  | "prompt_completion"
  | "mixed";

export interface JsonlValidationResult {
  lineCount: number;
  format: JsonlDatasetFormat;
}

const MAX_LOCAL_DATASET_BYTES = 500 * 1024 * 1024;
const MAX_WHOLE_JSON_PARSE_BYTES = 50 * 1024 * 1024;
const LOCAL_DATASET_EXT_RE = /\.(jsonl|json|csv)$/i;
const resolvedSftDatasetPaths = new WeakMap<object, string>();

export function assertTrustRemoteCodeAllowed(trustRemoteCode: boolean): void {
  if (trustRemoteCode && process.env.COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE !== "1") {
    throw new PreflightValidationError(
      "trustRemoteCode=true is disabled by default for security. Set COLAB_FORGE_ALLOW_TRUST_REMOTE_CODE=1 on the server to explicitly opt in.",
    );
  }
}

function resolveRemoteDatasetPath(dataset: string, remoteWorkDir: string): string {
  const filename = dataset.trim().toLowerCase().endsWith(".csv") ? "dataset.csv" : "dataset.jsonl";
  return `${remoteWorkDir.replace(/\/+$/, "")}/${filename}`;
}

export function expandHomePath(filePath: string): string {
  const trimmed = filePath.trim();
  if (trimmed === "~") {
    return os.homedir();
  }
  if (trimmed.startsWith("~/")) {
    return path.join(os.homedir(), trimmed.slice(2));
  }
  return trimmed;
}

export function isLocalDatasetPath(dataset: string): boolean {
  const trimmed = dataset.trim();
  if (
    trimmed.startsWith(".") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("~") ||
    LOCAL_DATASET_EXT_RE.test(trimmed)
  ) {
    return true;
  }
  return existsSync(expandHomePath(trimmed));
}

type SingleRecordFormat = "text" | "messages" | "instruction" | "prompt_completion";

function classifyJsonlRecord(
  record: Record<string, unknown>,
  textField?: string,
): SingleRecordFormat | null {
  if (textField) {
    const customVal = record[textField];
    if (typeof customVal === "string" && customVal.trim().length > 0) {
      return "text";
    }
    return null;
  }

  if (typeof record.text === "string" && record.text.trim().length > 0) {
    return "text";
  }

  if (Array.isArray(record.messages) && record.messages.length > 0) {
    const validMessages = record.messages.every((entry) => {
      if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
        return false;
      }
      const msg = entry as Record<string, unknown>;
      return (
        typeof msg.role === "string" &&
        msg.role.trim().length > 0 &&
        typeof msg.content === "string"
      );
    });
    if (validMessages) {
      return "messages";
    }
  }

  if (typeof record.instruction === "string" && typeof record.output === "string") {
    return "instruction";
  }

  if (typeof record.prompt === "string" && typeof record.completion === "string") {
    return "prompt_completion";
  }

  return null;
}

function expectedFieldsHint(textField?: string): string {
  if (textField) {
    return `a non-empty "${textField}" string`;
  }
  return 'a non-empty "text" string, a non-empty "messages" array of {role, content}, "instruction" and "output" strings, or "prompt" and "completion" strings';
}

function validateParsedRecordsArray(
  records: unknown[],
  filePath: string,
  textField?: string,
): JsonlValidationResult {
  if (records.length === 0) {
    throw new PreflightValidationError(`Dataset file is empty: "${filePath}"`);
  }

  const formats = new Set<SingleRecordFormat>();
  for (let i = 0; i < records.length; i += 1) {
    const item = records[i];
    const entryNum = i + 1;
    if (typeof item !== "object" || item === null || Array.isArray(item)) {
      throw new PreflightValidationError(
        `Invalid dataset entry #${entryNum} of "${filePath}": expected a JSON object.`,
      );
    }
    const kind = classifyJsonlRecord(item as Record<string, unknown>, textField);
    if (!kind) {
      throw new PreflightValidationError(
        `Invalid dataset fields in entry #${entryNum} of "${filePath}": expected ${expectedFieldsHint(textField)}.`,
      );
    }
    formats.add(kind);
  }

  const format: JsonlDatasetFormat =
    formats.size === 1 ? ([...formats][0] as SingleRecordFormat) : "mixed";
  return { lineCount: records.length, format };
}

async function streamValidateJsonlFile(
  realPath: string,
  displayPath: string,
  textField?: string,
): Promise<JsonlValidationResult> {
  const stream = createReadStream(realPath, { encoding: "utf8" });
  const rl = createInterface({ input: stream, crlfDelay: Number.POSITIVE_INFINITY });
  let lineNum = 0;
  let lineCount = 0;
  const formats = new Set<SingleRecordFormat>();

  try {
    for await (const rawLine of rl) {
      lineNum += 1;
      const trimmed = rawLine.trim();
      if (!trimmed) {
        continue;
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        throw new PreflightValidationError(
          `Invalid JSON on line ${lineNum} of "${displayPath}": ${err instanceof Error ? err.message : String(err)}`,
        );
      }

      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        throw new PreflightValidationError(
          `Invalid dataset entry on line ${lineNum} of "${displayPath}": expected a JSON object.`,
        );
      }

      const kind = classifyJsonlRecord(parsed as Record<string, unknown>, textField);
      if (!kind) {
        throw new PreflightValidationError(
          `Invalid dataset fields on line ${lineNum} of "${displayPath}": expected ${expectedFieldsHint(textField)}.`,
        );
      }

      formats.add(kind);
      lineCount += 1;
    }
  } catch (err) {
    if (err instanceof PreflightValidationError) {
      throw err;
    }
    throw new PreflightValidationError(
      `Cannot read dataset file "${displayPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  } finally {
    rl.close();
    stream.destroy();
  }

  if (lineCount === 0) {
    throw new PreflightValidationError(`Dataset file is empty: "${displayPath}"`);
  }

  const format: JsonlDatasetFormat =
    formats.size === 1 ? ([...formats][0] as SingleRecordFormat) : "mixed";

  return { lineCount, format };
}

async function streamValidateCsvFile(
  realPath: string,
  displayPath: string,
  textField?: string,
): Promise<{ lineCount: number }> {
  const stream = createReadStream(realPath, { encoding: "utf8" });
  const rl = createInterface({ input: stream, crlfDelay: Number.POSITIVE_INFINITY });
  let headerLine: string | null = null;
  let dataRows = 0;

  try {
    for await (const rawLine of rl) {
      const trimmed = rawLine.trim();
      if (!trimmed) continue;
      if (headerLine === null) {
        headerLine = trimmed;
      } else {
        dataRows += 1;
      }
    }
  } catch (err) {
    throw new PreflightValidationError(
      `Cannot read dataset file "${displayPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  } finally {
    rl.close();
    stream.destroy();
  }

  if (headerLine === null) {
    throw new PreflightValidationError(`Dataset file is empty: "${displayPath}"`);
  }
  if (dataRows < 1) {
    throw new PreflightValidationError(
      `Dataset CSV file contains only a header row and no data rows: "${displayPath}"`,
    );
  }
  if (textField) {
    const headers = headerLine.split(",").map((col) => col.trim().replace(/^"(.*)"$/, "$1"));
    if (!headers.includes(textField)) {
      throw new PreflightValidationError(
        `Dataset CSV file "${displayPath}" does not contain requested textField "${textField}" in header.`,
      );
    }
  }
  return { lineCount: dataRows };
}

/**
 * Validates a local JSONL or JSON array dataset file before provisioning any GPU.
 * Streams JSONL files line-by-line via readline to avoid loading 500 MB files into RAM.
 * Throws PreflightValidationError (HTTP 400 / PREFLIGHT_FAILED) on any issue.
 */
export async function validateJsonlDataset(
  filePath: string,
  opts?: { textField?: string },
): Promise<JsonlValidationResult> {
  const expanded = expandHomePath(filePath);
  const safePath = await assertSafeLocalPath(expanded, {
    kind: "file",
    maxBytes: MAX_LOCAL_DATASET_BYTES,
    label: "Dataset",
  });

  if (safePath.sizeBytes === 0) {
    throw new PreflightValidationError(`Dataset file is empty: "${filePath}"`);
  }

  const isJsonExt = filePath.trim().toLowerCase().endsWith(".json");
  if (isJsonExt && (safePath.sizeBytes ?? 0) <= MAX_WHOLE_JSON_PARSE_BYTES) {
    let content: string;
    try {
      content = await readFile(safePath.realPath, "utf8");
    } catch (err) {
      throw new PreflightValidationError(
        `Cannot read dataset file "${filePath}": ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    const trimmedAll = content.trim();
    if (!trimmedAll) {
      throw new PreflightValidationError(`Dataset file is empty: "${filePath}"`);
    }

    try {
      const parsedWhole: unknown = JSON.parse(trimmedAll);
      if (Array.isArray(parsedWhole)) {
        return validateParsedRecordsArray(parsedWhole, filePath, opts?.textField);
      }
      if (typeof parsedWhole === "object" && parsedWhole !== null) {
        return validateParsedRecordsArray([parsedWhole], filePath, opts?.textField);
      }
      throw new PreflightValidationError(
        `Invalid JSON dataset "${filePath}": expected a JSON array of objects or JSONL.`,
      );
    } catch (err) {
      if (err instanceof PreflightValidationError) {
        throw err;
      }
      // Fall through to streaming JSONL line-by-line parsing if someone stored JSONL with a .json extension.
    }
  }

  return streamValidateJsonlFile(safePath.realPath, filePath, opts?.textField);
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function parseSftLoraProgressLine(
  line: string,
): (Partial<JobMetricPoint> & Record<string, unknown>) | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
    return null;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return null;
  }

  const obj = parsed as Record<string, unknown>;
  if (obj.event !== "step") {
    return null;
  }

  const step = asFiniteNumber(obj.step);
  const loss = asFiniteNumber(obj.loss);
  if (step === undefined || loss === undefined) {
    return null;
  }

  const result: Partial<JobMetricPoint> & Record<string, unknown> = { step, loss };
  const maxSteps = asFiniteNumber(obj.max_steps ?? obj.maxSteps);
  const lr = asFiniteNumber(obj.lr ?? obj.learning_rate);
  const epoch = asFiniteNumber(obj.epoch);
  const gpuMemGb = asFiniteNumber(obj.gpu_mem_gb ?? obj.gpuMemGb);

  if (maxSteps !== undefined) result.maxSteps = maxSteps;
  if (lr !== undefined) result.lr = lr;
  if (epoch !== undefined) result.epoch = epoch;
  if (gpuMemGb !== undefined) result.gpuMemGb = gpuMemGb;

  return result;
}

function resolvePushToHubConfig(params: TrainSftLoraParams): {
  pushToHub: boolean;
  hubModelId: string | null;
} {
  if (typeof params.pushToHub === "string") {
    return {
      pushToHub: true,
      hubModelId: params.hubModelId ?? params.pushToHub,
    };
  }
  return {
    pushToHub: Boolean(params.pushToHub),
    hubModelId: params.hubModelId ?? null,
  };
}

function buildSftPythonScript(params: TrainSftLoraParams, ctx: RecipeBuildContext): string {
  const localDataset = isLocalDatasetPath(params.dataset);
  const remoteDatasetPath = resolveRemoteDatasetPath(params.dataset, ctx.remoteWorkDir);
  const datasetFormat = params.dataset.trim().toLowerCase().endsWith(".csv") ? "csv" : "json";
  const hubCfg = resolvePushToHubConfig(params);

  const config = {
    model: params.model,
    dataset: localDataset ? remoteDatasetPath : params.dataset,
    is_local_dataset: localDataset,
    local_dataset_format: datasetFormat,
    text_field: params.textField ?? null,
    max_steps: params.maxSteps,
    epochs: params.epochs ?? null,
    batch_size: params.batchSize,
    grad_accum: params.gradAccum,
    learning_rate: params.learningRate,
    lora_r: params.loraR,
    lora_alpha: params.loraAlpha,
    use_rslora: params.useRslora,
    neftune_noise_alpha: params.neftuneNoiseAlpha ?? null,
    use_4bit: params.use4bit,
    max_seq_len: params.maxSeqLen,
    trust_remote_code: params.trustRemoteCode,
    resume_from_checkpoint: params.resumeFromCheckpoint ?? null,
    save_checkpoints: params.saveCheckpoints ?? false,
    push_to_hub: hubCfg.pushToHub,
    hub_model_id: hubCfg.hubModelId,
    output_dir: ctx.remoteOutputDir,
    work_dir: ctx.remoteWorkDir,
  };

  return `import glob
import inspect
import json
import os
import sys
import time
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer

CFG = json.loads(${JSON.stringify(JSON.stringify(config))})

os.makedirs(CFG["output_dir"], exist_ok=True)
os.makedirs(CFG["work_dir"], exist_ok=True)
adapter_dir = os.path.join(CFG["output_dir"], "adapter")
os.makedirs(adapter_dir, exist_ok=True)
checkpoints_dir = os.path.join(CFG["work_dir"], "checkpoints")
os.makedirs(checkpoints_dir, exist_ok=True)

started_at = time.time()
has_cuda = torch.cuda.is_available()
use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)
hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

print(
    json.dumps({
        "event": "init",
        "model": CFG["model"],
        "dataset": CFG["dataset"],
        "cuda": has_cuda,
        "device": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "dtype": str(compute_dtype),
        "requested_4bit": CFG["use_4bit"],
    }),
    flush=True,
)


def _get_param_names(callable_obj) -> set[str]:
    try:
        return set(inspect.signature(callable_obj).parameters.keys())
    except (TypeError, ValueError):
        return set()


def _supports_var_keyword(callable_obj) -> bool:
    try:
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(callable_obj).parameters.values()
        )
    except (TypeError, ValueError):
        return True


def _apply_dtype_kwarg(target_kwargs: dict, callable_obj, dtype_val) -> None:
    params = _get_param_names(callable_obj)
    if "dtype" in params:
        target_kwargs["dtype"] = dtype_val
    else:
        target_kwargs["torch_dtype"] = dtype_val


trust_remote_code = bool(CFG.get("trust_remote_code", False))
tok_kwargs = {"trust_remote_code": trust_remote_code}
if hf_token:
    tok_kwargs["token"] = hf_token
tokenizer = AutoTokenizer.from_pretrained(CFG["model"], **tok_kwargs)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model_kwargs = {
    "trust_remote_code": trust_remote_code,
    "device_map": "auto" if has_cuda else None,
}
if hf_token:
    base_model_kwargs["token"] = hf_token

active_4bit = False
fallback_reason = None
model = None

if CFG["use_4bit"] and has_cuda:
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        quant_kwargs = dict(base_model_kwargs)
        quant_kwargs["quantization_config"] = bnb_config
        _apply_dtype_kwarg(quant_kwargs, AutoModelForCausalLM.from_pretrained, compute_dtype)
        try:
            model = AutoModelForCausalLM.from_pretrained(CFG["model"], **quant_kwargs)
        except TypeError:
            quant_kwargs.pop("dtype", None)
            quant_kwargs["torch_dtype"] = compute_dtype
            model = AutoModelForCausalLM.from_pretrained(CFG["model"], **quant_kwargs)
        active_4bit = True
    except Exception as bnb_err:
        fallback_reason = f"4-bit QLoRA unavailable ({bnb_err}); falling back to {compute_dtype} LoRA"
        print(
            json.dumps({"event": "warning", "message": fallback_reason}),
            flush=True,
        )
        print(f"[colab-forge] WARNING: {fallback_reason}", file=sys.stderr, flush=True)
        if has_cuda:
            torch.cuda.empty_cache()

if model is None:
    dense_kwargs = dict(base_model_kwargs)
    _apply_dtype_kwarg(dense_kwargs, AutoModelForCausalLM.from_pretrained, compute_dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(CFG["model"], **dense_kwargs)
    except TypeError:
        dense_kwargs.pop("dtype", None)
        dense_kwargs["torch_dtype"] = compute_dtype
        model = AutoModelForCausalLM.from_pretrained(CFG["model"], **dense_kwargs)

model.config.use_cache = False

if active_4bit:
    try:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    except Exception as prep_err:
        print(
            f"[colab-forge] WARNING: prepare_model_for_kbit_training skipped ({prep_err})",
            file=sys.stderr,
            flush=True,
        )
elif has_cuda and hasattr(model, "enable_input_require_grads"):
    try:
        model.enable_input_require_grads()
    except Exception:
        pass

if has_cuda and not use_bf16:
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32 if param.requires_grad else torch.float16)
    for buf in model.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)

if CFG["is_local_dataset"]:
    dataset = load_dataset(CFG["local_dataset_format"], data_files=CFG["dataset"], split="train")
else:
    ds_kwargs = {"token": hf_token} if hf_token else {}
    try:
        dataset = load_dataset(CFG["dataset"], split="train", **ds_kwargs)
    except ValueError:
        ds_dict = load_dataset(CFG["dataset"], **ds_kwargs)
        if hasattr(ds_dict, "keys"):
            available_splits = list(ds_dict.keys())
            if not available_splits:
                raise RuntimeError(f"Dataset {CFG['dataset']} contains no splits")
            first_split = available_splits[0]
            print(
                json.dumps({
                    "event": "info",
                    "message": f"Dataset lacks 'train' split; using split '{first_split}'",
                }),
                flush=True,
            )
            dataset = ds_dict[first_split]
        else:
            dataset = ds_dict


custom_text_field = CFG.get("text_field")


def _format_record_to_text(example: dict) -> str:
    if custom_text_field and custom_text_field in example and example[custom_text_field] is not None:
        return str(example[custom_text_field])
    if "messages" in example and isinstance(example["messages"], list):
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return "\\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in example["messages"]
        )
    if "text" in example and isinstance(example["text"], str):
        return example["text"]
    if "instruction" in example and "output" in example:
        inp = example.get("input", "")
        prompt = f"{example['instruction']}\\n{inp}".strip()
        return f"### Instruction:\\n{prompt}\\n\\n### Response:\\n{example['output']}"
    if "prompt" in example and "completion" in example:
        return f"{example['prompt']}{example['completion']}"
    return json.dumps(example, ensure_ascii=False)


def _normalize_example(example):
    return {"text": _format_record_to_text(example)}


if "text" not in dataset.column_names or (custom_text_field and custom_text_field != "text"):
    dataset = dataset.map(_normalize_example, remove_columns=dataset.column_names)

lora_kwargs = {
    "r": CFG["lora_r"],
    "lora_alpha": CFG["lora_alpha"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": "all-linear",
}
if CFG.get("use_rslora") and "use_rslora" in _get_param_names(LoraConfig.__init__):
    lora_kwargs["use_rslora"] = True
lora_config = LoraConfig(**lora_kwargs)

sft_sig = _get_param_names(SFTConfig.__init__) | _get_param_names(TrainingArguments.__init__)
sft_accepts_var_kw = _supports_var_keyword(SFTConfig.__init__) and _supports_var_keyword(
    TrainingArguments.__init__
)

should_save_checkpoints = bool(CFG.get("resume_from_checkpoint")) or bool(
    CFG.get("save_checkpoints")
)
sft_kwargs = {
    "output_dir": checkpoints_dir,
    "per_device_train_batch_size": CFG["batch_size"],
    "gradient_accumulation_steps": CFG["grad_accum"],
    "learning_rate": CFG["learning_rate"],
    "logging_steps": 1,
    "save_strategy": "steps" if should_save_checkpoints else "no",
    "bf16": use_bf16,
    "fp16": has_cuda and not use_bf16,
    "gradient_checkpointing": True,
    "report_to": [],
    "optim": "paged_adamw_8bit" if active_4bit else "adamw_torch",
}
if "gradient_checkpointing_kwargs" in sft_sig:
    sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
if "disable_tqdm" in sft_sig:
    sft_kwargs["disable_tqdm"] = True
if (
    CFG.get("neftune_noise_alpha") is not None
    and float(CFG["neftune_noise_alpha"]) > 0
    and "neftune_noise_alpha" in sft_sig
):
    sft_kwargs["neftune_noise_alpha"] = float(CFG["neftune_noise_alpha"])
if should_save_checkpoints:
    sft_kwargs["save_steps"] = max(10, int(CFG["max_steps"]) // 2)

if CFG["epochs"] is not None:
    sft_kwargs["num_train_epochs"] = CFG["epochs"]
else:
    sft_kwargs["max_steps"] = CFG["max_steps"]

if "eval_strategy" in sft_sig:
    sft_kwargs["eval_strategy"] = "no"
elif "evaluation_strategy" in sft_sig:
    sft_kwargs["evaluation_strategy"] = "no"

if "max_length" in sft_sig:
    sft_kwargs["max_length"] = CFG["max_seq_len"]
elif "max_seq_length" in sft_sig:
    sft_kwargs["max_seq_length"] = CFG["max_seq_len"]

dataset_text_field_on_config = "dataset_text_field" in sft_sig
if dataset_text_field_on_config and "text" in dataset.column_names:
    sft_kwargs["dataset_text_field"] = "text"

if not sft_accepts_var_kw:
    sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_sig}

training_args = SFTConfig(**sft_kwargs)

step_history = []


class JsonProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        gpu_mem_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 3) if has_cuda else 0.0
        payload = {
            "event": "step",
            "step": int(state.global_step),
            "max_steps": int(state.max_steps or CFG["max_steps"]),
            "gpu_mem_gb": gpu_mem_gb,
            "loss": float(logs["loss"]),
        }
        if "learning_rate" in logs:
            payload["lr"] = float(logs["learning_rate"])
        if "epoch" in logs and logs["epoch"] is not None:
            payload["epoch"] = float(logs["epoch"])
        step_history.append(payload)
        print(json.dumps(payload), flush=True)


trainer_sig = _get_param_names(SFTTrainer.__init__)
trainer_kwargs = {
    "model": model,
    "args": training_args,
    "train_dataset": dataset,
    "peft_config": lora_config,
    "callbacks": [JsonProgressCallback()],
}

if "processing_class" in trainer_sig:
    trainer_kwargs["processing_class"] = tokenizer
elif "tokenizer" in trainer_sig:
    trainer_kwargs["tokenizer"] = tokenizer

if not dataset_text_field_on_config:
    if "dataset_text_field" in trainer_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    elif "formatting_func" in trainer_sig:
        trainer_kwargs["formatting_func"] = lambda ex: ex["text"]

if "max_seq_length" in trainer_sig and "max_length" not in sft_sig and "max_seq_length" not in sft_sig:
    trainer_kwargs["max_seq_length"] = CFG["max_seq_len"]

trainer = SFTTrainer(**trainer_kwargs)

if has_cuda and not use_bf16:
    for param in trainer.model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
        elif not param.requires_grad and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)

resume_arg = CFG["resume_from_checkpoint"]
if resume_arg is True:
    existing_ckpts = sorted(glob.glob(os.path.join(checkpoints_dir, "checkpoint-*")))
    if existing_ckpts:
        train_result = trainer.train(resume_from_checkpoint=True)
    else:
        print(
            json.dumps({
                "event": "info",
                "message": "resume_from_checkpoint=True requested but no local checkpoint found; starting fresh",
            }),
            flush=True,
        )
        train_result = trainer.train()
elif isinstance(resume_arg, str) and resume_arg.strip():
    train_result = trainer.train(resume_from_checkpoint=resume_arg.strip())
else:
    train_result = trainer.train()

trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)

metrics = {
    "model": CFG["model"],
    "dataset": CFG["dataset"],
    "lora_r": CFG["lora_r"],
    "lora_alpha": CFG["lora_alpha"],
    "use_4bit_requested": CFG["use_4bit"],
    "use_4bit_active": active_4bit,
    "fallback_reason": fallback_reason,
    "adapter_dir": adapter_dir,
    "elapsed_sec": round(time.time() - started_at, 2),
    "train_metrics": dict(train_result.metrics) if hasattr(train_result, "metrics") else {},
    "history": step_history,
}
with open(os.path.join(CFG["output_dir"], "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2)

if CFG["push_to_hub"]:
    target_repo = CFG["hub_model_id"] or f"{CFG['model'].split('/')[-1]}-lora"
    push_kwargs = {"token": hf_token} if hf_token else {}
    trainer.model.push_to_hub(target_repo, **push_kwargs)
    tokenizer.push_to_hub(target_repo, **push_kwargs)
    print(json.dumps({"event": "pushed_to_hub", "repo_id": target_repo}), flush=True)

print(
    json.dumps({
        "event": "completed",
        "output_dir": CFG["output_dir"],
        "adapter_dir": adapter_dir,
    }),
    flush=True,
)
`;
}

export const trainSftLoraRecipe = defineRecipe({
  spec: {
    id: "train-sft-lora",
    name: "SFT LoRA / QLoRA Fine-Tuning",
    description:
      "Fine-tunes a Hugging Face causal LLM with TRL SFTTrainer and PEFT LoRA/QLoRA, pre-flight dataset validation, streaming live JSON loss metrics, and downloading the trained adapter.",
    kind: "job",
    capability: "training",
    gpuPreferences: ["L4", "A100", "G4", "T4"],
    minVramGb: 15,
    packages: ["trl", "bitsandbytes", "hf_transfer"],
    defaultIdleTimeoutSec: 0,
    estColdStartSec: 45,
    paramsSchema: TrainSftLoraParamsSchema,
  },
  remoteOutputDir: "/content/output",

  async preflight(params): Promise<void> {
    assertTrustRemoteCodeAllowed(params.trustRemoteCode);

    if (!isLocalDatasetPath(params.dataset)) {
      return;
    }

    const expanded = expandHomePath(params.dataset);
    const safePath = await assertSafeLocalPath(expanded, {
      kind: "file",
      maxBytes: MAX_LOCAL_DATASET_BYTES,
      label: "Dataset",
    });

    if (params.dataset.trim().toLowerCase().endsWith(".csv")) {
      await streamValidateCsvFile(safePath.realPath, params.dataset, params.textField);
      resolvedSftDatasetPaths.set(params, safePath.realPath);
      return;
    }

    await validateJsonlDataset(params.dataset, {
      ...(params.textField ? { textField: params.textField } : {}),
    });
    resolvedSftDatasetPaths.set(params, safePath.realPath);
  },

  getUploadSpecs(params, ctx): RecipeUploadSpec[] {
    if (!isLocalDatasetPath(params.dataset)) {
      return [];
    }
    const remoteDatasetPath = resolveRemoteDatasetPath(params.dataset, ctx.remoteWorkDir);
    const preflightedRealPath = resolvedSftDatasetPaths.get(params);
    const localPath =
      preflightedRealPath ??
      (params.dataset.trim().startsWith("~") ? expandHomePath(params.dataset) : params.dataset);
    return [
      {
        localPath,
        remotePath: remoteDatasetPath,
      },
    ];
  },

  buildBootstrapScript(params, ctx): string {
    const env: Record<string, string> = { ...(ctx.env ?? {}) };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const coreInstallSnippet = buildUvInstallMissingSnippet([
      { spec: "trl", importName: "trl" },
      { spec: "hf_transfer", importName: "hf_transfer" },
    ]);

    return [
      buildColabPreamble(env),
      `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)}`,
      coreInstallSnippet,
      "if ! python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"bitsandbytes\") else 1)' 2>/dev/null; then",
      "  uv pip install --system --quiet 'bitsandbytes' || echo '[colab-forge] WARNING: bitsandbytes install failed; will fall back to bf16/fp16 LoRA' >&2",
      "fi",
    ]
      .filter(Boolean)
      .join("\n");
  },

  buildRunScript(params, ctx): string {
    assertTrustRemoteCodeAllowed(params.trustRemoteCode);
    const env: Record<string, string> = {
      ...(ctx.env ?? {}),
      PYTHONUNBUFFERED: "1",
      COLAB_FORGE_OUTPUT_DIR: ctx.remoteOutputDir,
    };
    if (params.hfToken) {
      env.HF_TOKEN = params.hfToken;
      env.HUGGING_FACE_HUB_TOKEN = params.hfToken;
    }

    const pyScript = buildSftPythonScript(params, ctx);

    return [
      buildColabPreamble(env),
      `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)}`,
      "cat <<'__COLAB_FORGE_SFT_EOF__' > /tmp/colab_forge_sft_lora.py",
      pyScript,
      "__COLAB_FORGE_SFT_EOF__",
      "python3 -u /tmp/colab_forge_sft_lora.py",
    ].join("\n");
  },

  parseProgressLine: parseSftLoraProgressLine,
});
