// recipes/train-sft-lora.ts
//
// Built-in job recipe for QLoRA / LoRA supervised fine-tuning of Hugging Face
// causal language models with TRL SFTTrainer + PEFT.

import {
  type JobMetricPoint,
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

export const TrainSftLoraParamsSchema = z.object({
  model: z.string().min(1).default("Qwen/Qwen2.5-3B-Instruct"),
  dataset: z.string().min(1),
  maxSteps: z.number().int().positive().default(50),
  epochs: z.number().positive().optional(),
  batchSize: z.number().int().positive().default(2),
  gradAccum: z.number().int().positive().default(4),
  learningRate: z.number().positive().default(2e-4),
  loraR: z.number().int().positive().default(16),
  loraAlpha: z.number().int().positive().default(32),
  use4bit: z.boolean().default(true),
  maxSeqLen: z.number().int().positive().default(1024),
  hfToken: z.string().min(1).optional(),
  pushToHub: z.string().min(1).optional(),
});

export type TrainSftLoraParams = z.infer<typeof TrainSftLoraParamsSchema>;

const LOCAL_DATASET_EXT_RE = /\.(jsonl|json|csv)$/i;

export function isLocalDatasetPath(dataset: string): boolean {
  const trimmed = dataset.trim();
  return (
    trimmed.startsWith(".") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("~/") ||
    LOCAL_DATASET_EXT_RE.test(trimmed)
  );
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
  if (step === undefined) {
    return null;
  }

  const result: Partial<JobMetricPoint> & Record<string, unknown> = { step };
  const maxSteps = asFiniteNumber(obj.max_steps ?? obj.maxSteps);
  const loss = asFiniteNumber(obj.loss);
  const lr = asFiniteNumber(obj.lr ?? obj.learning_rate);
  const epoch = asFiniteNumber(obj.epoch);
  const gpuMemGb = asFiniteNumber(obj.gpu_mem_gb ?? obj.gpuMemGb);

  if (maxSteps !== undefined) result.maxSteps = maxSteps;
  if (loss !== undefined) result.loss = loss;
  if (lr !== undefined) result.lr = lr;
  if (epoch !== undefined) result.epoch = epoch;
  if (gpuMemGb !== undefined) result.gpuMemGb = gpuMemGb;

  return result;
}

function buildSftPythonScript(params: TrainSftLoraParams, ctx: RecipeBuildContext): string {
  const localDataset = isLocalDatasetPath(params.dataset);
  const remoteDatasetPath = `${ctx.remoteWorkDir.replace(/\/+$/, "")}/dataset.jsonl`;
  const datasetFormat = params.dataset.toLowerCase().endsWith(".csv") ? "csv" : "json";

  const config = {
    model: params.model,
    dataset: localDataset ? remoteDatasetPath : params.dataset,
    is_local_dataset: localDataset,
    local_dataset_format: datasetFormat,
    max_steps: params.maxSteps,
    epochs: params.epochs ?? null,
    batch_size: params.batchSize,
    grad_accum: params.gradAccum,
    learning_rate: params.learningRate,
    lora_r: params.loraR,
    lora_alpha: params.loraAlpha,
    use_4bit: params.use4bit,
    max_seq_len: params.maxSeqLen,
    push_to_hub: params.pushToHub ?? null,
    output_dir: ctx.remoteOutputDir,
    work_dir: ctx.remoteWorkDir,
  };

  return `import inspect
import json
import os
import time
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

CFG = json.loads(${JSON.stringify(JSON.stringify(config))})

os.makedirs(CFG["output_dir"], exist_ok=True)
os.makedirs(CFG["work_dir"], exist_ok=True)

started_at = time.time()
has_cuda = torch.cuda.is_available()
use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

print(
    json.dumps({
        "event": "init",
        "model": CFG["model"],
        "dataset": CFG["dataset"],
        "cuda": has_cuda,
        "device": torch.cuda.get_device_name(0) if has_cuda else "cpu",
    }),
    flush=True,
)

tokenizer = AutoTokenizer.from_pretrained(CFG["model"], trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_kwargs = {
    "trust_remote_code": True,
    "device_map": "auto" if has_cuda else None,
}
if CFG["use_4bit"] and has_cuda:
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
else:
    model_kwargs["torch_dtype"] = compute_dtype

model = AutoModelForCausalLM.from_pretrained(CFG["model"], **model_kwargs)
model.config.use_cache = False

if CFG["is_local_dataset"]:
    dataset = load_dataset(CFG["local_dataset_format"], data_files=CFG["dataset"], split="train")
else:
    dataset = load_dataset(CFG["dataset"], split="train")

def _normalize_example(example):
    if "messages" in example and isinstance(example["messages"], list):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}
    if "text" in example and isinstance(example["text"], str):
        return {"text": example["text"]}
    if "instruction" in example and "output" in example:
        inp = example.get("input", "")
        prompt = f"{example['instruction']}\\n{inp}".strip()
        return {"text": f"### Instruction:\\n{prompt}\\n\\n### Response:\\n{example['output']}"}
    if "prompt" in example and "completion" in example:
        return {"text": f"{example['prompt']}{example['completion']}"}
    return {"text": json.dumps(example, ensure_ascii=False)}

if "text" not in dataset.column_names and "messages" not in dataset.column_names:
    dataset = dataset.map(_normalize_example, remove_columns=dataset.column_names)

lora_config = LoraConfig(
    r=CFG["lora_r"],
    lora_alpha=CFG["lora_alpha"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

sft_sig = inspect.signature(SFTConfig.__init__).parameters
sft_kwargs = {
    "output_dir": os.path.join(CFG["work_dir"], "checkpoints"),
    "per_device_train_batch_size": CFG["batch_size"],
    "gradient_accumulation_steps": CFG["grad_accum"],
    "learning_rate": CFG["learning_rate"],
    "logging_steps": 1,
    "save_strategy": "no",
    "bf16": use_bf16,
    "fp16": has_cuda and not use_bf16,
    "report_to": [],
    "optim": "paged_adamw_8bit" if (CFG["use_4bit"] and has_cuda) else "adamw_torch",
}
if CFG["epochs"] is not None:
    sft_kwargs["num_train_epochs"] = CFG["epochs"]
else:
    sft_kwargs["max_steps"] = CFG["max_steps"]

if "max_length" in sft_sig:
    sft_kwargs["max_length"] = CFG["max_seq_len"]
elif "max_seq_length" in sft_sig:
    sft_kwargs["max_seq_length"] = CFG["max_seq_len"]
if "dataset_text_field" in sft_sig and "text" in dataset.column_names:
    sft_kwargs["dataset_text_field"] = "text"

training_args = SFTConfig(**sft_kwargs)

step_history = []

class JsonProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        gpu_mem_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 3) if has_cuda else 0.0
        payload = {
            "event": "step",
            "step": int(state.global_step),
            "max_steps": int(state.max_steps or CFG["max_steps"]),
            "gpu_mem_gb": gpu_mem_gb,
        }
        if "loss" in logs:
            payload["loss"] = float(logs["loss"])
        if "learning_rate" in logs:
            payload["lr"] = float(logs["learning_rate"])
        if "epoch" in logs and logs["epoch"] is not None:
            payload["epoch"] = float(logs["epoch"])
        step_history.append(payload)
        print(json.dumps(payload), flush=True)

trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
trainer_kwargs = {
    "model": model,
    "args": training_args,
    "train_dataset": dataset,
    "peft_config": lora_config,
    "callbacks": [JsonProgressCallback()],
}
if "processing_class" in trainer_sig:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = SFTTrainer(**trainer_kwargs)
train_result = trainer.train()

trainer.model.save_pretrained(CFG["output_dir"])
tokenizer.save_pretrained(CFG["output_dir"])

metrics = {
    "model": CFG["model"],
    "dataset": CFG["dataset"],
    "lora_r": CFG["lora_r"],
    "lora_alpha": CFG["lora_alpha"],
    "use_4bit": CFG["use_4bit"],
    "elapsed_sec": round(time.time() - started_at, 2),
    "train_metrics": dict(train_result.metrics) if hasattr(train_result, "metrics") else {},
    "history": step_history,
}
with open(os.path.join(CFG["output_dir"], "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2)

if CFG["push_to_hub"]:
    trainer.model.push_to_hub(CFG["push_to_hub"])
    tokenizer.push_to_hub(CFG["push_to_hub"])

print(json.dumps({"event": "completed", "output_dir": CFG["output_dir"]}), flush=True)
`;
}

export const trainSftLoraRecipe = defineRecipe({
  spec: {
    id: "train-sft-lora",
    name: "SFT LoRA / QLoRA Fine-Tuning",
    description:
      "Fine-tunes a Hugging Face causal LLM with TRL SFTTrainer and PEFT LoRA/QLoRA, streaming live JSON loss metrics and downloading the trained adapter.",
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

  getUploadSpecs(params, ctx): RecipeUploadSpec[] {
    if (!isLocalDatasetPath(params.dataset)) {
      return [];
    }
    const remoteDatasetPath = `${ctx.remoteWorkDir.replace(/\/+$/, "")}/dataset.jsonl`;
    return [
      {
        localPath: params.dataset,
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

    const installSnippet = buildUvInstallMissingSnippet([
      { spec: "trl", importName: "trl" },
      { spec: "bitsandbytes", importName: "bitsandbytes" },
      { spec: "hf_transfer", importName: "hf_transfer" },
    ]);

    return [
      buildColabPreamble(env),
      `mkdir -p ${shellQuote(ctx.remoteWorkDir)} ${shellQuote(ctx.remoteOutputDir)}`,
      installSnippet,
    ]
      .filter(Boolean)
      .join("\n");
  },

  buildRunScript(params, ctx): string {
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
