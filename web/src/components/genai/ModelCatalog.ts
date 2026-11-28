import type { SessionRecord } from "../../api";
import type { ForgeSelectOption } from "../ForgeSelect";

export type GenAiSubTab =
  | "image"
  | "music"
  | "video"
  | "vision"
  | "tts"
  | "stt"
  | "embeddings"
  | "chat";
export type GenAiTab = GenAiSubTab;

export interface GalleryItem {
  id: string;
  prompt: string;
  src: string;
  localPath?: string;
}

export interface ModelFormulaOption {
  id: string;
  label: string;
  gating: "ungated" | "gated";
  abliterated?: boolean;
  gpu: string;
  vram: string;
  formula: string;
  group?: string;
  tag?: string;
  tagTone?: ForgeSelectOption["tagTone"];
}

export type NonEmptyModels<T = ModelFormulaOption> = readonly [T, ...T[]];

/* ============================================================================
   1. Voice TTS — 2 Live-Verified Engines & 11 Voices Across 4 Verified Languages
   ============================================================================ */

export interface KokoroVoiceOption {
  id: string;
  name: string;
  meta: string;
  language: string;
  gender: "Female" | "Male";
}

export const TTS_MODELS: NonEmptyModels = [
  {
    id: "hexgrad/Kokoro-82M",
    label: "Kokoro-82M",
    gating: "ungated",
    gpu: "CPU / T4",
    vram: "2 GB VRAM",
    formula: "82M · 24 kHz WAV · EN, ES, JA & ZH live-verified",
    tag: "Verified · Fast",
    tagTone: "ok",
  },
  {
    id: "suno/bark-small",
    label: "Bark Small",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "24 kHz WAV · Expressive speech, laughter & SFX",
    tag: "Expressive + SFX",
    tagTone: "neutral",
  },
];

export const KOKORO_VOICES: readonly KokoroVoiceOption[] = [
  // US English
  {
    id: "af_heart",
    name: "Heart",
    meta: "Warm · Expressive default",
    language: "US English",
    gender: "Female",
  },
  {
    id: "af_bella",
    name: "Bella",
    meta: "Crisp · Studio narration",
    language: "US English",
    gender: "Female",
  },
  {
    id: "af_nova",
    name: "Nova",
    meta: "Bright · Conversational",
    language: "US English",
    gender: "Female",
  },
  {
    id: "am_adam",
    name: "Adam",
    meta: "Clear · Balanced baritone",
    language: "US English",
    gender: "Male",
  },
  {
    id: "am_michael",
    name: "Michael",
    meta: "Deep · Broadcast anchor",
    language: "US English",
    gender: "Male",
  },
  // UK English
  {
    id: "bf_emma",
    name: "Emma",
    meta: "Natural · British RP",
    language: "UK English",
    gender: "Female",
  },
  {
    id: "bm_george",
    name: "George",
    meta: "Warm · Classic British",
    language: "UK English",
    gender: "Male",
  },
  // Spanish
  { id: "ef_dora", name: "Dora", meta: "Natural · Español", language: "Spanish", gender: "Female" },
  { id: "em_alex", name: "Alex", meta: "Clear · Español", language: "Spanish", gender: "Male" },
  // Japanese
  {
    id: "jf_alpha",
    name: "Alpha",
    meta: "Natural · 日本語",
    language: "Japanese",
    gender: "Female",
  },
  // Mandarin
  {
    id: "zf_xiaoxiao",
    name: "Xiaoxiao",
    meta: "Natural · 普通话",
    language: "Mandarin",
    gender: "Female",
  },
];

export const VOICE_OPTIONS = KOKORO_VOICES;

/* ============================================================================
   2. Speech-to-Text — 3 Live-Verified ASR Models
   ============================================================================ */

export const STT_MODELS: NonEmptyModels = [
  {
    id: "large-v3-turbo",
    label: "Whisper Large v3 Turbo",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "809M · 6× faster · 99 languages (Recommended default)",
    tag: "Fast · Default",
    tagTone: "ok",
  },
  {
    id: "nvidia/parakeet-tdt-0.6b-v3",
    label: "NVIDIA Parakeet TDT 0.6B v3",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "630M · Blazing fast · 25 European languages + timestamps",
    tag: "Top 2026",
    tagTone: "accent",
  },
  {
    id: "small",
    label: "Whisper Small",
    gating: "ungated",
    gpu: "CPU / T4",
    vram: "2 GB VRAM",
    formula: "244M · Ultra-light multilingual fallback",
    tag: "Light",
    tagTone: "neutral",
  },
];

/* ============================================================================
   3. Image Generation — 3 Live-Verified Models
   ============================================================================ */

export const IMAGE_MODELS: NonEmptyModels = [
  {
    id: "Tongyi-MAI/Z-Image-Turbo",
    label: "Z-Image-Turbo",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "16 GB VRAM",
    formula: "9 steps · 6B DiT · High-detail photorealism default",
    group: "Live-Verified · L4+",
    tag: "Default · Ungated",
    tagTone: "ok",
  },
  {
    id: "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
    label: "Sana Sprint 1.6B (1024px)",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "16 GB VRAM",
    formula: "2 steps · bf16 · 1024×1024 ultra-fast Linear DiT",
    group: "Live-Verified · L4+",
    tag: "Fast · 2 steps",
    tagTone: "ok",
  },
  {
    id: "stabilityai/sdxl-turbo",
    label: "SDXL-Turbo",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "8 GB VRAM",
    formula: "4 steps · Instant T4 / 12.7 GB RAM compatible",
    group: "Live-Verified · T4+",
    tag: "Fast · T4",
    tagTone: "ok",
  },
];

/* ============================================================================
   4. Music Generation — 3 Live-Verified Audio Models
   ============================================================================ */

export const MUSIC_GENRE_CHIPS = [
  {
    label: "Lo-Fi Beats",
    prompt:
      "Chill lo-fi hip-hop beats with warm vinyl crackle, mellow Rhodes electric piano, and soft boom-bap drums",
  },
  {
    label: "Cyberpunk Synthwave",
    prompt:
      "Driving 1980s cyberpunk synthwave with pulsing analog bassline, neon arpeggios, and punchy gated reverb drums",
  },
  {
    label: "Cinematic Strings",
    prompt:
      "Sweeping cinematic orchestral strings building into an emotional film score crescendo with warm brass",
  },
  {
    label: "Warm Acoustic",
    prompt:
      "Intimate warm acoustic fingerstyle guitar with soft upright bass and gentle brushed percussion",
  },
] as const;

export const MUSIC_MODELS: NonEmptyModels = [
  {
    id: "facebook/musicgen-stereo-small",
    label: "MusicGen Stereo Small",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "5 GB VRAM",
    formula: "300M · True 32 kHz Stereo WAV · Default",
    tag: "Stereo 32kHz",
    tagTone: "ok",
  },
  {
    id: "facebook/musicgen-small",
    label: "MusicGen Small",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "300M · 32 kHz Mono WAV · Ultra-fast",
    tag: "Mono · Fast",
    tagTone: "neutral",
  },
  {
    id: "cvssp/audioldm2-music",
    label: "AudioLDM 2 Music",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "6 GB VRAM",
    formula: "350M · Diffusers AudioLDM2 · 16 kHz Music & SFX",
    tag: "Diffusion",
    tagTone: "accent",
  },
];

/* ============================================================================
   5. Video Generation — 2 Live-Verified Video Models
   ============================================================================ */

export const VIDEO_RESOLUTIONS = ["512x320", "640x384", "512x512", "768x512", "832x480"] as const;
export const VIDEO_FRAME_COUNTS = [17, 25, 41, 49] as const;

export interface VideoModelFormulaOption extends ModelFormulaOption {
  defaultResolution: (typeof VIDEO_RESOLUTIONS)[number];
  defaultFrames: (typeof VIDEO_FRAME_COUNTS)[number];
  defaultSteps: number;
}

export const VIDEO_MODELS: NonEmptyModels<VideoModelFormulaOption> = [
  {
    id: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    label: "Wan 2.1 1.3B",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "10 GB VRAM",
    formula: "28 steps · Diffusers WanPipeline · H.264 MP4",
    tag: "Default · Ungated",
    tagTone: "ok",
    defaultResolution: "832x480",
    defaultFrames: 25,
    defaultSteps: 28,
  },
  {
    id: "Lightricks/LTX-Video-0.9.5",
    label: "LTX-Video 0.9.5",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "16 GB VRAM",
    formula: "24 steps · Diffusers LTXPipeline · H.264 MP4",
    tag: "Fast",
    tagTone: "ok",
    defaultResolution: "768x512",
    defaultFrames: 25,
    defaultSteps: 24,
  },
];

/* ============================================================================
   6. Vision / VLM — 2 Live-Verified Multimodal Models
   ============================================================================ */

export const VISION_PROMPT_CHIPS = [
  {
    label: "Describe in detail",
    prompt:
      "Describe this image in detail, including subjects, setting, lighting, colors, and composition.",
  },
  {
    label: "Extract all text (OCR)",
    prompt: "Extract and transcribe all visible text in this image verbatim, preserving layout.",
  },
  {
    label: "Audit UI / layout",
    prompt:
      "Audit this UI screenshot for visual hierarchy, alignment, contrast, spacing, and UX issues.",
  },
] as const;

export const VISION_REGULAR_MODELS: NonEmptyModels = [
  {
    id: "Qwen/Qwen2.5-VL-3B-Instruct",
    label: "Qwen2.5-VL 3B",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "8 GB VRAM",
    formula: "3.7B VLM · Fast OCR & visual QA default",
    tag: "Fast · T4",
    tagTone: "ok",
  },
  {
    id: "Qwen/Qwen3-VL-4B-Instruct",
    label: "Qwen3-VL 4B",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "10 GB VRAM",
    formula: "4B VLM · Sharp OCR, charts & UI audit",
    tag: "Verified · L4",
    tagTone: "accent",
  },
];

export const VISION_MODELS = VISION_REGULAR_MODELS;
export const ALL_VISION_MODELS: readonly ModelFormulaOption[] = VISION_REGULAR_MODELS;

/* ============================================================================
   7. Embeddings — 3 Live-Verified MTEB Models + MRL Dimensions
   ============================================================================ */

export const EMBED_MODELS: NonEmptyModels = [
  {
    id: "BAAI/bge-small-en-v1.5",
    label: "BGE Small EN v1.5",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "2 GB VRAM",
    formula: "384d · 33M · Ultra-fast English default",
    tag: "Fast · Default",
    tagTone: "ok",
  },
  {
    id: "Qwen/Qwen3-Embedding-0.6B",
    label: "Qwen3 Embedding 0.6B",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "1024d MRL · 32K ctx · Top compact multilingual",
    tag: "MRL · 32K",
    tagTone: "ok",
  },
  {
    id: "Snowflake/snowflake-arctic-embed-l-v2.0",
    label: "Snowflake Arctic Embed L v2.0",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB VRAM",
    formula: "1024d · 8K ctx · CLS pooling · Apache-2.0",
    tag: "CLS · 8K",
    tagTone: "accent",
  },
];

export const EMBED_DIMENSION_OPTIONS: readonly ForgeSelectOption[] = [
  { value: "", label: "Native dimensions", description: "Full model vector width", badge: "Auto" },
  {
    value: "256",
    label: "256 dims",
    description: "Compact Matryoshka (MRL) truncation",
    badge: "MRL",
  },
  { value: "512", label: "512 dims", description: "Balanced MRL storage vs recall", badge: "MRL" },
  { value: "768", label: "768 dims", description: "Standard RAG index width", badge: "MRL" },
  { value: "1024", label: "1024 dims", description: "High-precision MRL truncation", badge: "MRL" },
];

export const EMBED_PRESETS = [
  {
    label: "Semantic Search",
    lines: [
      "Fine-tuning a 7B language model with QLoRA on a Colab GPU",
      "Parameter-efficient adapter training with 4-bit quantization",
      "Fresh sourdough bread recipe with crispy crust",
      "Baking artisan loaves using wild yeast starter",
    ].join("\n"),
  },
  {
    label: "Code vs Docs",
    lines: [
      "async function fetchUserProfile(id: string) { return api.get(`/users/${id}`); }",
      "Retrieve the authenticated user profile from the REST endpoint",
      "SELECT email, created_at FROM accounts WHERE active = true;",
    ].join("\n"),
  },
  {
    label: "Multilingual",
    lines: [
      "Artificial intelligence accelerates scientific discovery.",
      "L'intelligence artificielle accélère la découverte scientifique.",
      "La inteligencia artificial acelera el descubrimiento científico.",
      "Tomorrow's weather forecast calls for sunny skies.",
    ].join("\n"),
  },
] as const;

/* ============================================================================
   8. LLM Chat — 3 Live-Verified Models + Custom HF Repo
   ============================================================================ */

export const LLM_MODELS: NonEmptyModels = [
  {
    id: "Qwen/Qwen2.5-7B-Instruct",
    label: "Qwen2.5 7B Instruct",
    gating: "ungated",
    gpu: "L4 / A100",
    vram: "16 GB VRAM",
    formula: "Proven vLLM default · Fast SSE streaming",
    group: "Live-Verified LLMs",
    tag: "vLLM Default",
    tagTone: "ok",
  },
  {
    id: "Qwen/Qwen3-4B",
    label: "Qwen3 4B",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "10 GB VRAM",
    formula: "Fast T4+ reasoning & chat · Streaming SSE",
    group: "Live-Verified LLMs",
    tag: "Reasoning · T4",
    tagTone: "accent",
  },
  {
    id: "Qwen/Qwen3-8B",
    label: "Qwen3 8B",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "18 GB VRAM",
    formula: "Auto 4-bit NF4 on T4 (5.7 GB) or fp16 on L4",
    group: "Live-Verified LLMs",
    tag: "Auto-NF4 / L4",
    tagTone: "ok",
  },
];

export const CHAT_STANDARD_MODELS = LLM_MODELS;
export const ALL_CHAT_MODELS: readonly ModelFormulaOption[] = LLM_MODELS;

export const CHAT_REASONING_OPTIONS: readonly ForgeSelectOption[] = [
  {
    value: "auto",
    label: "Reasoning: Auto",
    description: "Use model default thinking behavior",
    badge: "Auto",
  },
  {
    value: "none",
    label: "Reasoning: Off",
    description: "Disable chain-of-thought for fastest replies",
    badge: "Off",
  },
  { value: "low", label: "Reasoning: Low", description: "Brief reasoning budget", badge: "Low" },
  {
    value: "medium",
    label: "Reasoning: Medium",
    description: "Balanced reasoning depth",
    badge: "Med",
  },
  {
    value: "high",
    label: "Reasoning: High",
    description: "Extended multi-step thinking",
    badge: "High",
  },
];

export const CHAT_BACKEND_OPTIONS: readonly ForgeSelectOption[] = [
  {
    value: "auto",
    label: "Engine: Auto",
    description: "Best runtime for detected Colab GPU",
    badge: "Auto",
  },
  {
    value: "vllm",
    label: "vLLM",
    description: "PagedAttention high-throughput OpenAI server",
    badge: "vLLM",
  },
  {
    value: "transformers",
    label: "Transformers NF4",
    description: "Auto 4-bit bitsandbytes SDPA fallback",
    badge: "NF4",
  },
  {
    value: "tensorfold",
    label: "TensorFold (G4)",
    description: "Native Zig+CUDA FP8 KV for Blackwell G4",
    badge: "sm_120",
  },
];

/* ============================================================================
   9. LoRA / QLoRA Fine-Tuning — 3 Live-Verified Base Models + Custom HF Repo
   ============================================================================ */

export const SFT_BASE_MODELS: NonEmptyModels = [
  {
    id: "Qwen/Qwen2.5-3B-Instruct",
    label: "Qwen2.5 3B Instruct",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "6 GB QLoRA",
    formula: "Live-verified 4-bit QLoRA default · Fast convergence",
    group: "Live-Verified LoRA Bases",
    tag: "Default",
    tagTone: "ok",
  },
  {
    id: "Qwen/Qwen3-1.7B",
    label: "Qwen3 1.7B",
    gating: "ungated",
    gpu: "T4 / L4",
    vram: "4 GB QLoRA",
    formula: "Live-verified Qwen3 + rsLoRA on T4",
    group: "Live-Verified LoRA Bases",
    tag: "Fast · T4",
    tagTone: "ok",
  },
  {
    id: "Qwen/Qwen2.5-0.5B-Instruct",
    label: "Qwen2.5 0.5B Instruct",
    gating: "ungated",
    gpu: "T4",
    vram: "3 GB QLoRA",
    formula: "Ultra-fast smoke-test & edge LoRA baseline",
    group: "Live-Verified LoRA Bases",
    tag: "Smoke Test",
    tagTone: "ok",
  },
];

export const TRAINING_LORA_MODELS = SFT_BASE_MODELS;

export const CUSTOM_CHAT_FORMULA: ModelFormulaOption = {
  id: "",
  label: "Custom HF model…",
  gating: "ungated",
  gpu: "Auto GPU",
  vram: "Depends on weights",
  formula: "Custom / Untested HF repo · Streaming SSE",
};

export const CUSTOM_MODEL_SENTINEL = "__custom__";

export function findActiveSession(
  sessions: SessionRecord[],
  recipeId: string,
): SessionRecord | undefined {
  return sessions.find(
    (item) => item.recipeId === recipeId && item.status !== "stopped" && item.status !== "error",
  );
}

export function sessionStatusLabel(session: SessionRecord | undefined): string {
  if (!session) return "Cold · lazy-boots on demand";
  return `Warm · ${session.gpu} (${session.stage ?? session.status})`;
}

export function isSubmitShortcut(e: React.KeyboardEvent): boolean {
  return (e.metaKey || e.ctrlKey) && e.key === "Enter";
}

function cleanModelTitle(rawLabel: string): string {
  const beforeDot = rawLabel.split(" · ")[0] ?? rawLabel;
  return beforeDot.replace(/\s*\([^)]*·[^)]*\)\s*$/, "").trim();
}

export function modelToSelectOption(
  model: ModelFormulaOption,
  groupOverride?: string,
): ForgeSelectOption {
  const isReasoning = /reasoning|cot|r1/i.test(`${model.label} ${model.formula}`);
  let tag = model.tag;
  let tagTone: ForgeSelectOption["tagTone"] = model.tagTone ?? "neutral";

  if (!tag) {
    if (model.gating === "gated") {
      tag = "HF Token";
      tagTone = "warn";
    } else if (model.abliterated) {
      tag = "Uncensored";
      tagTone = "accent";
    } else if (isReasoning) {
      tag = "Reasoning";
      tagTone = "accent";
    } else if (/fast|turbo|ultra-fast|ultra-light/i.test(`${model.label} ${model.formula}`)) {
      tag = "Fast";
      tagTone = "ok";
    } else {
      tag = "Ungated";
      tagTone = "ok";
    }
  }

  return {
    value: model.id,
    label: cleanModelTitle(model.label),
    description: `${model.vram} · ${model.formula}`,
    group: groupOverride ?? model.group,
    badge: model.gpu,
    tag,
    tagTone,
    keywords: `${model.id} ${model.label} ${model.formula} ${model.gpu}`,
  };
}
