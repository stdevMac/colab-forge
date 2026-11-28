(() => {
  const RECIPES = [
    {
      id: "train-sft-lora",
      group: "training",
      kind: "job",
      capability: "training",
      chain: "L4 → A100 → G4 → T4",
      vram: "Min 15 GB VRAM",
      endpoint: "./runs/<job_id>/output/",
      badge: "auto-stops VM on exit",
      desc: "4-bit QLoRA/LoRA fine-tuning with zero-CU streaming dataset pre-flight validation, live SSE loss metrics, and automatic adapter sync.",
      cli: `colab-forge train lora \\
  --model Qwen/Qwen2.5-0.5B-Instruct \\
  --dataset examples/sample_sft.jsonl \\
  --gpu T4 \\
  --steps 5`,
      api: `curl -X POST http://127.0.0.1:7860/api/jobs \\
  -H "Content-Type: application/json" \\
  -d '{
    "recipeId": "train-sft-lora",
    "params": {
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "dataset": "examples/sample_sft.jsonl",
      "maxSteps": 5
    },
    "gpu": ["T4", "L4"]
  }'`,
      mcp: `{
  "tool": "start_training_lora",
  "arguments": {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "dataset": "examples/sample_sft.jsonl",
    "maxSteps": 5
  }
}`,
      output: `[preflight] examples/sample_sft.jsonl valid (20 chat records · 0.00 CU)
[colab]     booted Tesla T4 (15.4 GiB) via OpenSSH ControlMaster in 10.1s
[train]     step 1/5 loss=4.7054 vram=0.7GB -> step 5/5 loss=2.5196
[sync]      downloaded adapter_model.safetensors (35.2 MB) + metrics.json
[teardown]  VM stopped · Usage rate: 0.00/hr · Active assignments: 0`,
    },
    {
      id: "train-script",
      group: "training",
      kind: "job",
      capability: "training",
      chain: "T4 → L4 → A100 → G4",
      vram: "Min 12 GB VRAM",
      endpoint: "./runs/<job_id>/output/",
      badge: "auto-stops VM on exit",
      desc: "Streams any local Python training script, project folder, dataset, and requirements.txt over SSH tar and syncs /content/output back locally.",
      cli: `colab-forge train script examples/tiny_train.py \\
  --gpu T4`,
      api: `curl -X POST http://127.0.0.1:7860/api/jobs \\
  -H "Content-Type: application/json" \\
  -d '{
    "recipeId": "train-script",
    "params": {
      "entrypoint": "examples/tiny_train.py"
    },
    "gpu": ["T4", "L4"]
  }'`,
      mcp: `{
  "tool": "start_training_script",
  "arguments": {
    "entrypoint": "examples/tiny_train.py",
    "gpu": ["T4"]
  }
}`,
      output: `[upload]    streamed examples/tiny_train.py -> /content/colab-forge/jobs/01JX...
[train]     parsed JSON stdout progress -> live SSE metrics stream
[sync]      archived /content/output -> ./runs/01JX.../output/
[teardown]  VM stopped immediately on exit · 0.00 CU/hr`,
    },
    {
      id: "llm-serve",
      group: "service",
      kind: "service",
      capability: "llm",
      chain: "G4 → A100 → L4 → T4",
      vram: "Min 12 GB VRAM",
      endpoint: "POST /v1/chat/completions",
      badge: "lazy-boots · 600s idle stop",
      desc: "OpenAI-compatible chat completions with optional LoRA adapter mounting. Preserves PyTorch 2.14 / CUDA 13.0 on Python 3.13+ via FastAPI + transformers fallback.",
      cli: `colab-forge generate chat "Explain LoRA in two sentences." --stream`,
      api: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:7860/v1",
  apiKey: process.env.COLAB_FORGE_AUTH_TOKEN || "local",
});

const res = await client.chat.completions.create({
  model: "Qwen/Qwen2.5-0.5B-Instruct",
  messages: [{ role: "user", content: "Explain LoRA in two sentences." }],
});`,
      mcp: `{
  "tool": "chat_completion",
  "arguments": {
    "prompt": "Explain LoRA in two sentences.",
    "model": "Qwen/Qwen2.5-0.5B-Instruct"
  }
}`,
      output: `[tunnel]    127.0.0.1:7860/v1 -> ssh -N -L -> remote 127.0.0.1:8090
[ready]     Qwen/Qwen2.5-0.5B-Instruct ready in 43s (44 tokens returned)
[watchdog]  idle countdown active (600s default, extend or stop anytime)`,
    },
    {
      id: "image-flux",
      group: "service",
      kind: "service",
      capability: "image",
      chain: "L4 → A100 → G4 → T4",
      vram: "Min 15 GB VRAM",
      endpoint: "POST /v1/images/generations",
      badge: "archives ./outputs/images/",
      desc: "Runs FLUX.1-schnell on >= 20 GB VRAM with HF_TOKEN, and automatically falls back to stabilityai/sdxl-turbo (fp16) on ungated or T4 runtimes.",
      cli: `colab-forge generate image \\
  "Minimalist studio photo of a mechanical keyboard" \\
  --out keyboard.png`,
      api: `curl -X POST http://127.0.0.1:7860/v1/images/generations \\
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "Minimalist studio photo of a mechanical keyboard",
    "size": "1024x1024"
  }'`,
      mcp: `{
  "tool": "generate_image",
  "arguments": {
    "prompt": "Minimalist studio photo of a mechanical keyboard"
  }
}`,
      output: `[worker]    auto-selected stabilityai/sdxl-turbo (variant="fp16") on T4
[artifact]  wrote 219,900-byte PNG -> ./outputs/images/img_01JX.png
[status]    200 OK · symlink-safe sandboxed /outputs serving`,
    },
    {
      id: "voice-tts",
      group: "service",
      kind: "service",
      capability: "tts",
      chain: "T4 → L4",
      vram: "Min 8 GB VRAM",
      endpoint: "POST /v1/audio/speech",
      badge: "archives ./outputs/audio/",
      desc: "Kokoro-82M 24 kHz WAV speech synthesis with auto-installed espeak-ng phonemizer and OpenAI /v1/audio/speech compatibility.",
      cli: `colab-forge generate speech "Hello from Colab Forge." \\
  --voice af_heart \\
  --out hello.wav`,
      api: `curl -X POST http://127.0.0.1:7860/v1/audio/speech \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "tts-1",
    "voice": "af_heart",
    "input": "Hello from Colab Forge."
  }' --output hello.wav`,
      mcp: `{
  "tool": "generate_speech",
  "arguments": {
    "text": "Hello from Colab Forge.",
    "voice": "af_heart"
  }
}`,
      output: `[worker]    Kokoro-82M synthesized 24 kHz RIFF/WAVE (93,644 bytes)
[header]    X-Colab-Forge-Local-Path: ./outputs/audio/speech_01JX.wav
[watchdog]  verified auto-teardown after idle window -> 0.00 CU/hr`,
    },
    {
      id: "whisper-stt",
      group: "service",
      kind: "service",
      capability: "stt",
      chain: "T4 → L4",
      vram: "Min 4 GB VRAM",
      endpoint: "POST /v1/audio/transcriptions",
      badge: "CUDA 13.0 fallback ready",
      desc: "Resamples audio to 16 kHz mono float32 and checks libcublas.so.12 at boot, falling back cleanly to GPU transformers Whisper ASR on CUDA 13.0+.",
      cli: "colab-forge generate transcribe hello.wav --language en",
      api: `curl -X POST http://127.0.0.1:7860/v1/audio/transcriptions \\
  -F "file=@hello.wav" \\
  -F "model=whisper-1" \\
  -F "language=en"`,
      mcp: `{
  "tool": "transcribe_audio",
  "arguments": {
    "audioPath": "hello.wav",
    "language": "en"
  }
}`,
      output: `[worker]    GPU transformers Whisper ASR active on CUDA 13.0
[result]    {"text": "Hello from Colab Forge.", "durationSec": 1.95}
[artifact]  archived transcript JSON -> ./outputs/transcripts/`,
    },
    {
      id: "vision-vlm",
      group: "service",
      kind: "service",
      capability: "vision",
      chain: "L4 → T4 → A100 → G4",
      vram: "Min 12 GB VRAM",
      endpoint: "POST /api/generate/vision",
      badge: "multipart up to 25 MiB",
      desc: "Qwen2.5-VL multimodal image understanding accepting local paths, base64 payloads, or multipart uploads with SM >= 8 bf16 guards.",
      cli: `colab-forge generate vision keyboard.png \\
  --prompt "Describe the lighting and layout"`,
      api: `curl -X POST http://127.0.0.1:7860/api/generate/vision \\
  -F "file=@keyboard.png" \\
  -F "prompt=Describe the lighting and layout"`,
      mcp: `{
  "tool": "analyze_image",
  "arguments": {
    "imagePath": "keyboard.png",
    "prompt": "Describe the lighting and layout"
  }
}`,
      output: `[worker]    Qwen2.5-VL loaded on 127.0.0.1:8090
[result]    200 OK · structured multimodal response over loopback`,
    },
    {
      id: "music-gen",
      group: "service",
      kind: "service",
      capability: "music",
      chain: "T4 → L4",
      vram: "Min 10 GB VRAM",
      endpoint: "POST /api/generate/music",
      badge: "archives ./outputs/music/",
      desc: "Meta MusicGen (small, medium, or large) text-to-music WAV synthesis streamed locally for 2–30s clips.",
      cli: `colab-forge generate music "Warm analog synthwave bassline" \\
  --duration 8 \\
  --out synth.wav`,
      api: `curl -X POST http://127.0.0.1:7860/api/generate/music \\
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "Warm analog synthwave bassline",
    "durationSec": 8
  }' --output synth.wav`,
      mcp: `{
  "tool": "generate_music",
  "arguments": {
    "prompt": "Warm analog synthwave bassline",
    "durationSec": 8
  }
}`,
      output: `[worker]    facebook/musicgen-small generated 8.0s WAV clip
[artifact]  archived -> ./outputs/music/music_01JX.wav`,
    },
    {
      id: "video-gen",
      group: "service",
      kind: "service",
      capability: "video",
      chain: "L4 → A100 → G4",
      vram: "Min 16 GB VRAM",
      endpoint: "POST /api/generate/video",
      badge: "archives ./outputs/videos/",
      desc: "Diffusers text-to-video MP4 generation (Wan2.1 / CogVideoX / LTX-Video) with CPU offload and VRAM optimization.",
      cli: `colab-forge generate video "Slow pan over a neon Tokyo alley" \\
  --frames 25 \\
  --steps 20 \\
  --out tokyo.mp4`,
      api: `curl -X POST http://127.0.0.1:7860/api/generate/video \\
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "Slow pan over a neon Tokyo alley",
    "numFrames": 25,
    "numInferenceSteps": 20
  }' --output tokyo.mp4`,
      mcp: `{
  "tool": "generate_video",
  "arguments": {
    "prompt": "Slow pan over a neon Tokyo alley",
    "numFrames": 25
  }
}`,
      output: `[worker]    Diffusers pipeline with sequential CPU offload on L4/A100
[artifact]  streamed MP4 -> ./outputs/videos/video_01JX.mp4`,
    },
    {
      id: "embed-serve",
      group: "service",
      kind: "service",
      capability: "embeddings",
      chain: "T4 → L4",
      vram: "Min 4 GB VRAM",
      endpoint: "POST /v1/embeddings",
      badge: "OpenAI-compatible vectors",
      desc: "Dense vector embeddings with BAAI/bge-small-en-v1.5 and curated sentence-transformers with L2 normalization.",
      cli: `colab-forge generate embed "Local-first GPU orchestration on Google Colab"`,
      api: `curl -X POST http://127.0.0.1:7860/v1/embeddings \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "text-embedding-3-small",
    "input": "Local-first GPU orchestration on Google Colab"
  }'`,
      mcp: `{
  "tool": "create_embeddings",
  "arguments": {
    "input": ["Local-first GPU orchestration on Google Colab"]
  }
}`,
      output: `[worker]    BAAI/bge-small-en-v1.5 (L2-normalized 384-d vector)
[result]    {"object": "list", "usage": {"prompt_tokens": 9}}`,
    },
  ];

  const GPUS = [
    {
      id: "CPU",
      name: "Standard CPU",
      rate: 0.08,
      boot: "~5s boot",
      vram: "12 GiB RAM",
      spec: "Standard CPU · 12 GiB RAM · ~5s boot",
    },
    {
      id: "T4",
      name: "Tesla T4",
      rate: 1.24,
      boot: "~10s boot",
      vram: "15.4 GiB VRAM",
      spec: "15.4 GiB VRAM · 12 GiB RAM · ~10s boot",
    },
    {
      id: "L4",
      name: "NVIDIA L4",
      rate: 2.33,
      boot: "~11s boot",
      vram: "23.0 GiB VRAM",
      spec: "23.0 GiB VRAM · 52 GiB RAM · ~11s boot",
    },
    {
      id: "A100",
      name: "A100-SXM4",
      rate: 8.16,
      boot: "~4s boot",
      vram: "40.9 GiB VRAM",
      spec: "40.9 GiB VRAM · 83 GiB RAM · ~4s boot",
    },
    {
      id: "G4",
      name: "RTX PRO 6000 (G4)",
      rate: 10.05,
      boot: "capacity-dependent",
      vram: "96 GiB VRAM",
      spec: "96 GiB VRAM · 176 GiB RAM · ~10.05 CU/hr",
    },
    {
      id: "H100",
      name: "NVIDIA H100",
      rate: 18.05,
      boot: "capacity-dependent",
      vram: "80 GiB VRAM",
      spec: "80 GiB VRAM · 176 GiB RAM · ~18.05 CU/hr",
    },
  ];

  const CLIENT_INFO = {
    "claude-code": {
      cmd: "colab-forge connect claude-code",
      note: "Writes the Streamable HTTP MCP entry (http://127.0.0.1:7860/mcp) into Claude Code's config with an atomic 0600 .bak backup. Preview with --dry-run or remove with --remove.",
    },
    cursor: {
      cmd: "colab-forge connect cursor",
      note: "Adds colab-forge to Cursor's MCP server configuration while keeping existing servers untouched. Revert cleanly anytime with colab-forge connect cursor --remove.",
    },
    codex: {
      cmd: "colab-forge connect codex",
      note: "Registers the loopback /mcp endpoint for Codex with atomic 0600 backup handling so coding sessions can launch LoRA runs or generate assets on demand.",
    },
    "claude-desktop": {
      cmd: "colab-forge connect claude-desktop",
      note: "Configures Claude Desktop to reach your local colab-forge daemon on 127.0.0.1:7860/mcp without exposing any public tunnel.",
    },
  };

  /* --------------------------------------------------------------------------
     Clipboard helper
     -------------------------------------------------------------------------- */
  async function copyText(text, trigger) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
    } catch {
      // Fallback ignored if clipboard blocked in headless mode
    }

    trigger.classList.add("copied");
    const label = trigger.querySelector(".copy-label");
    const original = label ? label.textContent : "";
    if (label) {
      label.textContent = "Copied";
    }
    window.setTimeout(() => {
      trigger.classList.remove("copied");
      if (label && original) {
        label.textContent = original;
      }
    }, 1600);
  }

  document.addEventListener("click", (event) => {
    const target = event.target.closest("[data-copy]");
    if (!target) return;
    const text = target.getAttribute("data-copy");
    if (text) {
      void copyText(text, target);
    }
  });

  /* --------------------------------------------------------------------------
     Mobile navigation drawer
     -------------------------------------------------------------------------- */
  const menuBtn = document.getElementById("nav-menu-btn");
  const mobileNav = document.getElementById("mobile-nav");
  if (menuBtn && mobileNav) {
    menuBtn.addEventListener("click", () => {
      const open = !mobileNav.hidden;
      mobileNav.hidden = open;
      menuBtn.setAttribute("aria-expanded", String(!open));
    });

    for (const link of mobileNav.querySelectorAll("a")) {
      link.addEventListener("click", () => {
        mobileNav.hidden = true;
        menuBtn.setAttribute("aria-expanded", "false");
      });
    }
  }

  /* --------------------------------------------------------------------------
     Interactive Recipe Workbench
     -------------------------------------------------------------------------- */
  let activeRecipeId = "train-sft-lora";
  let activeMode = "cli";

  const recipeListEl = document.getElementById("recipe-list");
  const wbNameEl = document.getElementById("wb-recipe-name");
  const wbDescEl = document.getElementById("wb-recipe-desc");
  const wbChainEl = document.getElementById("wb-chain");
  const wbEndpointEl = document.getElementById("wb-endpoint");
  const wbKindEl = document.getElementById("wb-kind");
  const wbVramEl = document.getElementById("wb-vram");
  const wbCodeEl = document.getElementById("wb-code-content");
  const wbCopyBtn = document.getElementById("wb-copy-btn");
  const wbOutputEl = document.getElementById("wb-output-content");
  const wbOutputBadgeEl = document.getElementById("wb-output-badge");
  const modeTabs = document.querySelectorAll(".wb-tab");

  function renderRecipeSidebar() {
    if (!recipeListEl) return;
    recipeListEl.innerHTML = "";
    let addedServiceLabel = false;

    for (const recipe of RECIPES) {
      if (recipe.group === "service" && !addedServiceLabel) {
        const divider = document.createElement("div");
        divider.className = "wb-group-label";
        divider.textContent = "GenAI Services (8)";
        recipeListEl.appendChild(divider);
        addedServiceLabel = true;
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `wb-recipe-btn${recipe.id === activeRecipeId ? " active" : ""}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(recipe.id === activeRecipeId));
      btn.dataset.recipeId = recipe.id;

      const idSpan = document.createElement("span");
      idSpan.className = "r-id";
      idSpan.textContent = recipe.id;

      const capSpan = document.createElement("span");
      capSpan.className = "r-cap";
      capSpan.textContent = recipe.capability;

      btn.append(idSpan, capSpan);
      btn.addEventListener("click", () => {
        activeRecipeId = recipe.id;
        renderWorkbench();
      });
      recipeListEl.appendChild(btn);
    }
  }

  function renderWorkbench() {
    const recipe = RECIPES.find((r) => r.id === activeRecipeId) || RECIPES[0];
    if (!recipe) return;

    if (recipeListEl) {
      for (const btn of recipeListEl.querySelectorAll(".wb-recipe-btn")) {
        const isSelected = btn.dataset.recipeId === recipe.id;
        btn.classList.toggle("active", isSelected);
        btn.setAttribute("aria-selected", String(isSelected));
      }
    }

    for (const tab of modeTabs) {
      const isSelected = tab.dataset.mode === activeMode;
      tab.classList.toggle("active", isSelected);
      tab.setAttribute("aria-selected", String(isSelected));
    }

    if (wbNameEl) wbNameEl.textContent = recipe.id;
    if (wbDescEl) wbDescEl.textContent = recipe.desc;
    if (wbChainEl) wbChainEl.textContent = recipe.chain;
    if (wbEndpointEl) wbEndpointEl.textContent = recipe.endpoint;
    if (wbKindEl) wbKindEl.textContent = recipe.kind;
    if (wbVramEl) wbVramEl.textContent = recipe.vram;
    if (wbOutputEl) wbOutputEl.textContent = recipe.output;
    if (wbOutputBadgeEl) wbOutputBadgeEl.textContent = recipe.badge;

    const snippet = recipe[activeMode] || recipe.cli;
    if (wbCodeEl) wbCodeEl.textContent = snippet;
    if (wbCopyBtn) wbCopyBtn.setAttribute("data-copy", snippet);
  }

  for (const tab of modeTabs) {
    tab.addEventListener("click", () => {
      activeMode = tab.dataset.mode || "cli";
      renderWorkbench();
    });
  }

  renderRecipeSidebar();
  renderWorkbench();

  /* --------------------------------------------------------------------------
     Interactive GPU & CU Burn Estimator
     -------------------------------------------------------------------------- */
  let selectedGpuId = "L4";
  let activeMinutes = 20;
  let idleMinutes = 10;

  const gpuSelectorEl = document.getElementById("gpu-selector");
  const durationSlider = document.getElementById("duration-slider");
  const durationValueEl = document.getElementById("duration-value");
  const timeoutPills = document.querySelectorAll(".timeout-pill");

  const estGpuNameEl = document.getElementById("est-gpu-name");
  const estGpuSpecEl = document.getElementById("est-gpu-spec");
  const estRateEl = document.getElementById("est-rate");
  const estActiveEl = document.getElementById("est-active-cu");
  const estIdleEl = document.getElementById("est-idle-cu");
  const estTotalEl = document.getElementById("est-total-cu");
  const estSavedEl = document.getElementById("est-saved-cu");
  const barForgeEl = document.getElementById("bar-forge");

  function renderGpuButtons() {
    if (!gpuSelectorEl) return;
    gpuSelectorEl.innerHTML = "";
    for (const gpu of GPUS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `gpu-pill-btn${gpu.id === selectedGpuId ? " active" : ""}`;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(gpu.id === selectedGpuId));
      btn.dataset.gpuId = gpu.id;

      btn.innerHTML = `<span class="gpu-pill-top"><span class="gpu-pill-id">${gpu.id}</span><span class="gpu-pill-rate">${gpu.rate.toFixed(2)}/hr</span></span><span class="gpu-pill-vram">${gpu.vram}</span>`;
      btn.addEventListener("click", () => {
        selectedGpuId = gpu.id;
        updateEstimator();
      });
      gpuSelectorEl.appendChild(btn);
    }
  }

  function updateEstimator() {
    const gpu = GPUS.find((g) => g.id === selectedGpuId) || GPUS[2];
    if (!gpu) return;

    if (gpuSelectorEl) {
      for (const btn of gpuSelectorEl.querySelectorAll(".gpu-pill-btn")) {
        const active = btn.dataset.gpuId === gpu.id;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-checked", String(active));
      }
    }

    for (const pill of timeoutPills) {
      const active = Number(pill.dataset.min) === idleMinutes;
      pill.classList.toggle("active", active);
      pill.setAttribute("aria-checked", String(active));
    }

    const activeCu = (gpu.rate * activeMinutes) / 60;
    const idleCu = (gpu.rate * idleMinutes) / 60;
    const totalForgeCu = activeCu + idleCu;
    const leaked4hCu = activeCu + gpu.rate * 4;
    const savedCu = Math.max(0, leaked4hCu - totalForgeCu);
    const forgePct = Math.min(100, Math.max(6, (totalForgeCu / leaked4hCu) * 100));

    if (durationValueEl) durationValueEl.textContent = `${activeMinutes} min`;
    if (estGpuNameEl) estGpuNameEl.textContent = gpu.name;
    if (estGpuSpecEl) estGpuSpecEl.textContent = gpu.spec;
    if (estRateEl) estRateEl.textContent = `${gpu.rate.toFixed(2)} CU/hr`;
    if (estActiveEl) estActiveEl.textContent = `${activeCu.toFixed(2)} CU`;
    if (estIdleEl) estIdleEl.textContent = `${idleCu.toFixed(2)} CU`;
    if (estTotalEl) estTotalEl.textContent = `${totalForgeCu.toFixed(2)} CU`;
    if (estSavedEl) estSavedEl.textContent = `${savedCu.toFixed(2)} CU saved`;
    if (barForgeEl) barForgeEl.style.width = `${forgePct.toFixed(1)}%`;
  }

  if (durationSlider) {
    durationSlider.addEventListener("input", () => {
      activeMinutes = Number(durationSlider.value) || 20;
      updateEstimator();
    });
  }

  for (const pill of timeoutPills) {
    pill.addEventListener("click", () => {
      idleMinutes = Number(pill.dataset.min) || 10;
      updateEstimator();
    });
  }

  renderGpuButtons();
  updateEstimator();

  /* --------------------------------------------------------------------------
     MCP Client Connect Switcher
     -------------------------------------------------------------------------- */
  const clientTabs = document.querySelectorAll(".client-tab");
  const connectCmdEl = document.getElementById("connect-cmd");
  const connectCopyBtn = document.getElementById("connect-copy-btn");
  const connectNoteEl = document.getElementById("connect-note");

  for (const tab of clientTabs) {
    tab.addEventListener("click", () => {
      const client = tab.dataset.client || "claude-code";
      const info = CLIENT_INFO[client];
      if (!info) return;

      for (const other of clientTabs) {
        const selected = other === tab;
        other.classList.toggle("active", selected);
        other.setAttribute("aria-selected", String(selected));
      }

      if (connectCmdEl) connectCmdEl.textContent = info.cmd;
      if (connectCopyBtn) connectCopyBtn.setAttribute("data-copy", info.cmd);
      if (connectNoteEl) connectNoteEl.textContent = info.note;
    });
  }

  /* --------------------------------------------------------------------------
     Interactive Tauri v2 Tray Simulator
     -------------------------------------------------------------------------- */
  const traySim = document.getElementById("tray-sim");
  const trayBadgeText = document.getElementById("tray-badge-text");
  const trayStatusTitle = document.getElementById("tray-status-title");
  const trayStatusSub = document.getElementById("tray-status-sub");
  const trayToggleBtn = document.getElementById("tray-toggle-btn");
  const trayKillBtn = document.getElementById("tray-kill-btn");
  const trayKillLabel = document.getElementById("tray-kill-label");

  function setTrayState(state) {
    if (!traySim) return;
    traySim.setAttribute("data-state", state);

    if (state === "idle") {
      if (trayBadgeText) trayBadgeText.textContent = "Idle · 999.7 CU (0.00/hr)";
      if (trayStatusTitle) trayStatusTitle.textContent = "No active GPU sessions";
      if (trayStatusSub) trayStatusSub.textContent = "0 active assignments · 0.00 CU/hr";
      if (trayToggleBtn) trayToggleBtn.textContent = "Simulate active GPU";
      if (trayKillLabel) trayKillLabel.textContent = "All GPUs stopped · 0.00 CU/hr";
    } else {
      if (trayBadgeText) trayBadgeText.textContent = "Active · 1 GPU · 2.33 CU/hr · 8m left";
      if (trayStatusTitle) trayStatusTitle.textContent = "L4 · image-flux";
      if (trayStatusSub) trayStatusSub.textContent = "999.7 CU balance · 127.0.0.1:7860";
      if (trayToggleBtn) trayToggleBtn.textContent = "Simulate idle";
      if (trayKillLabel) trayKillLabel.textContent = "Stop All GPUs (POST /api/sessions/stop-all)";
    }
  }

  if (trayKillBtn) {
    trayKillBtn.addEventListener("click", () => {
      setTrayState("idle");
    });
  }

  if (trayToggleBtn) {
    trayToggleBtn.addEventListener("click", () => {
      const current = traySim?.getAttribute("data-state");
      setTrayState(current === "idle" ? "active" : "idle");
    });
  }

  setTrayState("active");
})();
