---
name: colab-forge
description: Cost-aware orchestration of on-demand Google Colab GPUs via the local colab-forge MCP daemon (LoRA fine-tuning, custom PyTorch training scripts, FLUX image generation, Kokoro TTS, and vLLM serving). Use whenever a task needs a GPU for model training or GenAI inference, or to check and stop running Colab sessions.
---

# Using colab-forge (Cost-Aware GPU Orchestration)

`colab-forge` exposes a local loopback-only MCP server at `http://127.0.0.1:7860/mcp` that boots ephemeral Google Colab GPUs on demand over SSH and shuts them down automatically when idle or when training finishes.

## 1. Always Check `colab_status` First

Before launching any GPU workload, call `colab_status` to inspect:
- Remaining Compute Units (`balanceCu`) and current live burn rate (`burnRateCuHr`)
- Any already-warm GPU sessions you can reuse without paying another cold start
- Any currently running training jobs

If the MCP server does not answer, tell the user to start the local daemon:
```bash
colab-forge start
```

## 2. Right-Size GPUs (Cost Discipline)

Pick the smallest GPU tier that satisfies VRAM needs:

| GPU Tier | VRAM | Approx Burn Rate | Best Used For |
| :--- | :---: | :---: | :--- |
| **T4** | 15.4 GB | `1.24 CU/hr` | `voice-tts` (Kokoro), smoke tests (`examples/tiny_train.py`), small PyTorch jobs |
| **L4** | 23.0 GB | `2.33 CU/hr` | `image-flux` (FLUX.1-schnell), 3B–7B QLoRA (`train-sft-lora`), 7B inference |
| **A100** | 40.9 GB | `8.16 CU/hr` | Larger LoRA/full fine-tunes, fast batch training, 14B–32B models |
| **G4** | 96 GB | `~10.05 CU/hr` | Large `llm-serve` (vLLM) coding models, heavy VRAM workloads |
| **H100** | 80 GB | `~18.05 CU/hr` | Only when explicitly requested for maximum throughput |

Use `list_recipes` to see each recipe's default GPU fallback chain and estimated CU/hr range.

## 3. Training Jobs (`start_training_lora` & `start_training_script`)

- Launch QLoRA/LoRA fine-tuning with `start_training_lora` (pass `model`, `dataset`, `maxSteps`, `loraR`, `learningRate`, and optional `gpuPreferences`).
- Launch any local Python training script or project folder with `start_training_script` (pass `entrypoint`, optional `projectDir`, `dataDir`, `args`, `gpuPreferences`).
- Training jobs run asynchronously and return a `jobId`. Monitor progress with `get_job_status` (inspect `state`, `latestMetrics.loss`, `progress`, and `artifactsDir`).
- Checkpoints and `metrics.json` are downloaded automatically to `./runs/<jobId>/output/` and the **Colab VM is stopped immediately on completion or failure** (never leave `keepAlive: true` unless the user explicitly asks to inspect the VM).
- Use `cancel_job` if the user wants to abort a run early; this cancels the script and stops the GPU.

## 4. Batch Warm GenAI Inference (`generate_image`, `generate_speech`, `chat_completion`)

- Service recipes (`image-flux`, `voice-tts`, `llm-serve`) lazy-boot on the first call (~20–45s cold start) and stay warm for 10 minutes (`600s`) before auto-stopping.
- When generating multiple images or audio clips, batch them back-to-back in the same warm window so you pay the cold start only once.
- Return the saved local artifact path (`local_path` / `url`) to the user instead of pasting large base64 blobs.
- If a long interactive workflow needs more warm time, call `extend_session`.

## 5. Stop VMs Cleanly When Finished

When the user finishes a burst of interactive inference or asks to stop spending Compute Units:
- Call `stop_session` for a specific session, or `stop_all_sessions` to immediately tear down every active Colab GPU and return burn rate to `0.00 CU/hr`.
- Confirm with `colab_status` when appropriate so the user has peace of mind that no GPU is left running.
