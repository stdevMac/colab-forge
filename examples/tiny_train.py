"""Self-contained PyTorch GPU smoke-test training script for colab-forge."""

import json
import os
import time
import torch
import torch.nn as nn


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Using device: {device} ({device_name})", flush=True)

    torch.manual_seed(42)
    x = torch.randn(512, 32, device=device)
    y = torch.sin(x[:, :1]) + 0.5 * x[:, 1:2]

    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()

    max_steps = 10
    history = []
    t0 = time.time()

    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

        gpu_mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 4) if device.type == "cuda" else 0.0
        entry = {
            "event": "step",
            "step": step,
            "max_steps": max_steps,
            "loss": round(float(loss.item()), 6),
            "gpu_mem_gb": gpu_mem_gb,
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)

    output_dir = os.environ.get("COLAB_FORGE_OUTPUT_DIR", "/content/output")
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    metrics = {
        "device": device_name,
        "final_loss": history[-1]["loss"],
        "elapsed_sec": round(time.time() - t0, 3),
        "history": history,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


if __name__ == "__main__":
    main()
