import { afterEach, describe, expect, it, vi } from "vitest";
import { ConnectSetup } from "../src/components/ConnectSetup";
import {
  cleanup,
  click,
  flushMicrotasks,
  jsonResponse,
  render,
  setInputValue,
} from "./render-helper";

afterEach(async () => {
  await cleanup();
  vi.restoreAllMocks();
});

describe("ConnectSetup — Local Secrets Vault", () => {
  it("lists secrets with masked previews, saves a secret, and clears a secret", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";

      if (url === "/api/doctor") {
        return jsonResponse({
          auth: {
            colabInstalled: true,
            colabVersion: "0.2.1",
            authenticated: true,
            email: "dev@example.com",
            sshKeyReady: true,
            issues: [],
          },
          nodeVersion: "v22.0.0",
          platform: "darwin",
        });
      }
      if (url === "/api/clients") {
        return jsonResponse({
          mcpUrl: "http://127.0.0.1:7860/mcp",
          clients: [
            {
              id: "claude-code",
              label: "Claude Code",
              path: "~/.claude.json",
              exists: true,
              connected: true,
            },
          ],
        });
      }
      if (url === "/api/secrets" && method === "GET") {
        return jsonResponse({
          secrets: [
            {
              name: "HF_TOKEN",
              isSet: true,
              preview: "hf_a…9z",
              updatedAt: "2026-11-27T00:00:00Z",
            },
            {
              name: "WANDB_API_KEY",
              isSet: false,
            },
          ],
        });
      }
      if (url === "/api/secrets/WANDB_API_KEY" && method === "PUT") {
        return jsonResponse({
          secret: {
            name: "WANDB_API_KEY",
            isSet: true,
            preview: "wb_1…8x",
            updatedAt: "2026-11-27T01:00:00Z",
          },
        });
      }
      if (url === "/api/secrets/HF_TOKEN" && method === "DELETE") {
        return jsonResponse({ deleted: true });
      }
      return jsonResponse({});
    });

    const { container } = await render(<ConnectSetup />);
    await flushMicrotasks();

    expect(container.textContent).toContain("Local Secrets Vault");
    expect(container.textContent).toContain("HF_TOKEN");
    expect(container.textContent).toContain("Configured • hf_a…9z");
    expect(container.textContent).toContain("WANDB_API_KEY");
    expect(container.textContent).toContain("Not set");
    expect(container.textContent).toContain("~/.config/colab-forge/secrets.json");

    // Save WANDB_API_KEY
    const wandbInput = container.querySelector<HTMLInputElement>("#secret-WANDB_API_KEY")!;
    expect(wandbInput).not.toBeNull();
    expect(wandbInput.type).toBe("password");
    await setInputValue(wandbInput, "wb_12345678x");

    const wandbRow = wandbInput.closest(".secret-row")!;
    const saveBtn = Array.from(wandbRow.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "Save",
    )!;
    await click(saveBtn);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/secrets/WANDB_API_KEY",
      expect.objectContaining({
        method: "PUT",
        body: JSON.stringify({ value: "wb_12345678x" }),
      }),
    );
    expect(container.textContent).toContain("Configured • wb_1…8x");
    expect(wandbInput.value).toBe("");

    // Clear HF_TOKEN
    const hfInput = container.querySelector<HTMLInputElement>("#secret-HF_TOKEN")!;
    const hfRow = hfInput.closest(".secret-row")!;
    const clearBtn = Array.from(hfRow.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "Clear",
    )!;
    await click(clearBtn);
    await flushMicrotasks();

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/secrets/HF_TOKEN",
      expect.objectContaining({ method: "DELETE" }),
    );
    expect(hfRow.textContent).toContain("Not set");
  });
});
