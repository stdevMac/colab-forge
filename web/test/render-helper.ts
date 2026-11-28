import { type ReactElement, act } from "react";
import { type Root, createRoot } from "react-dom/client";
import { vi } from "vitest";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

export interface MountedComponent {
  container: HTMLDivElement;
  rerender: (next: ReactElement) => Promise<void>;
  unmount: () => Promise<void>;
}

const activeMounts: MountedComponent[] = [];

export async function render(element: ReactElement): Promise<MountedComponent> {
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root: Root = createRoot(container);

  await act(async () => {
    root.render(element);
  });

  const mounted: MountedComponent = {
    container,
    rerender: async (next: ReactElement) => {
      await act(async () => {
        root.render(next);
      });
    },
    unmount: async () => {
      await act(async () => {
        root.unmount();
      });
      container.remove();
    },
  };

  activeMounts.push(mounted);
  return mounted;
}

export async function cleanup(): Promise<void> {
  while (activeMounts.length > 0) {
    const item = activeMounts.pop();
    if (item) {
      await item.unmount();
    }
  }
}

export async function flushMicrotasks(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

export async function click(element: Element): Promise<void> {
  await act(async () => {
    element.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
  });
}

export async function setInputValue(
  input: HTMLInputElement | HTMLTextAreaElement,
  value: string,
): Promise<void> {
  await act(async () => {
    const proto =
      input instanceof HTMLTextAreaElement
        ? HTMLTextAreaElement.prototype
        : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    if (setter) {
      setter.call(input, value);
    } else {
      input.value = value;
    }
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

export async function setSelectValue(
  select: HTMLSelectElement | HTMLElement,
  value: string,
): Promise<void> {
  if (select instanceof HTMLSelectElement) {
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")?.set;
      if (setter) {
        setter.call(select, value);
      } else {
        select.value = value;
      }
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    return;
  }

  // Custom ForgeSelect combobox interaction
  if (select.getAttribute("aria-expanded") !== "true") {
    await click(select);
  }
  const popover =
    (select.id
      ? document.body.querySelector(`[data-forge-select-popover="${select.id}"]`)
      : null) ?? document.body.querySelector(".forge-select-popover");
  if (!popover) {
    throw new Error(`ForgeSelect popover did not open for #${select.id}`);
  }
  const option = Array.from(popover.querySelectorAll<HTMLElement>('[role="option"]')).find(
    (el) => el.getAttribute("data-value") === value,
  );
  if (!option) {
    throw new Error(`Option "${value}" not found in ForgeSelect #${select.id}`);
  }
  await click(option);
}

export async function inspectForgeSelect(trigger: HTMLElement): Promise<{
  values: string[];
  groups: string[];
}> {
  const wasOpen = trigger.getAttribute("aria-expanded") === "true";
  if (!wasOpen) {
    await click(trigger);
  }
  const popover =
    (trigger.id
      ? document.body.querySelector(`[data-forge-select-popover="${trigger.id}"]`)
      : null) ?? document.body.querySelector(".forge-select-popover");
  const values = popover
    ? Array.from(popover.querySelectorAll<HTMLElement>('[role="option"]')).map(
        (el) => el.getAttribute("data-value") ?? "",
      )
    : [];
  const groups = popover
    ? Array.from(popover.querySelectorAll<HTMLElement>(".forge-select-group-label")).map(
        (el) => el.textContent?.trim() ?? "",
      )
    : [];
  if (!wasOpen) {
    await click(trigger);
  }
  return { values, groups };
}

export async function blur(element: HTMLElement): Promise<void> {
  await act(async () => {
    element.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
    element.dispatchEvent(new FocusEvent("blur", { bubbles: false }));
  });
}

export async function submitForm(form: HTMLFormElement): Promise<void> {
  await act(async () => {
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  });
}

export function mockClipboard() {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  });
  return writeText;
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
